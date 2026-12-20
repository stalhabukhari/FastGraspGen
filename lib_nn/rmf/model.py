import torch

from lib_nn.common import losses as cmn_losses
from lib_nn.common import math_utils as mutils
from lib_nn.common.model import MetaVnnSe3
from lib_nn.rmf import losses
from lib_nn.rmf import time_samplers


class MetaVnnRMFSe3(MetaVnnSe3):
    """Riemannian Mean Flow on SE(3) for conditional grasp generation.

    Learns a flow map from a noise distribution on SO(3) × R³ (Haar-uniform rotation,
    N(0, I) translation; mutils.sample_so3_r3) to the grasp distribution by matching
    the normalized velocity field of product-manifold geodesic trajectories.

    Training objective (Flow Matching anchor):
      1. Sample noise H_0, and time t from a mixture (98% Beta(1.9, 1), 2% U(0, 1))
         rescaled to [fm_time_min, fm_time_max].
      2. Interpolate H_t = geodesic(H_0, H_1_gt, t) on SO(3) × R³.
      3. Predict the endpoint Ĥ₁ = network(H_t, t, s=t, z_obj).
      4. Minimize the velocity error per component, with
         c = max(1 - t, fm_time_div_clip):
           fm_tran_scale * (p̂₁ - p₁) / c   and   (Log_{R_t}(R̂₁) - Log_{R_t}(R₁)) / c,
         under the L1 or L2 norm (fm_loss_norm_type).

    Semigroup consistency (SplitMeanFlow): for t <= s <= r, the average velocity
    u(H_t, t, r) matches that of the two-step flow map t -> s -> r (no gradient through
    the target); residuals are scaled by (1 - s) / max(1 - s, sg_time_div_clip).

    Inference: self.sampler (lib_nn.rmf.samplers), from H_0 at the sampler's t_min
    (default 0).

    Architecture: feat_net is a two-time feature encoder (MeanFlowFeatureEncoder),
    with separate per-point embeddings for the current time t and target time s.
    The endpoint head (feat2grasp_mlp out_dim) must be 12 (9D rotation via SVD + 3D
    translation).

    Args (in addition to MetaVnnSe3's):
        norm_t_bound: if set, translations are divided by it (normalized to [-1, 1])
        sampler: partial taking (model, H_0, [nsteps]) -> H (lib_nn.rmf.samplers)

    Refs: MeanFlow (Geng et al. 2025, arXiv:2505.13447); SplitMeanFlow (Guo et al.
    2025, arXiv:2507.16884); Riemannian MeanFlow (Woo et al. 2026, arXiv:2602.07744),
    https://github.com/dongyeop3813/Protein-RMF
    """

    def __init__(self, norm_t_bound=None, **kwargs):
        super().__init__(**kwargs)
        self.norm_t_bound = norm_t_bound
        if norm_t_bound is not None:
            # match the translation normalization applied to H_grasps
            self.points_gripper /= norm_t_bound
        assert (
            self.feat2grasp_mlp[-1].out_features == 12
        ), "MetaVnnRMFSe3 requires feat2grasp_mlp out_dim = 12 (9D rotation via SVD + 3D translation)"
        if self.loss_cfg is not None:
            self.setup_mean_flow()

    def forward_with_svd(self, *args, **kwargs):
        """for x1-prediction scheme only"""
        H_1_12d = self.forward(*args, **kwargs)  # [B*N, 12]
        H_1 = mutils.svd_H12d_bnx(H_1_12d)  # [B*N, 4, 4]
        return H_1

    def average_velocity(self, H_t, t, r):
        """convention: [t, w]"""
        H1 = self.forward_with_svd(H_t, t, s=r)
        R_t, p_t = H_t[..., :3, :3], H_t[..., :3, 3]
        R_1, p_1 = H1[..., :3, :3], H1[..., :3, 3]
        dt = (1 - t).clamp(min=1e-5)[..., None]
        v_t_p = (p_1 - p_t) / dt
        v_t_omega = mutils.r_diff(R_t, R_1) / dt
        v_t = torch.cat((v_t_p, v_t_omega), dim=-1)
        return v_t

    def forward_flow(self, H_t, t, r):
        R_t, p_t = H_t[..., :3, :3], H_t[..., :3, 3]
        v_t = self.average_velocity(H_t, t, r)
        v_t_p, v_t_omega = v_t[..., :3], v_t[..., 3:]
        dt = (r - t)[..., None]
        p_r = p_t + v_t_p * dt
        R_r = mutils.R_update(R_t, v_t_omega * dt)
        H_r = torch.zeros_like(H_t)
        H_r[..., :3, :3] = R_r
        H_r[..., :3, 3] = p_r
        H_r[..., 3, 3] = 1.0
        return H_r

    def compute_sdf(self, pts):
        """Auxiliary SDF prediction from the shared feature trunk (channel 0).

        The RMF feature encoder is two-time, so both t and s must be supplied. The
        SDF is a static geometric property, so we evaluate at the flow-matching
        anchor s = t (the cond-velocity operating point used in train_step) with
        random t, forcing the trunk to encode geometry independently of flow time.
        """
        npts = pts.shape[1]
        z_ext = self.latent.unsqueeze(1).repeat(1, npts, 1)
        t = torch.rand_like(pts[..., 0])
        feats = self.feat_net(pts, t, z_ext, timesteps_s=t)
        return feats[..., 0]

    def setup_mean_flow(self):
        self.fm_time_sampler = time_samplers.create_single_t_sampler(
            fn_type=self.loss_cfg.get("fm_time_sampler_fn", "mixture"),
            min_t=self.loss_cfg.get("fm_time_min", 0.0),
            max_t=self.loss_cfg.get("fm_time_max", 1.0),
        )
        self.sg_time_sampler = time_samplers.create_three_point_sampler(
            fn_type=self.loss_cfg.get(
                "sg_time_sampler_fn", "interval_length_first_midpoint"
            ),
            alpha=self.loss_cfg.get("sg_alpha", 1.5),
            beta=self.loss_cfg.get("sg_beta", 1.5),
            min_length=self.loss_cfg.get("sg_min_length", 0.01),
            bias_with_mixture=self.loss_cfg.get("sg_bias_with_mixture", False),
            min_t=self.loss_cfg.get("sg_time_min", 1e-2),
            max_t=self.loss_cfg.get("sg_time_max", 1.0),
        )

    @torch.no_grad()
    def sample_times(self, batch_size):
        sg_t, sg_s, sg_r = self.sg_time_sampler(batch_size, self.device)
        sg_t *= 1 - self.loss_cfg.get("sg_time_min", 1e-2)
        sg_s *= 1 - self.loss_cfg.get("sg_time_min", 1e-2)
        fm_t = self.fm_time_sampler(batch_size, self.device)
        t_dict = {
            "sg_t": sg_t,
            "sg_s": sg_s,
            "sg_r": sg_r,
            "fm_t": fm_t,
        }
        return t_dict

    def train_step(self, data_batch):
        pc_surf = data_batch["pc_surf"].clone()
        H_grasps = data_batch["H_grasps"].clone()  # [B, N, 4, 4]
        B, N = H_grasps.shape[:2]
        loss = 0.0
        metrics_dict = {}
        if self.norm_t_bound is not None:
            pc_surf /= self.norm_t_bound
            H_grasps[..., :3, -1] /= self.norm_t_bound

        self.precompute_pc_feats(pc_surf=pc_surf)

        H_1 = H_grasps.reshape(-1, 4, 4)  # [B*N, 4, 4]

        t_dict = self.sample_times(batch_size=B * N)

        # --- Flow-Matching anchor for u(H_t, t, s) ---
        # Endpoint parametrization: u(H_t, t, s) = Log(R_t^T R̂₁)/(1-t).
        # Supervising it toward the conditional geodesic velocity supplies the
        # data boundary. This anchor is MANDATORY in SplitMeanFlow — the
        # semigroup law alone is data-free and degenerate (u≡0 solves it).
        fm_weight = self.loss_cfg.get("fm_loss_weight", None)
        if fm_weight is not None and fm_weight > 0.0:
            loss_fm, loss_fm_dict = losses.loss_fm_so3r3(
                model=self,
                H_1=H_1,
                t=t_dict["fm_t"],
                t_clip=self.loss_cfg.get("fm_time_div_clip", 0.1),
                weight_t=self.loss_cfg.get("fm_tran_loss_weight", 1.0),
                weight_R=self.loss_cfg.get("fm_rot_loss_weight", 1.0),
                scale_t=self.loss_cfg.get("fm_tran_scale", 1.0),
                clamp_max=self.loss_cfg.get("fm_loss_clamp", None),
                norm_type=self.loss_cfg.get("fm_loss_norm_type", "l1"),
            )
            loss = loss + loss_fm * fm_weight
            metrics_dict.update(
                {
                    "loss_fm": loss_fm.detach().item(),
                    **loss_fm_dict,
                }
            )

        # --- SplitMeanFlow semigroup consistency (the MeanFlow term) ---
        # Tail down-weighting: residuals scaled by (1-s)/max(1-s, sg_time_div_clip)
        # (ref: src_lie/rmf_so3.py loss()). The FM anchor instead clamps its
        # divisor 1-t at fm_time_div_clip.
        sg_weight = self.loss_cfg.get("sg_loss_weight", None)
        if sg_weight is not None and sg_weight > 0.0:
            loss_sg, loss_sg_dict = losses.loss_sg_so3r3(
                self,
                H_1,
                t_dict["sg_t"],
                t_dict["sg_s"],
                t_dict["sg_r"],
                t_clip=self.loss_cfg.get("sg_time_div_clip", 0.1),
                weight_t=self.loss_cfg.get("sg_tran_loss_weight", 1.0),
                weight_R=self.loss_cfg.get("sg_rot_loss_weight", 1.0),
                scale_t=self.loss_cfg.get("sg_tran_scale", 1.0),
                clamp_max=self.loss_cfg.get("sg_loss_clamp", None),
                norm_type=self.loss_cfg.get("sg_loss_norm_type", "l1"),
            )
            loss = loss + sg_weight * loss_sg
            metrics_dict.update(
                {
                    "loss_sg": loss_sg.detach().item(),
                    **loss_sg_dict,
                }
            )

        # --- Auxiliary SDF reconstruction (grounds the shared feature trunk) ---
        sdf_weight = self.loss_cfg.get("sdf_loss_weight", None)
        if sdf_weight is not None and sdf_weight > 0:
            sdf_xyz = data_batch["sdf_xyz"]
            sdf_gt = data_batch["sdf_dist"]
            if self.norm_t_bound is not None:
                # match the translation normalization applied to H_grasps
                sdf_xyz = sdf_xyz / self.norm_t_bound
                sdf_gt = sdf_gt / self.norm_t_bound

            sdf_pred = self.compute_sdf(sdf_xyz)

            loss_sdf = cmn_losses.loss_sdf(sdf_pred, sdf_gt)
            loss = loss + sdf_weight * loss_sdf
            metrics_dict["loss_sdf"] = loss_sdf.detach().cpu()

        metrics_dict["loss"] = loss.detach().cpu()
        self.unset_precompute()
        return loss, metrics_dict

    @torch.no_grad()
    def sample_grasps(self, data_sample, num_samples=10, nsteps=None) -> torch.Tensor:
        """Flow from noise H_0 (mutils.sample_so3_r3) to the grasp distribution with
        self.sampler.

        Args:
            data_sample: input data sample
            num_samples: number of grasps to sample
            nsteps: number of flow steps (overrides the sampler's nsteps if provided)
        """
        pc_surf = data_sample["pc_surf"].unsqueeze(0)
        if self.norm_t_bound is not None:
            pc_surf = pc_surf / self.norm_t_bound
        self.precompute_pc_feats(pc_surf=pc_surf)

        H = mutils.sample_so3_r3(num_samples).to(self.device, torch.float32)
        nsteps_kw = {} if nsteps is None else {"nsteps": nsteps}
        H = self.sampler(self, H, **nsteps_kw)

        if self.norm_t_bound is not None:
            H[..., :3, -1] *= self.norm_t_bound

        self.unset_precompute()
        return H
