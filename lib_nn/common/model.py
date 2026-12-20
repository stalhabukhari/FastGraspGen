import functools

import numpy as np
import torch
import torch.nn as nn

from lib_nn.common.feature_net import get_activation


def map_projected_points(H, p):
    p_ext = torch.cat((p, torch.ones_like(p[..., :1])), -1)
    p_alig = torch.einsum("...md,pd->...pm", H, p_ext)[..., :-1]
    return p_alig


def sample_gripper_points(n_points, loc, scale):
    """Fixed points in the gripper frame that represent a grasp pose.

    Drawn from a local RandomState(123): same points as the global np.random.seed(123)
    that all trained models were built with, without reseeding the global RNG.
    """
    loc = np.array(loc, dtype=np.float32)
    scale = np.array(scale, dtype=np.float32)
    points = np.random.RandomState(seed=123).rand(1000, 3).astype(np.float32)
    points = (points - 0.5) * 2.0
    points = points[:n_points, :] * scale + loc
    return torch.from_numpy(points).float()


def build_feat2grasp_mlp(in_dim, hidden_dim, out_dim=1, activation="relu"):
    """MLP head: [Linear, LayerNorm, activation] per hidden layer, then Linear."""
    hidden_dims = [hidden_dim] if isinstance(hidden_dim, int) else list(hidden_dim)
    activation_fn = get_activation(activation)
    layers = []
    for dim_in, dim_out in zip([in_dim] + hidden_dims[:-1], hidden_dims):
        layers += [nn.Linear(dim_in, dim_out), nn.LayerNorm(dim_out), activation_fn()]
    layers.append(nn.Linear(hidden_dims[-1], out_dim))
    return nn.Sequential(*layers)


class MetaVnnSe3(nn.Module):
    """Base of the grasp models on SE(3): a grasp pose H is represented by the gripper
    points it poses, featurized by feat_net with time(s) and the object latent, and
    mapped to the model output by feat2grasp_mlp.

    Subclasses define train_step and sample_grasps.

    Args:
        vision_encoder: point-cloud encoder producing the object latent
        feat_net: per-point feature encoder conditioned on time and object latent
        feat2grasp_mlp: build_feat2grasp_mlp partial; called with
            in_dim = n_points * feat_net.out_dim
        points: kwargs of sample_gripper_points
        sampler: partial called by sample_grasps; its signature is set by the subclass
        loss: loss weights and schedules; None for inference-only models
    """

    def __init__(
        self,
        vision_encoder,
        feat_net,
        feat2grasp_mlp,
        points,
        sampler=None,
        loss=None,
        device="cuda:0",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.loss_cfg = loss
        # Hydra's partial re-runs its target policy on every call (~80 us), which would
        # be counted in the measured sampling time; a plain partial calls the target directly
        self.sampler = (
            None
            if sampler is None
            else functools.partial(sampler.func, *sampler.args, **sampler.keywords)
        )

        self.vision_encoder = vision_encoder
        # to map H (gripper) to points
        self.geometry_encoder = map_projected_points
        self.register_buffer("points_gripper", sample_gripper_points(**points))
        self.feat_net = feat_net
        self.feat2grasp_mlp = feat2grasp_mlp(
            in_dim=points["n_points"] * feat_net.out_dim
        )

        # default mode
        self.vision_encoder.eval()
        self.feat_net.eval()
        self.feat2grasp_mlp.eval()

        self.unset_precompute()

    def at_epoch_begin(self, epoch):
        """Start-of-epoch updates: apply loss weight schedules."""
        assert self.loss_cfg is not None
        sched_weights = {}
        for key in self.loss_cfg:
            params_sched = self.loss_cfg[key]
            if "_schedule" not in key or params_sched is None:
                continue
            r0, r1 = params_sched["range"]
            del_t = params_sched["epochs"]
            e0 = params_sched["epoch0"]

            key_weight = key.replace("_schedule", "_weight")
            if epoch >= e0:
                t = min(max((epoch - e0) / del_t, 0.0), 1.0)
                weight = r0 + (r1 - r0) * t
                self.loss_cfg[key_weight] = weight
            else:
                weight = self.loss_cfg[key_weight]
            print(f"+ {key_weight}: {weight:.4f}")
            sched_weights[f"loss_weight/{key_weight}"] = weight
        return sched_weights

    def at_epoch_end(self, epoch):
        pass

    def precompute_pc_feats(self, pc_surf):
        self.latent = self.vision_encoder(pc_surf)

    def unset_precompute(self):
        self.latent = None

    def feat_inputs(self, H):
        """Gripper points posed by H [B*N, 4, 4] and the object latent per point."""
        p = self.geometry_encoder(H, self.points_gripper)  # [B*N, n_points, 3]
        B = self.latent.shape[0]
        N = H.shape[0] // B
        npts = p.shape[1]
        z_ext = self.latent.unsqueeze(1).unsqueeze(1)
        z_ext = z_ext.repeat(1, N, npts, 1).reshape(B * N, npts, -1)
        p = p.reshape(B * N, npts, 3)
        return p, z_ext

    def forward(self, H, k, s=None):
        # k: current time, s: target time (two-time feat_net only)
        # 1. represent H with points, with the object encoding per point
        p, z_ext = self.feat_inputs(H)
        k_ext = k.unsqueeze(1).repeat(1, p.shape[1])  # [B*N, npts]
        s_ext = None if s is None else s.unsqueeze(1).repeat(1, p.shape[1])

        # 2. compute features
        feats = self.feat_net(p, k_ext, z_ext, timesteps_s=s_ext)

        # 3. map the features to the model output
        feat_flat = feats.reshape(feats.shape[0], -1)
        gout = self.feat2grasp_mlp(feat_flat)
        return gout

    @torch.no_grad()
    def eval_step(self, *args, **kwargs):
        return self.train_step(*args, **kwargs)
