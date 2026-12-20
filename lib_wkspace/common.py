"""
Helpers shared by the workspaces: the entry point of the scripts, session/model loading,
grasp sampling and the render eval.
"""

import random
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from rich import print
from rich.progress import track as rich_trackbar

from lib_nn.common import metrics
from lib_nn.common import torch_utils
from lib_data import gripper_mesh_checks as gcheck
from lib_data import vis
from lib_data import common as cmn

# render-eval: grasps per object for the EMD, for the mesh checks, and per render
N_EMD = 100
N_CHK = 50
N_VIS = 10


def run_workspace(cfg):
    """Entry point of the scripts: runs the task named by cfg._target_.

    A function is called with cfg; a class is a workspace, built from the resolved cfg and
    run.
    """
    target = hydra.utils.get_method(cfg._target_)
    if not isinstance(target, type):
        return target(cfg)
    assert torch.cuda.is_available(), "CUDA not available"
    torch.set_float32_matmul_precision("high")
    # resolve once, so every ${now:} reads the same time
    OmegaConf.resolve(cfg)
    cmn.print_highlight(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")
    return target(cfg).run()


def seed_everything(seed):
    """Seeds python, numpy and torch (CPU and all CUDA devices); None leaves them unseeded.

    Data-loader workers derive their seeds from torch's.
    """
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------- sessions -----------
def sess_dir_of(ckpt: Path) -> Path:
    assert ckpt.is_file(), f"Checkpoint not found: {ckpt}"
    assert ckpt.parent.name == "checkpoints", f"Not in <sess>/checkpoints/: {ckpt}"
    return ckpt.parent.parent


def load_session_cfg(sess_dir: Path):
    """Resolved config that TrainWorkspace saved in the session dir."""
    print(f"> Session: {sess_dir}")
    cfg_fp = sess_dir / "config.yaml"
    assert cfg_fp.is_file(), f"Session config not found: {cfg_fp}"
    return OmegaConf.load(cfg_fp)


def load_split_dataset(sess_cfg, cfg, **kwargs):
    """The session's dataset over cfg.split, without rotation augmentation or SDF samples
    (no consumer reads them), reading cfg.data_dir.

    train and val come from the session's split file; the test split lists its objects at
    the top level of its own split file, cfg.test_split_fp.
    """
    assert cfg.split in ["train", "val", "test"], f"Invalid split: {cfg.split}"
    if cfg.split == "test":
        split_fp, split = cfg.test_split_fp, None
    else:
        split_fp, split = sess_cfg.dataset.split_fp, cfg.split
    return instantiate(
        sess_cfg.dataset,
        data_dir=cfg.data_dir,
        split_fp=split_fp,
        split=split,
        aug_rotation=False,
        num_pts_dist=0,
        **kwargs,
    )


def select_sampler(cfg, sess_cfg, nsteps=None):
    """Detached copy of cfg.sampler if one was selected (sampler=<name>), else of the
    session's model.sampler; nsteps, if given, replaces the sampler's."""
    sampler_cfg = sess_cfg.model.sampler if cfg.sampler is None else cfg.sampler
    sampler_cfg = OmegaConf.create(OmegaConf.to_container(sampler_cfg, resolve=True))
    if nsteps is not None:
        sampler_cfg.nsteps = nsteps
    return sampler_cfg


def load_model(sess_cfg, sampler_cfg, ckpt: Path):
    """Session model with the given sampler and the checkpoint's weights, in eval mode.

    Returns the model and the checkpoint's epoch.
    """
    model_cfg = sess_cfg.model
    model_cfg.loss = None
    # assignment, not merge: a merge would keep keys of the session's sampler
    model_cfg.sampler = sampler_cfg
    model = hydra.utils.instantiate(model_cfg)

    print(f"- Loading checkpoint: {ckpt}")
    state_dict = torch.load(ckpt, map_location=model.device)
    model.load_state_dict(state_dict["model"])
    model = model.to(model.device).eval()
    # checkpoints without ckpt_metric were selected on loss/val
    ckpt_metric = state_dict.get("ckpt_metric", "loss/val")
    print(
        f"+ Loaded @ epoch {state_dict['epoch']} ({ckpt_metric}: {state_dict['val_loss']})"
    )
    return model, state_dict["epoch"]


# ----------- sampling -----------
@torch.no_grad()
def warmup_model(model, num_iters=10, num_samples=100):
    # warmup model for faster inference
    data_sample = {"pc_surf": torch.randn(1024, 3, device=model.device)}
    model.eval()
    for _ in range(num_iters):
        model.sample_grasps(data_sample=data_sample, num_samples=num_samples)
    print(f"++ Warmed up model with {num_iters} iterations ++")


def timed_sample(model, data_sample, num_samples, nsteps=None):
    """Sampled grasps and the CUDA-synchronized wall time of sampling them."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    H_grasps = model.sample_grasps(
        data_sample=data_sample, num_samples=num_samples, nsteps=nsteps
    )
    torch.cuda.synchronize()
    tdelta = time.perf_counter() - t0
    print(" - Sampling time:", tdelta)
    return H_grasps, tdelta


def sample_on_pc(model, pc, data_scale, num_samples):
    """Grasps for an object point cloud, in the cloud's own frame, + sampling time.

    Scaling and centering run on the device of `pc` (a tensor); the network input is then
    moved to the model's device.
    """
    pc = pc * data_scale
    pc_mean = pc.mean(dim=0)
    data_sample = {"pc_surf": (pc - pc_mean).to(model.device)}
    H_grasps, tdelta = timed_sample(model, data_sample, num_samples=num_samples)
    H_grasps = cvt_grasp_to_vis_frame(H_grasps, pc_mean.to(model.device), data_scale)
    return H_grasps.cpu().numpy(), tdelta


def cvt_grasp_to_vis_frame(H, pc_mean, data_scale):
    H = H.clone()
    H[..., :3, -1] = H[..., :3, -1] + pc_mean
    H[..., :3, -1] = H[..., :3, -1] / data_scale
    return H


def to_vis_frame(data_sample, H_grasps_pred):
    """Cloud, predicted and gt grasps of a dataset item in the vis frame, as numpy."""
    pc_mean, data_scale = data_sample["pc_surf_mean"], data_sample["data_scale"]
    pc = (data_sample["pc_surf"] + pc_mean) / data_scale
    H_grasps_pred = cvt_grasp_to_vis_frame(H_grasps_pred, pc_mean, data_scale)
    H_grasps_gt = cvt_grasp_to_vis_frame(data_sample["H_grasps"], pc_mean, data_scale)
    return pc.cpu().numpy(), H_grasps_pred.cpu().numpy(), H_grasps_gt.cpu().numpy()


def valid_colors(valids):
    """RGB (0-255) per grasp, colorized by the mesh-check outcome."""
    return [[c * 255 for c in gcheck._get_clr_for_success(v)] for v in valids]


def render_item(fp, grasps_obj, data_sample, pc, H_grasps_pred, valids, data_scale):
    """Renders the mesh and vis-frame cloud of a dataset item with the predicted grasps,
    colorized by `valids`, to `fp`.

    data_scale: the dataset's attribute, a python number (data_sample's is a tensor).
    """
    rand_H = np.eye(4, dtype=np.float32)
    if "rand_R" in data_sample:
        rand_H[:3, :3] = data_sample["rand_R"].cpu().numpy()
    # a fresh mesh: the scene transforms it in place
    scene_geoms = vis.get_scene_geoms_o3d(
        mesh_obj=grasps_obj.load_mesh_o3d(),
        pc_surf=pc,
        pc_surf_mean=data_sample["pc_surf_mean"].cpu().numpy(),
        rand_H=rand_H,
        H_grasps_pred=H_grasps_pred,
        H_grasps_pred_colors=valid_colors(valids),
        dataset_scale=data_scale,
    )
    vis.render_write_o3d(scene_geoms, fp)


# ----------- evaluation -----------
def per_epoch_metrics(metrics_dict, iterations, train_or_val):
    """displays and returns per_epoch mean of provided metrics"""
    per_epoch_dict = {}
    for key in metrics_dict:
        per_epoch_dict[key + "/" + train_or_val] = metrics_dict[key].item() / float(
            iterations
        )
    print_list = [
        " {}: {} ".format(key, "%.4f" % per_epoch_dict[key]) for key in per_epoch_dict
    ]
    print("|".join(print_list))
    return per_epoch_dict


def eval_render(model, dataset, data_idxs, nsteps, render_dir, train_or_val, epoch):
    """EMD, mesh-check valid rate and sampling time on dataset[data_idxs], with renders.

    Args:
        model: grasp model (sample_grasps)
        dataset: AcronymPcSdfDataset, without rotation augmentation
        data_idxs: indices to evaluate on
        nsteps: number of sampling steps (None uses the sampler's nsteps)
        render_dir: directory of the rendered images
        train_or_val: split name, used in metric and image names
        epoch: epoch, used in image names
    Returns:
        per-object mean of the metrics
    """
    step_mode = "" if nsteps is None else f"_{nsteps}step"
    KEY_EMD_MU = f"eval/emd_mu{step_mode}"
    KEY_EMD_STD = f"eval/emd_std{step_mode}"
    KEY_VALID_RATE = f"eval/valid_rate{step_mode}"
    KEY_TIME_INF = f"eval/time_inf{step_mode}"
    epoch_metrics_dict = {
        KEY_EMD_MU: torch.zeros(1, dtype=torch.float32).cpu(),
        KEY_EMD_STD: torch.zeros(1, dtype=torch.float32).cpu(),
        KEY_VALID_RATE: torch.zeros(1, dtype=torch.float32).cpu(),
        KEY_TIME_INF: torch.zeros(1, dtype=torch.float32).cpu(),
    }

    for idx in rich_trackbar(
        data_idxs,
        description=f"Rendering grasps for: {train_or_val} set{step_mode}",
    ):
        g_obj = dataset.get_graspobj_for_object(obj_idx=idx)
        data_sample = torch_utils.tensorsDict2Device(dataset[idx], device=model.device)

        # inference
        with torch.random.fork_rng(devices=[model.device]):
            torch.random.manual_seed(123)
            H_grasps_pred, tdelta = timed_sample(
                model, data_sample, num_samples=N_EMD, nsteps=nsteps
            )
            epoch_metrics_dict[KEY_TIME_INF] += tdelta

        pc_surf, H_grasps_pred, H_grasps_gt = to_vis_frame(data_sample, H_grasps_pred)
        assert len(H_grasps_pred) == N_EMD

        # ------------ metrics on grasps
        emd_mu, emd_std = metrics.empirical_emd(
            H_grasps_gt[:N_EMD], H_grasps_pred, n_grasps=N_EMD
        )
        epoch_metrics_dict[KEY_EMD_MU] += emd_mu
        epoch_metrics_dict[KEY_EMD_STD] += emd_std

        valids = gcheck.valid_mask(H_grasps_pred[:N_CHK], mesh=g_obj.load_mesh_o3d())
        epoch_metrics_dict[KEY_VALID_RATE] += np.mean(valids)

        objcatid = f"{g_obj.mesh_type}_{g_obj.mesh_id}"
        render_item(
            render_dir
            / f"{train_or_val}_{epoch:06d}_{idx:04d}_{objcatid}{step_mode}.jpg",
            g_obj,
            data_sample,
            pc_surf,
            H_grasps_pred[:N_VIS],
            valids[:N_VIS],
            dataset.data_scale,
        )

    return per_epoch_metrics(epoch_metrics_dict, len(data_idxs), train_or_val)
