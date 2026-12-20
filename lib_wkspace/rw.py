"""
Real-world inference: grasps on an arbitrary object point cloud, outside any dataset.
"""

from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from rich import print

from lib_data import gripper_mesh_checks as gcheck
from lib_data import vis
from lib_wkspace.common import (
    load_model,
    load_session_cfg,
    sample_on_pc,
    seed_everything,
    select_sampler,
    sess_dir_of,
    valid_colors,
    warmup_model,
)


def load_pc(fp: Path) -> np.ndarray:
    """N x 3 float32 cloud from a .npy, or from any point-cloud format Open3D reads."""
    if fp.suffix == ".npy":
        return np.load(fp).astype(np.float32)
    return np.asarray(o3d.io.read_point_cloud(str(fp)).points).astype(np.float32)


def show_checks(pc, H_grasps):
    """Live view of the grasps on the cloud, colorized by mesh checks against a
    ball-pivoting reconstruction of it."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)
    pcd.estimate_normals()
    avg_dist = np.mean(pcd.compute_nearest_neighbor_distance())
    radii = o3d.utility.DoubleVector([avg_dist * 1.5, avg_dist * 3.0])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)

    valids = gcheck.valid_mask(H_grasps, mesh=mesh)
    print(f" - Valid rate: {np.mean(valids) * 100:.2f}%")

    scene_geoms = vis.get_scene_geoms_o3d(
        pc_surf=pc, H_grasps_pred=H_grasps, H_grasps_pred_colors=valid_colors(valids)
    )
    o3d.visualization.draw_geometries([g for d in scene_geoms for g in d.values()])


class TestRwWorkspace:
    """Samples grasps on an arbitrary object point cloud (.npy, or any format Open3D
    reads); saves them next to the cloud as <name>.rmf.grasps.npy.

    Args:
        cfg: configs/test_rw.yaml
    """

    def __init__(self, cfg):
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.object_pc = Path(cfg.object_pc)
        assert (
            self.object_pc.exists()
        ), f"Object point cloud file not found: {self.object_pc}"
        self.ckpt = Path(cfg.ckpt)
        sess_cfg = load_session_cfg(sess_dir_of(self.ckpt))
        # scale to nn space
        self.data_scale = float(sess_cfg.dataset.data_scale)

        sampler_cfg = select_sampler(cfg, sess_cfg, nsteps=cfg.nsteps)
        self.model, _ = load_model(sess_cfg, sampler_cfg, self.ckpt)

    def run(self):
        num_samples = self.cfg.num_samples
        warmup_model(
            self.model, num_iters=self.cfg.warmup_iters, num_samples=num_samples
        )

        pc = load_pc(self.object_pc)
        # scaled and centered on the CPU, as in earlier versions: the mean is a reduction,
        # whose last bits differ between CPU and GPU
        H_grasps, _ = sample_on_pc(
            self.model, torch.from_numpy(pc), self.data_scale, num_samples
        )
        assert len(H_grasps) == num_samples
        if self.cfg.debug:
            show_checks(pc, H_grasps)

        fp = self.object_pc.with_suffix(".rmf.grasps.npy")
        np.save(fp, H_grasps)
        print(f"> Grasps saved: {fp}")
