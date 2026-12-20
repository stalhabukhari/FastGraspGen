"""
Partial point cloud renderer via raycasting in trimesh.
Headless + multiprocessing friendly. Returns Nx3 point cloud (world coords).
Dependencies: numpy, trimesh with the embree ray backend (embreex), checked at import.
"""

from pathlib import Path

import numpy as np
import trimesh

from lib_data import vis

# Verify trimesh is actually using the embree backend (not the slow numpy fallback).
# trimesh >=3.23 imports from `embreex`, not `pyembree`; a successful `import pyembree`
# does NOT mean the fast path is active. Probe the real intersector class instead.
_probe = trimesh.creation.icosphere().ray.__class__.__module__
if _probe != "trimesh.ray.ray_pyembree":
    raise RuntimeError(
        f"trimesh ray backend is '{_probe}', expected 'trimesh.ray.ray_pyembree'. "
        "Install the embree bindings: `pip install embreex` (for trimesh>=3.23) "
        "or `pip install pyembree` (for older trimesh). Without this, partial-PC "
        "rendering falls back to a pure-numpy intersector and is ~100x slower."
    )
del _probe


def views_to_tfs(mesh, view_vecs):
    distance = np.linalg.norm(mesh.extents)
    # set camera poses
    view_unit_vecs = view_vecs / np.linalg.norm(view_vecs, axis=1, keepdims=True)
    cam_z_s = -view_unit_vecs

    while True:
        cam_x_s = -1 + 2 * np.random.rand(len(cam_z_s), 3)
        cam_x_s = cam_x_s - np.sum(cam_x_s * cam_z_s, axis=1, keepdims=True) * cam_z_s
        x_norms = np.linalg.norm(cam_x_s, axis=1, keepdims=True)
        # redraw if any random vector is (nearly) parallel to its view direction, where
        # the projected x axis would be degenerate
        if (x_norms < 1e-6).any():
            continue
        cam_x_s /= x_norms
        break

    cam_y_s = np.cross(cam_z_s, cam_x_s)
    cam_y_s /= np.linalg.norm(cam_y_s, axis=1, keepdims=True)

    cam_Ts = np.tile(np.eye(4), (len(view_vecs), 1, 1))
    cam_Ts[:, :3, :3] = np.stack([cam_x_s, cam_y_s, cam_z_s], axis=2)
    cam_Ts[:, :3, 3] = distance * view_unit_vecs
    return cam_Ts


def build_camera_rays(width, height, fx, fy, cx=None, cy=None, camera_pose=np.eye(4)):
    """
    Build ray origins and directions in world frame for a pinhole camera.
    camera_pose: 4x4 world-from-camera transform (i.e. camera pose in world)
    fx, fy: focal lengths in pixels
    cx, cy: principal point. If None, default to center.
    Returns:
        origins: (H*W, 3)
        directions: (H*W, 3) normalized
    """
    if cx is None:
        cx = (width - 1) / 2.0
    if cy is None:
        cy = (height - 1) / 2.0

    # Pixel grid
    xs = (np.arange(width) - cx) / fx  # normalized image plane x
    ys = (np.arange(height) - cy) / fy  # normalized image plane y
    px, py = np.meshgrid(xs, -ys)  # note: -ys if image y goes down; adjust as needed

    # Camera-space directions (z=1)
    camera_dirs = np.stack([px, py, np.ones_like(px)], axis=-1)  # H x W x 3
    camera_dirs = camera_dirs.reshape(-1, 3)

    # Transform directions to world
    R = camera_pose[:3, :3]
    t = camera_pose[:3, 3]
    world_dirs = (R @ camera_dirs.T).T
    norms = np.linalg.norm(world_dirs, axis=1, keepdims=True)
    world_dirs = world_dirs / (norms + 1e-12)

    origins = np.tile(t.reshape(1, 3), (world_dirs.shape[0], 1))
    return origins.astype(np.float64), world_dirs.astype(np.float64)


def render_partial_pointcloud(
    mesh: trimesh.Trimesh,
    camera_pose: np.ndarray,
    fx: float,
    fy: float,
    width: int,
    height: int,
    cx: float = None,
    cy: float = None,
    near: float = 0.01,
    far: float = 10.0,
    n_points: int = None,
):
    """
    Raycast the mesh from the camera_pose and return a partial point cloud.
    - mesh: trimesh.Trimesh (must be in world coordinates)
    - camera_pose: 4x4 world-from-camera transform (camera pose)
    - fx, fy: focal lengths in pixels
    - width/height: image size
    - near/far: clipping planes (only accept hits within)
    - n_points: if not None, randomly subsample to at most n_points
    Returns:
        points: (M, 3) ndarray in world coordinates
        depth_image: (H, W) with depth or np.nan for no hit
        mask: (H, W) boolean hit mask
    """
    origins, directions = build_camera_rays(width, height, fx, fy, cx, cy, camera_pose)

    # first hit per ray (embree backend); returns locations only for the rays that hit
    locations, index_ray, _ = mesh.ray.intersects_location(
        origins, directions, multiple_hits=False
    )
    # index_ray gives the ray index per returned hit
    depth = np.full((origins.shape[0],), np.nan, dtype=np.float64)
    if locations.shape[0] > 0:
        # compute signed distance along ray (positive where hit)
        vec = locations - origins[index_ray]
        d = np.linalg.norm(vec, axis=1)
        # set depth at ray positions
        depth[index_ray] = d

    # reshape depth to HxW
    depth_image = depth.reshape((height, width))

    # clip by near/far
    mask = np.isfinite(depth_image) & (depth_image >= near) & (depth_image <= far)

    # compute 3D points: for each pixel index with mask, compute p = o + d * depth
    ys, xs = np.nonzero(mask)
    ray_indices = ys * width + xs
    if ray_indices.size == 0:
        return np.zeros((0, 3), dtype=np.float32), depth_image, mask

    selected_origins = origins[ray_indices]
    selected_dirs = directions[ray_indices]
    selected_depths = depth[ray_indices]  # flat depth from earlier

    points = selected_origins + selected_dirs * selected_depths.reshape(-1, 1)

    # optional random subsample
    if n_points is not None and points.shape[0] > n_points:
        idx = np.random.choice(points.shape[0], size=n_points, replace=False)
        points = points[idx]

    return points.astype(np.float32), depth_image, mask


def se3_inv_batched(H):
    """
    Invert batched SE(3) transforms.
    H: N x 4 x 4
    """
    if H.shape[-2:] != (4, 4):
        raise ValueError("Input must have shape (..., 4, 4).")

    R = H[..., :3, :3]
    t = H[..., :3, 3]
    R_inv = R.transpose((0, 2, 1))
    t_inv = -np.matmul(R_inv, t[..., None])[..., 0]

    H_inv = np.eye(4, dtype=H.dtype)
    H_inv = np.repeat(H_inv[None], H.shape[0], axis=0)
    H_inv[..., :3, :3] = R_inv
    H_inv[..., :3, 3] = t_inv
    return H_inv


def get_pc_mask_per_H(H, pc):
    """
    H: B x 4 x 4
    pc: N x 3
    """
    H_inv = se3_inv_batched(H)
    pc = np.concatenate([pc, np.ones((pc.shape[0], 1))], axis=-1)

    # pc in H_inv frame
    pc = np.einsum("bmd,Nd->bNm", H_inv, pc)

    # get points within sv
    ctrl_pts = vis.get_gripper_control_pts()

    rect = ctrl_pts[[2, 5]]
    lat_delta = 0.02
    loc = ctrl_pts[-1, -1] - 0.005
    x_mask = (pc[..., 0] <= rect[0, 0]) & (pc[..., 0] >= rect[1, 0])
    y_mask = (pc[..., 1] <= lat_delta) & (pc[..., 1] >= -lat_delta)
    z_mask = (pc[..., 2] >= rect[0, 2]) & (pc[..., 2] <= loc + (loc - rect[0, 2]) / 5)
    pts_mask = x_mask & y_mask & z_mask
    return pts_mask  # B x N


# --- on-disk layout of a frozen partial point-cloud dataset (data.py -cn create_ds_partial) ---
PC_SUFFIX = "_pc.npy"
GT_SUFFIX = "-grasp-gt.npy"
MANIFEST_FNAME = "files.yml"


def objcatid_scale_str(grasps_obj) -> str:
    """Object identifier used for all on-disk filenames (datasets and test outputs)."""
    return f"{grasps_obj.mesh_type}_{grasps_obj.mesh_id}-s{grasps_obj.mesh_scale}"


def parse_pc_fname(fp: Path):
    """Inverse of objcatid_scale_str() for a *_pc.npy file.

    Splits on the last "-s" so scales in scientific notation (e.g. 4.84361e-05) parse
    correctly; gcheck.parse_filepath cannot be reused as it assumes a "-"-delimited tail.
    """
    assert fp.name.endswith(PC_SUFFIX), f"Not a partial-pc file: {fp}"
    objcatid, sep, scale = fp.name[: -len(PC_SUFFIX)].rpartition("-s")
    assert sep, f"Mesh scale not found in filename: {fp}"
    obj_cat, sep, obj_id = objcatid.partition("_")
    assert sep, f"Object category/id not found in filename: {fp}"
    return objcatid, obj_cat, obj_id, float(scale)
