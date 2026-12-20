from pathlib import Path

import numpy as np
import matplotlib
import open3d as o3d
import trimesh
from trimesh.collision import CollisionManager
from rich import print
from rich.progress import track as rich_trackbar

from lib_data.gripper import GripperGroup
from lib_data.vis import get_scene_geoms_o3d

DS_SCALE = 1.0
GRAY = 0.8
PANDA = True


def _get_clr_for_success(s):
    """RGB in [0, 1] of the viridis colormap at 0.5 * s:
    0: (0.267004, 0.004874, 0.329415)
    1: (0.127568, 0.566949, 0.550556)
    """
    assert s in [0, 1]
    # get color from matplotlib color palette
    s = 0.5 * s
    _colors = matplotlib.colormaps["viridis"](s)[:3]  # RGB
    return _colors


def o3d_to_trimesh(mesh_o3d):
    vertices = np.asarray(mesh_o3d.vertices, dtype=np.float32)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.float32)
    mesh_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return mesh_trimesh


class GripperMesh:
    def __init__(self, body, swept_vol):
        self.body = body
        self.swept_vol = swept_vol

        self.body_tm = None
        self.swept_vol_tm = None

        self.compute_vertex_normals()
        self.add_tm()

    def compute_vertex_normals(self):
        self.body.compute_vertex_normals()
        self.swept_vol.compute_vertex_normals()

    def add_tm(self):
        self.body_tm = o3d_to_trimesh(self.body)
        self.swept_vol_tm = o3d_to_trimesh(self.swept_vol)


def grasps_as_meshes(H):
    # grippers
    G = GripperGroup(scale=1.0)

    G.update_H(H)
    g_geoms = G.get_gripper_meshes(panda=PANDA)
    g_sv = G.get_gripper_swept_volumes()

    g_meshes = []
    for g, sv in zip(g_geoms, g_sv):
        sv.paint_uniform_color([1, 0, 0])  # red

        gmesh = GripperMesh(body=g, swept_vol=sv)
        g_meshes.append(gmesh)
    return g_meshes


class GraspValidator:
    def __init__(self, mesh):
        if isinstance(mesh, o3d.geometry.TriangleMesh):
            mesh = o3d_to_trimesh(mesh)

        self.cm = CollisionManager()
        self.cm.add_object("object_to_grasp", mesh)

    def is_coll(self, mesh_in):
        return self.cm.in_collision_single(mesh_in)

    def validate(self, H):
        g_meshes = grasps_as_meshes(H)

        checks = {
            "coll_free": [],  # good: 1
            "in_sv": [],  # good: 1
        }
        for gmesh in g_meshes:
            # check collision
            coll_free = not self.is_coll(gmesh.body_tm)
            # check in swept volume
            in_sv = self.is_coll(gmesh.swept_vol_tm)

            checks["coll_free"].append(coll_free)
            checks["in_sv"].append(in_sv)

        for k, v in checks.items():
            checks[k] = np.array(v, dtype=np.bool_)
        return checks


def get_o3d_vis():
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=True)
    vis.get_render_option().background_color = [GRAY, GRAY, GRAY]
    return vis


def vis_grasps_on_mesh(mesh, H, checks=None):
    # grippers
    G = GripperGroup(scale=1.0)
    G.update_H(H)
    g_geoms = G.get_gripper_meshes(panda=PANDA)

    if checks is not None:
        checks = checks["coll_free"] & checks["in_sv"]
        assert len(checks) == len(
            g_geoms
        ), f"Mismatch in number of grippers: {len(checks)} vs {len(g_geoms)}"

    # colorize the grippers by the check outcome
    for idx, g in enumerate(g_geoms):
        if checks is not None:
            g.paint_uniform_color(_get_clr_for_success(checks[idx]))
        g.compute_vertex_normals()

    # vis
    scene_geoms = get_scene_geoms_o3d(
        mesh_obj=mesh,
        pc_surf_mean=np.zeros(3).astype(np.float32),
        dataset_scale=DS_SCALE,
    )

    # visualization
    vis = get_o3d_vis()
    for g in scene_geoms:
        for k, v in g.items():
            vis.add_geometry(v)

    for g in g_geoms:
        vis.add_geometry(g)
    vis.run()


def load_mesh_o3d(mesh_fp, mesh_scale):
    mesh = o3d.io.read_triangle_mesh(mesh_fp)
    mesh.scale(mesh_scale, center=[0, 0, 0])
    return mesh


def parse_filepath(fp: Path):
    objcatid = fp.name.split("-")[0]
    obj_cat = objcatid.split("_")[0]
    obj_id = objcatid.split("_")[1]

    if "e-" in fp.name.split("-s")[1]:
        mesh_scale = "-".join(fp.name.split("-")[1:3])
        assert "s" in mesh_scale, "Mesh scale not found in grasp file name"
        mesh_scale = float(mesh_scale.replace("s", ""))
    else:
        mesh_scale = fp.name.split("-")[1]
        assert "s" in mesh_scale, "Mesh scale not found in grasp file name"
        mesh_scale = float(mesh_scale.replace("s", ""))
    return objcatid, obj_cat, obj_id, mesh_scale


def get_mesh_filepath(data_dir, obj_cat, obj_id):
    mesh_fp = Path(data_dir) / "meshes" / obj_cat / f"{obj_id}.obj"
    return mesh_fp


def check_grasps_on_mesh(H, mesh, headless=True):
    gval = GraspValidator(mesh)
    checks = gval.validate(H)

    if not headless:
        vis_grasps_on_mesh(mesh, H, checks)
    return checks


def valid_mask(H, mesh):
    """Per grasp: collision-free, with the object inside the gripper's swept volume."""
    checks = check_grasps_on_mesh(H, mesh)
    return checks["coll_free"] & checks["in_sv"]


def check_file(grasp_file, data_dir, n_grasps=100, headless=True):
    H_pred = np.load(grasp_file)[:n_grasps]

    objcatid, obj_cat, obj_id, mesh_scale = parse_filepath(fp=grasp_file)

    mesh_fp = get_mesh_filepath(data_dir, obj_cat, obj_id)
    assert mesh_fp.exists(), f"Mesh not found: {mesh_fp}"
    mesh = load_mesh_o3d(mesh_fp, mesh_scale)

    checks = check_grasps_on_mesh(H_pred, mesh, headless=headless)
    return checks


def check_dir(grasp_dir, data_dir, n_grasps=100, headless=True, pred_or_gt="pred"):
    grasp_files = list(grasp_dir.glob(f"*-grasp-{pred_or_gt}.npy"))
    print(f"Found {len(grasp_files)} grasp files in directory: {grasp_dir}")

    valid_rates = []
    for grasp_file in rich_trackbar(grasp_files):
        checks = check_file(grasp_file, data_dir, n_grasps=n_grasps, headless=headless)
        valid_rates.append(np.mean(checks["coll_free"] & checks["in_sv"]))
    print(f"Mean valid rate: {np.mean(valid_rates):.2f}")
