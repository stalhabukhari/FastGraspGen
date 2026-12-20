import functools
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d
import open3d.visualization as vis

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


def mesh_obj_colorize_o3d_(scene_mesh, colors=(255, 128, 128)):
    if not isinstance(colors, np.ndarray):
        colors = np.array(colors, dtype=np.float32)
    colors = colors / 255.0  # [0, 1] for o3d
    scene_mesh.paint_uniform_color(colors)  # o3d supports RGB, not RGBA
    scene_mesh.compute_vertex_normals()


def pc_to_o3d(pc):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)

    # colorize
    z = pc[:, 2].reshape(-1, 1).copy()
    z = (z - z.min()) / (z.max() - z.min())
    colors = (1 - z) * np.array([255, 0, 0])[None, :] + z * np.array([0, 0, 255])[
        None, :
    ]
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)

    return pcd


def get_gripper_control_pts(scale=1.0):
    """
    6-point gripper parameterization
    """
    midz = 0.0659999996 * scale
    endz = 0.11217 * scale
    x_off = 0.041 * scale
    pts = [
        [0, 0, 0],  # origin is important
        [0, 0, midz],  # center
        [x_off, 0, midz],  # left gripper stem
        [-x_off, 0, midz],  # right gripper stem
        [x_off, 0, endz],  # left gripper tip
        [-x_off, 0, endz],  # right gripper tip
    ]
    pts = np.array(pts, dtype=np.float32)
    return pts


def create_gripper_marker_o3d(
    color=[0, 0, 255],
    sections=6,
    scale=1.0,
    axes=False,
):
    """Create a 3D mesh visualizing a parallel yaw gripper using Open3D. It consists of four cylinders.

    Args:
        color (list, optional): RGB values of marker. Defaults to [0, 0, 255].
        sections (int, optional): Number of sections of each cylinder. Defaults to 6.

    Returns:
        o3d.geometry.TriangleMesh: A mesh that represents a simple parallel yaw gripper.
    """

    def create_cylinder(radius, height, resolution, translation):
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius, height=height, resolution=resolution
        )
        cylinder.compute_vertex_normals()
        cylinder.paint_uniform_color(np.array(color) / 255.0)
        cylinder.translate(translation)
        return cylinder

    # Create cylinders for the gripper
    cfl = create_cylinder(
        0.002 * scale,
        0.11217 * scale - 0.0659999996 * scale,
        sections,
        [0.041 * scale, 0, (0.0659999996 + 0.11217) / 2 * scale],
    )  # left clip
    cfr = create_cylinder(
        0.002 * scale,
        0.11217 * scale - 0.0659999996 * scale,
        sections,
        [-0.041 * scale, 0, (0.0659999996 + 0.11217) / 2 * scale],
    )  # right clip
    cb1 = create_cylinder(
        0.002 * scale,
        0.0659999996 * scale,
        sections,
        [0, 0, 0.0659999996 / 2 * scale],
    )  # rear handle
    cb2 = create_cylinder(
        0.002 * scale,
        0.082 * scale,
        sections,
        [0, 0, 0.0659999996 * scale],
    )  # crossbar
    cb2.rotate(
        o3d.geometry.get_rotation_matrix_from_xyz([0, np.pi / 2, 0]), center=[0, 0, 0]
    )
    cb2.translate([0, 0, 0.0659999996 * scale], relative=False)

    # Combine all parts into a single mesh
    gripper = cfl + cfr + cb1 + cb2

    if axes:
        crf = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.02)
        gripper = gripper + crf
    return gripper


@functools.lru_cache(maxsize=None)
def _load_panda_hand_o3d(scale):
    # load
    mesh_fp = Path("assets") / "panda_hand_collision.obj"
    assert mesh_fp.exists()
    mesh = o3d.io.read_triangle_mesh(str(mesh_fp))

    # fix rot (-90): align to grasp-frame convention (open along x)
    R = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, -np.pi / 2))
    mesh.rotate(R, center=(0, 0, 0))

    # scale
    mesh.scale(scale, center=[0, 0, 0])
    mesh.compute_vertex_normals()
    return mesh


def get_panda_hand_o3d(scale=1.0):
    """Panda hand collision mesh in the grasp frame: a copy of the mesh loaded once per
    scale, since callers transform and paint it in place."""
    return o3d.geometry.TriangleMesh(_load_panda_hand_o3d(scale))


def get_scene_geoms_o3d(
    pc_surf: Optional[np.ndarray] = None,
    mesh_obj: Optional[o3d.geometry.TriangleMesh] = None,
    pc_surf_mean: Optional[np.ndarray] = None,
    rand_H: Optional[np.ndarray] = None,
    H_grasps_pred: Optional[np.ndarray] = None,
    H_grasps_pred_colors: Optional[list] = None,
    dataset_scale: float = 1.0,
):
    # context (pc)
    if pc_surf is not None:
        pc_surf = pc_to_o3d(pc_surf)

    # mesh (for vis)
    if mesh_obj is not None:
        mesh_obj.scale(dataset_scale, center=[0, 0, 0])
        mesh_obj.translate(-pc_surf_mean, relative=True)
        if rand_H is not None:
            mesh_obj.transform(rand_H)
        mesh_obj.translate(pc_surf_mean, relative=True)
        mesh_obj.scale(1 / dataset_scale, center=[0, 0, 0])

        mesh_obj_colorize_o3d_(mesh_obj)

    # gripper pred
    grasp_pred_list = []
    if H_grasps_pred is not None:
        if H_grasps_pred_colors is None:
            H_grasps_pred_colors = [[0, 0, 255]] * H_grasps_pred.shape[0]  # blue
        else:
            assert len(H_grasps_pred_colors) == H_grasps_pred.shape[0]
        for i in range(H_grasps_pred.shape[0]):
            # gripper
            _color = H_grasps_pred_colors[i]
            _grasp_pred = create_gripper_marker_o3d(color=_color)  # default: blue
            _grasp_pred.transform(H_grasps_pred[i])
            grasp_pred_list.append({f"grasp-pred-{i}": _grasp_pred})

    scene_geoms = [*grasp_pred_list]
    if mesh_obj is not None:
        scene_geoms.append({"object": mesh_obj})
    if pc_surf is not None:
        scene_geoms.append({"pc": pc_surf})
    return scene_geoms


def _make_scene_renderer(geoms, h, w):
    # geoms is a list of key, value pairs. ref: get_scene_geoms_o3d()
    render = o3d.visualization.rendering.OffscreenRenderer(width=w, height=h)

    # define material
    mtrl = vis.rendering.MaterialRecord()
    mtrl.shader = "defaultLitTransparency"
    mtrl.base_roughness = 0.01
    mtrl.base_reflectance = 0.25
    mtrl.thickness = 1.0
    mtrl.transmission = 0.25

    # add geometries to scene
    for geom in geoms:
        for k, v in geom.items():
            render.scene.add_geometry(k, v, mtrl)
    render.scene.set_background([0.8, 0.8, 0.8, 1.0])
    return render


def render_write_o3d(geoms, out_path):
    # geoms is a list of key, value pairs. ref: get_scene_geoms_o3d()

    # setup renderer
    h, w = 800, 800
    render = _make_scene_renderer(geoms, h, w)

    # using object bounds:
    center = None
    half = None
    for g in geoms:
        for k, v in g.items():
            if k == "object":
                center = np.array(v.get_center(), dtype=np.float32)
                ext = np.array(v.get_max_bound(), dtype=np.float32) - np.array(
                    v.get_min_bound(), dtype=np.float32
                )
                half = ext / 2
    half = half * 2

    # re-center geometries
    for geom in geoms:
        for k, v in geom.items():
            geom_tf = render.scene.get_geometry_transform(k)
            geom_tf[:3, -1] -= center
            render.scene.set_geometry_transform(k, geom_tf)
    center = np.array([0, 0, 0], dtype=np.float32)

    low = min(center - half)
    high = max(center + half)
    aspect = h / w

    render.scene.camera.set_projection(
        vis.rendering.Camera.Projection.Ortho,
        low,
        high,
        low * aspect,
        high * aspect,
        0.001,
        50,
    )

    # hacks
    half *= 1.5
    half[0] *= 0.5
    half[1] *= -0.5

    render.scene.camera.look_at(
        center,
        center + half,
        [0, 0, 1],
    )

    # Render and write to filepath
    img = render.render_to_image()
    o3d.io.write_image(str(out_path), img)
