import open3d as o3d

from lib_data.vis import (
    create_gripper_marker_o3d,
    get_gripper_control_pts,
    get_panda_hand_o3d,
)


class GripperGroup:
    def __init__(self, scale=1.0):
        self.scale = scale

        self.H = None

    def update_H(self, H):
        """
        H: B x 4 x 4
        """
        self.H = H

    def _get_gripper_mesh(self, panda=False):
        if panda:
            return get_panda_hand_o3d(scale=self.scale)
        return create_gripper_marker_o3d(scale=self.scale)

    def get_gripper_meshes(self, panda=False):
        assert self.H is not None
        geoms = []
        for H in self.H:
            g = self._get_gripper_mesh(panda=panda)
            g.transform(H)
            geoms.append(g)
        return geoms

    def _get_gripper_swept_volume(self):
        ctrl_pts = get_gripper_control_pts(scale=self.scale)
        width = abs(ctrl_pts[2, 0] - ctrl_pts[3, 0])  # x
        height = abs(0.01) * self.scale  # y
        depth = abs(ctrl_pts[4, 2] - ctrl_pts[2, 2])  # z

        offset = ctrl_pts[1]
        offset[0] = -width / 2
        offset[1] = -height / 2

        # swept volume as a thin box
        grip_plane = o3d.geometry.TriangleMesh.create_box(
            width=width, height=height, depth=depth
        )
        grip_plane.translate(offset, relative=True)
        grip_plane.compute_vertex_normals()
        return grip_plane

    def get_gripper_swept_volumes(self):
        assert self.H is not None
        geoms = []
        for H in self.H:
            g = self._get_gripper_swept_volume()
            g.transform(H)
            geoms.append(g)
        return geoms
