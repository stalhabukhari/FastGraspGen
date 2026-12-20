import os
import glob
import random
import pickle
from pathlib import Path

import numpy as np
import torch
import trimesh
import open3d as o3d
import h5py
from rich import print
from torch.utils.data import Dataset
from scipy.stats import special_ortho_group


from lib_data.common import parse_yaml_file
from lib_data.partial_pc import (
    render_partial_pointcloud,
    views_to_tfs,
    get_pc_mask_per_H,
)


def get_fibonacci_sphere(num_points):
    points = []
    phi = np.pi * (np.sqrt(5.0) - 1.0)  # golden angle in radians
    for i in range(num_points):
        y = 1 - (i / float(num_points - 1)) * 2  # y goes from 1 to -1
        radius = np.sqrt(1 - y * y)  # radius at y
        theta = phi * i  # golden angle increment
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        points += [np.array([x, y, z])]
    points = np.stack(points)
    return points


class AcronymGrasps:
    """Grasps of an ACRONYM grasp file (.h5; Eppner et al. 2021, arXiv:2011.09584) and
    the path (relative to data_dir) and scale of its object mesh."""

    def __init__(self, filename, data_dir=None):
        self.data_dir = data_dir

        if not filename.endswith(".h5"):
            raise RuntimeError("Unknown file ending:", filename)
        with h5py.File(filename, "r") as data:
            self.mesh_fname = data["object/file"][()].decode("utf-8")
            self.mesh_scale = data["object/scale"][()]
        self.mesh_type = self.mesh_fname.split("/")[1]
        self.mesh_id = self.mesh_fname.split("/")[-1].split(".")[0]

        self.grasps, self.success = self.load_grasps(filename)
        good_idxs = np.argwhere(self.success == 1)[:, 0]
        bad_idxs = np.argwhere(self.success == 0)[:, 0]
        self.good_grasps = self.grasps[good_idxs, ...]
        self.bad_grasps = self.grasps[bad_idxs, ...]

    def load_grasps(self, filename):
        """Load transformations and qualities of grasps from an ACRONYM HDF5 file.

        Args:
            filename (str): HDF5 file name.

        Returns:
            np.ndarray: Homogenous matrices describing the grasp poses. 2000 x 4 x 4.
            np.ndarray: List of binary values indicating grasp success in simulation.
        """
        with h5py.File(filename, "r") as data:
            T = np.array(data["grasps/transforms"])
            success = np.array(data["grasps/qualities/flex/object_in_gripper"])
        return T, success

    def load_mesh(self):
        mesh_path_file = os.path.join(self.data_dir, self.mesh_fname)
        mesh = trimesh.load(mesh_path_file, file_type="obj", force="mesh")

        mesh.apply_scale(self.mesh_scale)
        if type(mesh) == trimesh.scene.scene.Scene:
            mesh = trimesh.util.concatenate(mesh.dump())
        return mesh

    def load_mesh_o3d(self):
        mesh_path_file = os.path.join(self.data_dir, self.mesh_fname)
        mesh = o3d.io.read_triangle_mesh(mesh_path_file)
        mesh.scale(self.mesh_scale, center=[0, 0, 0])
        return mesh

    def sampled_pc_filename_from_mesh_fname(self):
        mesh_filepath = Path(os.path.join(self.data_dir, self.mesh_fname))
        obj_instance = mesh_filepath.stem
        obj_class = mesh_filepath.parent.stem

        mesh_sampled_pc_dir = Path(self.data_dir) / "mesh_sampled_pc"
        pc_filepath = (
            mesh_sampled_pc_dir / obj_class / f"{obj_instance}_{self.mesh_scale}.npy"
        )
        return pc_filepath

    def write_mesh_sampled_pc(self, n_points=5000):
        mesh = self.load_mesh()
        pc = mesh.sample(n_points)

        npy_filepath = self.sampled_pc_filename_from_mesh_fname()
        if not npy_filepath.parent.exists():
            if not npy_filepath.parent.parent.exists():
                npy_filepath.parent.parent.mkdir(parents=False, exist_ok=True)
            npy_filepath.parent.mkdir(parents=False, exist_ok=True)
        print(f"Saving sampled point cloud {pc.shape} to: {npy_filepath}")
        np.save(npy_filepath, pc)

    def sdf_filename_from_mesh_fname(self):
        mesh_fname = self.mesh_fname
        mesh_type = mesh_fname.split("/")[1]
        mesh_name = mesh_fname.split("/")[-1]
        filename = mesh_name.split(".obj")[0]
        sdf_filepath = Path(self.data_dir) / "sdf" / mesh_type / (filename + ".json")
        return sdf_filepath

    def write_sdf_npy_from_json_file(self):
        """sdf/<cat>/<id>.json (a pickle) -> sdf/<cat>/<id>_<scale>.npy: [N, 4] float32
        rows (xyz, sdf) in the metric mesh frame (mesh_scale applied)."""
        mesh_scale = self.mesh_scale
        sdf_filepath = self.sdf_filename_from_mesh_fname()
        with open(sdf_filepath, "rb") as f:
            sdf_dict = pickle.load(f)

        loc = sdf_dict["loc"]
        scale = sdf_dict["scale"]
        xyz = (sdf_dict["xyz"] + loc) * scale * mesh_scale
        sdf = sdf_dict["sdf"] * scale * mesh_scale

        xyz_sdf = np.hstack([xyz, sdf.reshape(-1, 1)]).astype(np.float32)
        npy_filepath = sdf_filepath.parent / f"{sdf_filepath.stem}_{mesh_scale}.npy"
        print(f"Saving SDF coords,values {xyz_sdf.shape} to: {npy_filepath}")
        np.save(npy_filepath, xyz_sdf)


def get_grasp_files(data_dir, class_types, filter_good_grasps=True):
    grasps_dir = os.path.join(data_dir, "grasps")
    grasp_files = []
    for class_type_i in class_types:
        cls_grasps_files = sorted(glob.glob(grasps_dir + "/" + class_type_i + "/*.h5"))

        for grasp_file in cls_grasps_files:
            g_obj = AcronymGrasps(grasp_file, data_dir=data_dir)

            ## Grasp File ##
            if filter_good_grasps and g_obj.good_grasps.shape[0] > 0:
                grasp_files.append(grasp_file)
            elif not filter_good_grasps:
                grasp_files.append(grasp_file)
    return grasp_files


class AcronymPcSdfDataset(Dataset):
    """PointCloud + SDF + Grasps Dataset, after the data pipeline of
    SE(3)-DiffusionFields (Urain et al. ICRA 2023, arXiv:2209.03855).

    Objects come from the split file `split_fp` ({"objects": {category: {object_id:
    [grasp file, ...]}}}); `split` selects a sub-tree (train/val) when the file holds several.
    Reads data_dir/grasps/<cat>/*.h5 and the numpy files of
    `python data.py -cn data_prep` (mesh_sampled_pc/, sdf/); partial clouds are
    rendered from the meshes on the fly.
    """

    def __init__(
        self,
        data_dir,
        split_fp,
        split=None,
        num_grasps=200,
        num_pts=1000,
        num_pts_dist=None,
        data_scale=8.0,
        aug_rotation=True,
        one_obj=False,
        partial=False,
    ):
        self.data_dir = data_dir

        data_split = parse_yaml_file(Path(split_fp))["objects"]
        if split is not None:
            data_split = data_split[split]

        # flatten
        self.grasp_files = []
        for objcat, objcat_data in data_split.items():
            for objid, fnames in objcat_data.items():
                for fname in fnames:
                    grasp_fp = f"{data_dir}/grasps/{objcat}/{fname}"
                    self.grasp_files.append(grasp_fp)

        ## Variables on Data
        self.num_grasps = num_grasps
        self.num_pts = num_pts
        self.num_pts_dist = num_pts_dist
        self.aug_rotation = aug_rotation
        self.one_obj = one_obj
        self.partial = partial

        ## Visualization
        self.data_scale = data_scale
        self.use_sdf = num_pts_dist is not None and num_pts_dist > 0

    def __len__(self):
        return len(self.grasp_files)

    # ----------- helpers -----------
    def get_graspobj_for_object(self, obj_idx):
        grasps_obj = AcronymGrasps(self.grasp_files[obj_idx], data_dir=self.data_dir)
        return grasps_obj

    def _get_grasps(self, grasp_obj, pc=None):
        H_all = grasp_obj.good_grasps
        if pc is not None:  # for training with partial point clouds
            pts_thres = 10
            H_grasps = np.zeros((0, 4, 4), dtype=np.float32)
            rix = np.arange(H_all.shape[0])
            np.random.shuffle(rix)
            s = 0
            w = 10
            c = 0
            c_max = 5
            while True:
                idxs = rix[s : s + self.num_grasps * w]
                H_samp = H_all[idxs]

                # check for validity
                H_samp_msk = get_pc_mask_per_H(H_samp, pc)
                H_samp_msk = H_samp_msk.sum(axis=-1) >= pts_thres
                H_samp = H_samp[H_samp_msk]

                s += self.num_grasps * w
                if H_samp.shape[0] == 0:
                    c += 1
                    if c >= c_max:
                        # avoiding infinite loops
                        return None
                    continue
                H_grasps = np.concatenate([H_grasps, H_samp], axis=0)
                if H_grasps.shape[0] >= self.num_grasps:
                    H_grasps = H_grasps[: self.num_grasps]
                    break
                if s >= len(rix):
                    s = 0
                    c += 1
                    if c >= c_max:
                        # avoiding infinite loops
                        return None
                    continue
        else:
            rix = np.random.randint(low=0, high=H_all.shape[0], size=self.num_grasps)
            H_grasps = grasp_obj.good_grasps[rix, ...]
        return H_grasps

    def _get_mesh_pc_partial(self, grasp_obj):
        mesh = grasp_obj.load_mesh()
        # sample pcs from centered mesh
        center = mesh.centroid
        mesh = mesh.apply_translation(-center)

        width, height = 1000, 1000
        fx = fy = 200.0  # focal length in pixels (tweak as needed)
        near, far = 0.001, 200
        num_views = 1000
        view_vecs = get_fibonacci_sphere(num_views)
        # sample only 1 view:
        while True:
            rand_idx = np.random.randint(0, num_views)
            view_vecs_sub = view_vecs[[rand_idx]]
            camTs = views_to_tfs(mesh, view_vecs_sub)
            camT = camTs[0]

            # trimesh + embree
            pc, *_ = render_partial_pointcloud(
                mesh,
                camT,
                fx,
                fy,
                width,
                height,
                near=near,
                far=far,
                n_points=self.num_pts,
            )
            pc = pc + center
            if pc.shape[0] == self.num_pts:
                break
        assert pc.shape == (self.num_pts, 3)
        return pc

    def _get_sdf_from_npy(self, grasp_obj):
        sdf_filepath = grasp_obj.sdf_filename_from_mesh_fname()
        mesh_scale = grasp_obj.mesh_scale
        npy_filepath = sdf_filepath.parent / f"{sdf_filepath.stem}_{mesh_scale}.npy"
        xyz_sdf = np.load(npy_filepath, mmap_mode="r")

        rix = np.random.permutation(xyz_sdf.shape[0])
        xyz = xyz_sdf[rix[: self.num_pts_dist], :3]
        sdf = xyz_sdf[rix[: self.num_pts_dist], -1]
        return xyz, sdf

    def _get_mesh_pcl_from_npy(self, grasp_obj):
        """
        load pc from npy via mmap
        requires pre-sampled pc via: python data.py -cn data_prep
        """
        pc_filepath = grasp_obj.sampled_pc_filename_from_mesh_fname()
        pc = np.load(pc_filepath, mmap_mode="r")
        rix = np.random.permutation(pc.shape[0])[: self.num_pts]
        pc = pc[rix]
        assert pc.shape == (self.num_pts, 3)
        return pc

    # ----------- loader -----------
    def __getitem__(self, index):
        if self.one_obj:
            index = 500

        ## Sample surface pc and grasps
        if self.partial:
            done = False
            while not done:
                ## Fetch grasp obj ##
                grasps_obj = self.get_graspobj_for_object(index)
                H_grasps = None
                for _ in range(5):  # tries
                    ## Sample surface pointCloud
                    pc_surf = self._get_mesh_pc_partial(grasps_obj)
                    ## Sample grasps (good only)
                    H_grasps = self._get_grasps(grasps_obj, pc=pc_surf)
                    if H_grasps is not None:
                        done = True
                        break
                if not done:
                    # select another object
                    index = (
                        (random.randint(0, len(self) - 1)) if not self.one_obj else 500
                    )
        else:
            ## Fetch grasp obj ##
            grasps_obj = self.get_graspobj_for_object(index)
            ## Sample surface pointCloud
            pc_surf = self._get_mesh_pcl_from_npy(grasps_obj)
            ## Sample grasps (good only)
            H_grasps = self._get_grasps(grasps_obj)

        ## Sample SDF
        if self.use_sdf:
            xyz, sdf = self._get_sdf_from_npy(grasps_obj)

        # --- rescale, recenter, rotate ---
        # rescale
        pc_surf = pc_surf * self.data_scale
        H_grasps[..., :3, -1] = H_grasps[..., :3, -1] * self.data_scale
        if self.use_sdf:
            xyz = xyz * self.data_scale
            sdf = sdf * self.data_scale

        # re-center
        pc_surf_mean = np.mean(pc_surf, axis=0)
        pc_surf = pc_surf - pc_surf_mean
        H_grasps[..., :3, -1] = H_grasps[..., :3, -1] - pc_surf_mean
        if self.use_sdf:
            xyz = xyz - pc_surf_mean

        if self.aug_rotation:
            # sample random rotation
            rand_R = special_ortho_group.rvs(3)
            rand_H = np.eye(4)
            rand_H[:3, :3] = rand_R

            # apply random rotation
            pc_surf = np.einsum("mn,bn->bm", rand_R, pc_surf)
            H_grasps = np.einsum("mn,bnk->bmk", rand_H, H_grasps)
            if self.use_sdf:
                xyz = np.einsum("mn,bn->bm", rand_R, xyz)

        data_sample = {
            "index": torch.tensor([index]).long(),
            "H_grasps": torch.from_numpy(H_grasps).float(),  # 6DoF grasps
            "pc_surf": torch.from_numpy(pc_surf).float(),  # surface point cloud
            "pc_surf_mean": torch.from_numpy(
                pc_surf_mean
            ).float(),  # mean of surface point cloud
            "data_scale": self.data_scale,
        }
        if self.use_sdf:
            _data_sample = {
                "sdf_xyz": torch.from_numpy(xyz).float(),  # sample sdf locations
                "sdf_dist": torch.from_numpy(sdf).float(),  # sdf values at xyz
            }
            data_sample.update(_data_sample)
        if self.aug_rotation:
            data_sample["rand_R"] = torch.from_numpy(rand_R).float()
        return data_sample
