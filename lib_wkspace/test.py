"""
Dataset evaluation: grasp sampling on a dataset split or on a frozen partial point-cloud
dataset, with mesh checks and renders, and the mesh check of saved grasp files.
"""

from pathlib import Path

import numpy as np
import torch
from rich import print

from lib_nn.common import torch_utils
from lib_data import gripper_mesh_checks as gcheck
from lib_data import vis
from lib_data import common as cmn
from lib_data.partial_pc import (
    GT_SUFFIX,
    MANIFEST_FNAME,
    PC_SUFFIX,
    objcatid_scale_str,
    parse_pc_fname,
)
from lib_wkspace.common import (
    load_model,
    load_session_cfg,
    load_split_dataset,
    render_item,
    sample_on_pc,
    seed_everything,
    select_sampler,
    sess_dir_of,
    timed_sample,
    to_vis_frame,
    valid_colors,
    warmup_model,
)

N_VIS = 5


def sampler_desc(sampler_cfg):
    """Compact name of a sampler config, for output dir names: target + parameters."""
    name = sampler_cfg._target_.rsplit(".", 1)[-1]
    params = [f"{key}{val}" for key, val in sampler_cfg.items() if key[0] != "_"]
    return "-".join([name, *params])


def run_name(cfg, sampler_cfg, split=None):
    """Output dir name of a test run, after the checkpoint, tag, split, sampler parameters
    and seed, so that two sampler configs or seeds do not overwrite each other's results.
    """
    parts = [
        Path(cfg.ckpt).name,
        cfg.desc,
        None if split is None else f"{split}split",
        sampler_desc(sampler_cfg),
        None if cfg.seed is None else f"seed{cfg.seed}",
    ]
    return "-".join(s for s in parts if s)


def check_and_save(save_path, name, H_grasps_pred, H_grasps_gt, mesh):
    """Mesh-checks the predicted grasps; writes them, the gt grasps and the per-grasp
    outcomes, which it returns."""
    valids = gcheck.valid_mask(H_grasps_pred, mesh=mesh)
    print(" - Valid rate:", np.mean(valids))
    np.save(save_path / f"{name}-grasp-pred.npy", H_grasps_pred)
    np.save(save_path / f"{name}{GT_SUFFIX}", H_grasps_gt)
    np.save(save_path / f"{name}-valids.npy", valids)
    return valids


def write_test_info(save_path, sess_dir, ckpt, sampling_times, valid_rates, **extra):
    """Summary of a test run: mean +- std of sampling time and valid rate."""
    sampling_time = f"{np.mean(sampling_times)} +- {np.std(sampling_times)}"
    valid_rate = f"{np.mean(valid_rates)} +- {np.std(valid_rates)}"
    print(f">> Sampling time: {sampling_time}")
    print(f">> Valid rate: {valid_rate}")

    sess_metadata = {
        "session_name": sess_dir.name,
        "ckpt_filename": ckpt.name,
        "sampling_time": sampling_time,
        "valid_rate": valid_rate,
        "num_objects": len(valid_rates),
        **extra,
    }
    cmn.write_yaml_file(data=sess_metadata, filepath=save_path / "test-info.yaml")


class TestWorkspace:
    """Samples grasps for every object of a dataset split; writes the grasps, mesh-check
    outcomes, renders and a summary to <out_dir>/<split>-split/<sess>/<run name>/.

    Args:
        cfg: configs/test.yaml
    """

    def __init__(self, cfg):
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.ckpt = Path(cfg.ckpt)
        self.sess_dir = sess_dir_of(self.ckpt)
        sess_cfg = load_session_cfg(self.sess_dir)
        self.test_set = load_split_dataset(sess_cfg, cfg)

        sampler_cfg = select_sampler(cfg, sess_cfg, nsteps=cfg.nsteps)
        self.model, _ = load_model(sess_cfg, sampler_cfg, self.ckpt)

        self.save_path = (
            Path(cfg.out_dir)
            / f"{cfg.split}-split"
            / self.sess_dir.name
            / run_name(cfg, sampler_cfg, split=cfg.split)
        )

    def run(self):
        num_samples = self.cfg.num_samples
        warmup_model(
            self.model, num_iters=self.cfg.warmup_iters, num_samples=num_samples
        )
        print(f"Full dataset size: {len(self.test_set)}")
        self.save_path.mkdir(exist_ok=True, parents=True)

        sampling_times, valid_rates = [], []
        for idx in range(len(self.test_set)):
            grasps_obj = self.test_set.get_graspobj_for_object(idx)
            # scale is part of the name: the same instance appears at several scales
            name = objcatid_scale_str(grasps_obj)
            print(f"Processing idx: {idx} | {name}")

            data_sample = torch_utils.tensorsDict2Device(
                self.test_set[idx], device=self.model.device
            )
            H_grasps_pred, tdelta = timed_sample(
                self.model, data_sample, num_samples=num_samples
            )
            sampling_times.append(tdelta)

            pc_surf, H_grasps_pred, H_grasps_gt = to_vis_frame(
                data_sample, H_grasps_pred
            )
            H_grasps_gt = H_grasps_gt[:num_samples]
            assert len(H_grasps_pred) == num_samples
            assert len(H_grasps_gt) == num_samples

            valids = check_and_save(
                self.save_path,
                name,
                H_grasps_pred,
                H_grasps_gt,
                mesh=grasps_obj.load_mesh_o3d(),
            )
            valid_rates.append(np.mean(valids))

            render_item(
                self.save_path / f"render-{name}.jpg",
                grasps_obj,
                data_sample,
                pc_surf,
                H_grasps_pred[:N_VIS],
                valids[:N_VIS],
                self.test_set.data_scale,
            )

        write_test_info(
            self.save_path,
            self.sess_dir,
            self.ckpt,
            sampling_times,
            valid_rates,
            num_grasps_per_object=num_samples,
            sampling_seed=self.cfg.seed,
        )
        cmn.print_highlight(f"[Done] {self.sess_dir.name}")


class TestPartialWorkspace:
    """Samples grasps for a frozen partial point-cloud dataset (`python data.py -cn
    create_ds_partial`).

    Clouds on disk are in the metric mesh frame; they are scaled and zero-centered for
    the network, and the centering is undone on the generated grasps so that they align
    with the clouds as stored. Outputs follow TestWorkspace's on-disk format, in
    <out_dir>/<seed>/<sess>/<run name>/.

    Args:
        cfg: configs/test_ds_partial.yaml
    """

    def __init__(self, cfg):
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.pc_dir = Path(cfg.pc_dir)
        assert self.pc_dir.exists(), f"Partial pc dataset not found: {self.pc_dir}"
        self.ckpt = Path(cfg.ckpt)
        self.sess_dir = sess_dir_of(self.ckpt)
        sess_cfg = load_session_cfg(self.sess_dir)

        sampler_cfg = select_sampler(cfg, sess_cfg, nsteps=cfg.nsteps)

        self.manifest = cmn.parse_yaml_file(self.pc_dir / MANIFEST_FNAME)
        print(f"Partial pc dataset size: {len(self.manifest['files'])} ({self.pc_dir})")
        assert self.manifest["files"], f"Empty partial pc dataset: {self.pc_dir}"
        if self.manifest.get("failed"):
            print(
                f"[red]x Dataset is missing {len(self.manifest['failed'])} objects[/red]"
            )
        assert self.manifest["num_grasps"] >= cfg.num_samples, (
            f"Dataset holds {self.manifest['num_grasps']} gt grasps"
            f" < {cfg.num_samples} samples"
        )

        self.model, _ = load_model(sess_cfg, sampler_cfg, self.ckpt)

        self.data_scale = float(sess_cfg.dataset.data_scale)

        # seed from the manifest, not the directory name: a renamed/copied dataset dir
        # still lands in the folder its clouds were actually generated with
        self.save_path = (
            Path(cfg.out_dir)
            / str(self.manifest["seed"])
            / self.sess_dir.name
            / run_name(cfg, sampler_cfg)
        )

    def run(self):
        num_samples = self.cfg.num_samples
        warmup_model(
            self.model, num_iters=self.cfg.warmup_iters, num_samples=num_samples
        )
        self.save_path.mkdir(exist_ok=True, parents=True)

        sampling_times, valid_rates = [], []
        for pc_fname in self.manifest["files"]:
            pc_fp = self.pc_dir / pc_fname
            objcatid, obj_cat, obj_id, mesh_scale = parse_pc_fname(pc_fp)
            # object identifier as written on disk (avoids re-formatting the scale)
            name = pc_fname[: -len(PC_SUFFIX)]
            print(f"Processing: {objcatid}")

            pc_surf = np.load(pc_fp).astype(np.float32)
            H_grasps_pred, tdelta = sample_on_pc(
                self.model,
                torch.from_numpy(pc_surf).to(self.model.device),
                self.data_scale,
                num_samples,
            )
            sampling_times.append(tdelta)
            assert len(H_grasps_pred) == num_samples

            # gt grasps are frozen with the cloud
            H_grasps_gt = np.load(self.pc_dir / f"{name}{GT_SUFFIX}")[:num_samples]
            assert len(H_grasps_gt) == num_samples

            mesh_fp = gcheck.get_mesh_filepath(self.cfg.data_dir, obj_cat, obj_id)
            assert mesh_fp.exists(), f"Mesh not found: {mesh_fp}"
            valids = check_and_save(
                self.save_path,
                name,
                H_grasps_pred,
                H_grasps_gt,
                mesh=gcheck.load_mesh_o3d(str(mesh_fp), mesh_scale),
            )
            valid_rates.append(np.mean(valids))

            # open3d (mesh is mutated in-place, hence a fresh load)
            scene_geoms = vis.get_scene_geoms_o3d(
                mesh_obj=gcheck.load_mesh_o3d(str(mesh_fp), mesh_scale),
                pc_surf=pc_surf,
                pc_surf_mean=np.zeros(3, dtype=np.float32),
                H_grasps_pred=H_grasps_pred[:N_VIS],
                H_grasps_pred_colors=valid_colors(valids[:N_VIS]),
            )
            # scale is part of the name: the same instance appears at several scales
            vis.render_write_o3d(scene_geoms, self.save_path / f"render-{name}.jpg")

        write_test_info(
            self.save_path,
            self.sess_dir,
            self.ckpt,
            sampling_times,
            valid_rates,
            num_grasps_per_object=num_samples,
            sampling_seed=self.cfg.seed,
            pc_dir=str(self.pc_dir),
            seed=self.manifest["seed"],
            split=self.manifest["split"],
        )
        cmn.print_highlight(
            f"[Done] {self.sess_dir.name} | data seed {self.manifest['seed']}"
        )


# ----------- saved results -----------
def validate_grasps(cfg):
    """Mesh checks of saved grasps: a single grasp file and/or a directory of gt grasps.

    Args:
        cfg: configs/validate_grasps.yaml
    """
    if cfg.fp is not None:
        checks = gcheck.check_file(Path(cfg.fp), cfg.data_dir)
        print(" Grasp Checks:")
        print(checks)

    if cfg.dir is not None:
        gcheck.check_dir(
            Path(cfg.dir),
            cfg.data_dir,
            n_grasps=10,
            headless=cfg.headless,
            pred_or_gt="gt",
        )
