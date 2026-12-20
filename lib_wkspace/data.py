"""
Dataset curation and preprocessing: train/val splits, mesh-sampled point clouds and SDFs as
numpy, and frozen partial point-cloud datasets.
"""

import hashlib
import math
import random
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from rich import print
from rich.progress import track as rich_trackbar

from lib_data import common as cmn
from lib_data import dataset_acronym as ds
from lib_data.partial_pc import (
    GT_SUFFIX,
    MANIFEST_FNAME,
    PC_SUFFIX,
    objcatid_scale_str,
)
from lib_wkspace.common import load_session_cfg, load_split_dataset

N_TRIES = 10


# ----------- splits -----------
def curate(data_dir, class_types, test=False):
    grasp_files = ds.get_grasp_files(data_dir, class_types)

    info = dict()
    obj_cat_ids = dict()
    for fp in grasp_files:
        fname = Path(fp).name
        obj_cat, obj_id, *_ = fname.split("_")

        if obj_cat not in obj_cat_ids:
            obj_cat_ids[obj_cat] = dict()
            info[obj_cat] = {"instances": 0, "files": 0}

        if obj_id not in obj_cat_ids[obj_cat]:
            obj_cat_ids[obj_cat][obj_id] = []
            info[obj_cat]["instances"] += 1

        obj_cat_ids[obj_cat][obj_id].append(fname)
        info[obj_cat]["files"] += 1

    dataset_full = {
        "objects": obj_cat_ids,
        "info": info,
    }

    suffix = "-test" if test else ""
    save_fp = Path("data-splits") / f"curated{suffix}.yml"
    cmn.write_yaml_file(dataset_full, save_fp)
    print(f"[green]+ Curated: {save_fp}[/green]")


def split_train_val(prop):
    curated = cmn.parse_yaml_file(Path("data-splits") / "curated.yml")
    objects = curated["objects"]

    split_data = {"train": {}, "val": {}}
    split_info = {
        "train": dict(),
        "val": dict(),
    }

    for obj_cat, obj_data in objects.items():
        split_data["train"][obj_cat] = dict()
        split_data["val"][obj_cat] = dict()

        split_info["train"][obj_cat] = {"instances": 0, "files": 0}
        split_info["val"][obj_cat] = {"instances": 0, "files": 0}

        obj_ids = sorted(obj_data.keys())
        n_ids = len(obj_ids)
        n_val = max(math.floor(n_ids * prop), 1)
        n_train = n_ids - n_val

        random.shuffle(obj_ids)
        ids_train = obj_ids[:n_train]
        ids_val = obj_ids[n_train:]

        for obj_id, files in obj_data.items():

            if obj_id in ids_train:
                split_data["train"][obj_cat][obj_id] = files

                split_info["train"][obj_cat]["instances"] += 1
                split_info["train"][obj_cat]["files"] += len(files)
            elif obj_id in ids_val:
                split_data["val"][obj_cat][obj_id] = files

                split_info["val"][obj_cat]["instances"] += 1
                split_info["val"][obj_cat]["files"] += len(files)

    dataset_split = {
        "objects": split_data,
        "info": split_info,
    }

    save_fp = Path("data-splits") / "splitted.yml"
    cmn.write_yaml_file(dataset_split, save_fp)
    print(f"[green]+ Splitted: {save_fp}[/green]")


def data_curate(cfg):
    """Lists the grasp files of cfg.classes in data-splits/curated[-test].yml; unless
    cfg.test, also splits their instances into data-splits/splitted.yml (train/val).

    Args:
        cfg: configs/data_curate.yaml
    """
    curate(cfg.data_dir, cfg.classes, test=cfg.test)

    if not cfg.test:
        # train-val split
        random.seed(cfg.seed)
        split_train_val(cfg.val_prop)


# ----------- mesh-sampled point clouds and SDFs -----------
def process_grasp_file(grasp_file, data_dir, npts):
    # module-level: Pool pickles it by name
    grasp_obj = ds.AcronymGrasps(grasp_file, data_dir=data_dir)
    grasp_obj.write_mesh_sampled_pc(n_points=npts)
    grasp_obj.write_sdf_npy_from_json_file()
    print(f"+ Done: {grasp_obj.mesh_fname}")


def data_prep(cfg):
    """Writes the mesh-sampled point clouds and SDFs of cfg.classes as numpy, for faster I/O.

    Args:
        cfg: configs/data_prep.yaml
    """
    data_dir = Path(cfg.data_dir)

    # fetch grasp files
    grasp_files = ds.get_grasp_files(
        data_dir=data_dir, class_types=cfg.classes, filter_good_grasps=True
    )
    print("Total grasp files:", len(grasp_files))

    # process grasp files; chunksize=1 so that a failure does not skip the other files of
    # its chunk; the first worker error is raised once all files are processed
    n_cpus = cpu_count()
    print(f"CPU count: {n_cpus}")
    with Pool(processes=(n_cpus - 1)) as pool:
        pool.starmap(
            process_grasp_file,
            [(grasp_file, data_dir, cfg.npts) for grasp_file in grasp_files],
            chunksize=1,
        )

    print("Done")


# ----------- frozen partial point-cloud datasets -----------
def seed_for_object(seed: int, name: str) -> int:
    """Per-object RNG seed, derived from the object name rather than its index, so that
    a single object can be regenerated and clouds do not shift when the split changes.
    """
    return int(hashlib.md5(f"{seed}-{name}".encode()).hexdigest()[:8], 16)


def save_npy_atomic(fp: Path, arr: np.ndarray):
    """Write through a temp file, so an interrupted run never leaves a truncated .npy
    that a later resume would mistake for a finished one."""
    tmp_fp = fp.parent / f"{fp.stem}.tmp.npy"
    np.save(tmp_fp, arr)
    tmp_fp.replace(fp)


def is_rendered(pc_fp: Path, gt_fp: Path, num_pts: int, num_grasps: int) -> bool:
    """Whether an earlier run already wrote this object, with the expected shapes."""
    if not (pc_fp.exists() and gt_fp.exists()):
        return False
    for fp, shape in [(pc_fp, (num_pts, 3)), (gt_fp, (num_grasps, 4, 4))]:
        on_disk = np.load(fp, mmap_mode="r").shape
        assert on_disk == shape, f"{fp}: shape {on_disk} != {shape}"
    return True


def render_object(dset, grasps_obj):
    """Partial cloud + the grasps visible in it. All randomness is the global numpy RNG.

    None when no view yields enough visible grasps; the object is then skipped rather
    than aborting the run. Seeding is per-object, so a re-run reproduces the failure.
    """
    for _ in range(N_TRIES):
        pc = dset._get_mesh_pc_partial(grasps_obj)
        H_grasps_gt = dset._get_grasps(grasps_obj, pc=pc)
        if H_grasps_gt is not None:
            return pc, H_grasps_gt
    return None


def create_seed_dataset(dset, seed: int, out_dir: Path, split: str):
    out_dir.mkdir(exist_ok=True, parents=True)
    print(f"> Seed {seed}: {len(dset)} objects -> {out_dir}")

    pc_fnames = []
    failed = []
    seen = set()
    n_reused = 0
    for idx in rich_trackbar(range(len(dset)), description=f"seed {seed}"):
        grasps_obj = dset.get_graspobj_for_object(idx)
        name = objcatid_scale_str(grasps_obj)
        # a collision would silently overwrite an earlier object
        assert name not in seen, f"Duplicate object in split: {name}"
        seen.add(name)

        pc_fp = out_dir / f"{name}{PC_SUFFIX}"
        gt_fp = out_dir / f"{name}{GT_SUFFIX}"

        # resume an interrupted run: seeding is per-object, so keeping what is already
        # on disk yields exactly the dataset an uninterrupted run would have produced
        if is_rendered(pc_fp, gt_fp, dset.num_pts, dset.num_grasps):
            n_reused += 1
            pc_fnames.append(pc_fp.name)
            continue

        np.random.seed(seed_for_object(seed, name))
        rendered = render_object(dset, grasps_obj)
        if rendered is None:
            print(
                f"[red]x No visible grasps in {N_TRIES} renders, skipped: {name}[/red]"
            )
            failed.append(name)
            continue
        pc, H_grasps_gt = rendered

        # float32 throughout, matching the outputs of the test workspaces
        save_npy_atomic(pc_fp, pc.astype(np.float32))
        save_npy_atomic(gt_fp, H_grasps_gt.astype(np.float32))
        pc_fnames.append(pc_fp.name)

    manifest = {
        "seed": seed,
        "split": split,
        "data_dir": str(dset.data_dir),
        "num_pts": dset.num_pts,
        "num_grasps": dset.num_grasps,
        "files": pc_fnames,
        "failed": failed,
    }
    cmn.write_yaml_file(data=manifest, filepath=out_dir / MANIFEST_FNAME)
    print(
        f"+ Seed {seed}: {len(pc_fnames)} clouds"
        f" ({n_reused} reused, {len(pc_fnames) - n_reused} rendered) + manifest written"
    )
    if failed:
        print(f"[red]x Seed {seed}: {len(failed)} objects skipped: {failed}[/red]")


def create_ds_partial(cfg):
    """Materialize a seeded partial point-cloud dataset for reproducible testing.

    Partial clouds are rendered from random camera views inside the dataloader, so every
    test run sees different views. This freezes them: one subfolder per seed, each holding
    the rendered cloud and its visibility-filtered ground-truth grasps per object.

    Clouds and grasps are stored in the metric mesh frame (mesh_scale applied, not
    zero-centered), matching `AcronymGrasps.load_mesh_o3d()`. Re-running keeps whatever is
    already on disk, so an interrupted run resumes where it stopped.

    Args:
        cfg: configs/create_ds_partial.yaml
    """
    sess_cfg = load_session_cfg(Path(cfg.sess_dir))
    cmn.print_highlight(f"Configuration:\n{OmegaConf.to_yaml(sess_cfg)}")

    # the split's dataset as TestWorkspace builds it, with partial rendering forced on
    dset = load_split_dataset(sess_cfg, cfg, partial=True)

    out_dir = Path(cfg.out_dir)
    for seed in cfg.seeds:
        create_seed_dataset(dset, seed, out_dir / str(seed), cfg.split)

    cmn.print_highlight(f"[Done] {out_dir}")
