from pathlib import Path

from hydra.utils import instantiate

from lib_data import common as cmn
from lib_wkspace.common import (
    eval_render,
    load_model,
    load_session_cfg,
    select_sampler,
    sess_dir_of,
)


class ValWorkspace:
    """Re-runs the training-time render eval on a checkpoint, once per nsteps entry.

    Args:
        cfg: configs/val.yaml
    """

    def __init__(self, cfg):
        assert cfg.split in ["train", "val"], f"Invalid split: {cfg.split}"
        self.cfg = cfg
        self.ckpt = Path(cfg.ckpt)
        sess_cfg = load_session_cfg(sess_dir_of(self.ckpt))
        split_cfg = sess_cfg[cfg.split]

        # the session's dataset for the split, without rotation augmentation
        self.dataset = instantiate(
            sess_cfg.dataset,
            **{**split_cfg.dataset, "data_dir": cfg.data_dir, "aug_rotation": False},
        )
        self.data_idxs = split_cfg.render_idxs if cfg.idxs is None else cfg.idxs
        assert (
            self.data_idxs is not None
        ), f"No render_idxs configured for split={cfg.split}"

        self.model, self.epoch = load_model(
            sess_cfg, select_sampler(cfg, sess_cfg), self.ckpt
        )

        self.render_dir = Path(cfg.out_dir)
        self.render_dir.mkdir(exist_ok=True, parents=True)

    def run(self):
        for nsteps in self.cfg.nsteps:
            eval_render(
                self.model,
                self.dataset,
                self.data_idxs,
                nsteps,
                self.render_dir,
                self.cfg.split,
                self.epoch,
            )
        cmn.print_highlight(f"[Done] {self.ckpt}")
