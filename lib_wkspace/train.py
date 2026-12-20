import copy
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from rich import print
from rich.progress import track as rich_trackbar
from torch import multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from lib_nn.common import torch_utils
from lib_data import common as cmn
from lib_wkspace.common import eval_render, per_epoch_metrics, seed_everything


class TrainWorkspace:
    """Trains cfg.model on cfg.dataset; the session dir holds checkpoints, renders,
    TensorBoard logs and the resolved config.yaml read by the test scripts.

    ckpt_best is selected on the per-epoch metric cfg.training.ckpt_metric (ckpt_mode: min
    or max), e.g. loss/val or a render-eval metric such as eval/valid_rate/val.

    Args:
        cfg: resolved training config (configs/train_*.yaml)
        output_dir: session dir; defaults to the Hydra run dir
    """

    def __init__(self, cfg, output_dir=None):
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.sess_dir = Path(output_dir or HydraConfig.get().runtime.output_dir)
        if cfg.mp_spawn:
            mp.set_start_method("spawn", force=True)
        self.device = torch.device(cfg.device)

        # ----- datasets -----
        self.train_set = instantiate(cfg.dataset, **cfg.train.dataset)
        self.train_loader = DataLoader(self.train_set, **cfg.train.loader)
        self.do_val = cfg.val.do
        if self.do_val:
            self.val_set = instantiate(cfg.dataset, **cfg.val.dataset)
            self.val_loader = DataLoader(self.val_set, **cfg.val.loader)
        self.render_idxs = {
            "train": cfg.train.render_idxs,
            "val": cfg.val.render_idxs if self.do_val else None,
        }

        # ----- model + optimizer -----
        self.total_epochs = cfg.training.epochs
        self.epoch_save_period = cfg.training.epoch_save_period
        self.render_save_period = cfg.training.render_save_period
        self.epoch_now = 0
        # its value is stored as the checkpoint's val_loss
        self.ckpt_metric = cfg.training.ckpt_metric
        self.ckpt_mode = cfg.training.ckpt_mode
        assert self.ckpt_mode in ["min", "max"], f"Invalid ckpt_mode: {self.ckpt_mode}"
        if self.ckpt_metric.startswith("eval/"):
            assert (
                self.render_save_period > 0
                and self.epoch_save_period % self.render_save_period == 0
            ), f"{self.ckpt_metric} needs every save epoch to be a render epoch"

        self.model = instantiate(cfg.model).to(self.device)

        # ----- setup -----
        self.ckpt_save_dir = self.sess_dir / "checkpoints"
        # Hydra reuses an existing run dir: fail rather than mix two runs' checkpoints
        self.ckpt_save_dir.mkdir()
        if any(idxs is not None for idxs in self.render_idxs.values()):
            self.render_dir = self.sess_dir / "renders"
            self.render_dir.mkdir()
        # resolved cfg, read back by the test/val scripts; OmegaConf keeps the key
        # order, which sets the order in which Hydra builds the model's sub-modules
        OmegaConf.save(cfg, self.sess_dir / "config.yaml")

        # opt
        param_groups = [
            {"params": getattr(self.model, name).parameters(), "lr": lr}
            for name, lr in cfg.training.lr_per_group.items()
        ]
        self.opt = instantiate(cfg.optimizer)(param_groups)

        # metrics
        self.best_val_loss = torch.inf if self.ckpt_mode == "min" else -torch.inf

    def run(self):
        if self.cfg.resume_sess is not None:
            self.resume(sess_dir=Path(self.cfg.resume_sess))
        self.train_val_loop()
        cmn.print_highlight(f"[Done] {self.sess_dir.name}")
        return self.best_val_loss

    def is_better(self, val, ref):
        return val < ref if self.ckpt_mode == "min" else val > ref

    def init_tensorboard(self, dir, purge_step=None):
        self.writer = SummaryWriter(log_dir=str(dir), purge_step=purge_step)

    @staticmethod
    def _set_rng_state(state_dict):
        """Restores the RNG states a checkpoint holds, if any; save_checkpoint
        stores none."""
        torch_rng_state = state_dict.get("torch_rng_state", None)
        if torch_rng_state is not None:
            torch.set_rng_state(torch_rng_state)

        torch_cuda_rng_state_all = state_dict.get("torch_cuda_rng_state_all", None)
        if torch_cuda_rng_state_all is not None:
            torch.cuda.set_rng_state_all(torch_cuda_rng_state_all)

        numpy_random_state = state_dict.get("numpy_random_state", None)
        if numpy_random_state is not None:
            np.random.set_state(numpy_random_state)

        python_random_state = state_dict.get("python_random_state", None)
        if python_random_state is not None:
            random.setstate(python_random_state)

    def save_checkpoint(self, idx, val_loss, best=False):
        if best:
            save_path = self.ckpt_save_dir / "ckpt_best.pth"
        else:
            save_path = self.ckpt_save_dir / f"ckpt_{idx:03}_{val_loss}.pth"
        state_dict = {
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "epoch": idx,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "ckpt_metric": self.ckpt_metric,
        }
        torch_utils.torch_save_dict(d=state_dict, filepath=save_path)

    def resume(self, sess_dir):
        ckpt_dir = sess_dir / "checkpoints"
        ckpt_files = [i for i in ckpt_dir.glob("*.pth") if "best" not in i.name]
        assert len(ckpt_files) > 0, f"No checkpoint in {ckpt_dir}"
        ckpt_files = sorted(ckpt_files, key=lambda x: int(x.name.split("_")[1]))
        ckpt_file = ckpt_files[-1]
        state_dict = torch.load(ckpt_file)

        self.model.load_state_dict(state_dict["model"])
        try:
            self.opt.load_state_dict(state_dict["opt"])
        except:
            print("[red]x Optimizer state couldn't be loaded[/red]")
        self.epoch_now = state_dict["epoch"]
        # checkpoints without ckpt_metric were selected on loss/val
        ckpt_metric = state_dict.get("ckpt_metric", "loss/val")
        if ckpt_metric == self.ckpt_metric:
            # best of both: checkpoints saved before the best-loss update was moved ahead
            # of save_checkpoint store the best loss from before their own epoch
            best = state_dict.get("best_val_loss", self.best_val_loss)
            val = state_dict["val_loss"]
            self.best_val_loss = val if self.is_better(val, best) else best
        else:
            print(
                f"[red]x ckpt_best restarts: checkpoint selected on {ckpt_metric}[/red]"
            )
        self._set_rng_state(state_dict)

        print(f"Resuming from checkpoint: {ckpt_file}")
        print(f"Epoch: {self.epoch_now}, Best {self.ckpt_metric}: {self.best_val_loss}")

        # preparation
        shutil.copy2(ckpt_file, self.sess_dir / "checkpoints")
        if (ckpt_dir / "ckpt_best.pth").exists():
            shutil.copy2(ckpt_dir / "ckpt_best.pth", self.sess_dir / "checkpoints")
        tb_dst = self.sess_dir / "tensorboard"
        tb_src = sess_dir / "tensorboard"
        if tb_dst.exists():
            shutil.rmtree(tb_dst)
        if tb_src.exists():
            shutil.copytree(tb_src, tb_dst)
        self.epoch_now += 1

    def log_scalars_to_tensorboard(self, scalar_dict, epoch):
        """routine to log per-epoch metrics to tensorboard"""
        for key in scalar_dict:
            self.writer.add_scalar(key, scalar_dict[key], epoch)

    def train_step(self, data_batch):
        self.model.train()
        self.opt.zero_grad()

        data_batch = torch_utils.tensorsDict2Device(data_batch, device=self.device)

        loss, metrics_dict = self.model.train_step(data_batch)
        loss.backward()
        self.opt.step()

        return metrics_dict

    @torch.no_grad()
    def val_step(self, data_batch):
        self.model.eval()
        data_batch = torch_utils.tensorsDict2Device(data_batch, device=self.device)

        loss, metrics_dict = self.model.eval_step(data_batch)

        return metrics_dict

    def do_epoch(self, epoch, train_or_val):
        assert train_or_val in ["train", "val"], f"Invalid mode: {train_or_val}"
        if train_or_val == "train":
            torch.cuda.reset_peak_memory_stats(device=self.device)
            dataloader = self.train_loader
        else:
            dataloader = self.val_loader

        epoch_metrics_dict = dict()

        # iterations
        for data_batch in rich_trackbar(
            dataloader, description=f"Working on {train_or_val} set"
        ):
            if train_or_val == "train":
                step_dict = self.train_step(data_batch=data_batch)
            else:
                step_dict = self.val_step(data_batch=data_batch)

            for met in step_dict:
                if met not in epoch_metrics_dict:
                    epoch_metrics_dict[met] = torch.zeros(1, dtype=torch.float32).cpu()
                epoch_metrics_dict[met] += step_dict[met]

        per_epoch_dict = per_epoch_metrics(
            metrics_dict=epoch_metrics_dict,
            iterations=len(dataloader),
            train_or_val=train_or_val,
        )
        if train_or_val == "train":
            mem_max_B = torch.cuda.max_memory_allocated(device=self.device)
            per_epoch_dict["mem_max_GB"] = mem_max_B / (1024**3)

        self.log_scalars_to_tensorboard(scalar_dict=per_epoch_dict, epoch=epoch)
        return per_epoch_dict

    def do_eval(self, epoch, train_or_val):
        """Render eval on the split's render_idxs, once per training.eval_nsteps entry;
        returns the metrics of all of them."""
        assert train_or_val in ["train", "val"], f"Invalid mode: {train_or_val}"
        dataset = self.train_set if train_or_val == "train" else self.val_set
        data_idxs = self.render_idxs[train_or_val]
        if data_idxs is None:
            return {}
        dataset = copy.deepcopy(dataset)  # to avoid affecting training aug
        dataset.aug_rotation = False  # disable aug for rendering
        self.model.eval()  # train_step leaves the model in train mode (dropout)

        eval_dict = {}
        for nsteps in self.cfg.training.eval_nsteps:
            per_epoch_dict = eval_render(
                self.model,
                dataset,
                data_idxs,
                nsteps,
                self.render_dir,
                train_or_val,
                epoch,
            )
            self.log_scalars_to_tensorboard(scalar_dict=per_epoch_dict, epoch=epoch)
            eval_dict.update(per_epoch_dict)
        return eval_dict

    def train_val_loop(self):
        self.init_tensorboard(
            dir=self.sess_dir / "tensorboard", purge_step=self.epoch_now
        )
        # ----------- some stats ------------
        print("Samples per epoch:")
        print(f"Train: {len(self.train_set)}")
        if self.do_val:
            print(f"Val: {len(self.val_set)}")
        print("Iterations per epoch:")
        print(f"Train: {len(self.train_loader)}")
        if self.do_val:
            print(f"Val: {len(self.val_loader)}")
        # -----------------------------------

        for epoch in range(self.epoch_now, self.total_epochs + 1):
            print("-" * 20)
            print(f" > Epoch {epoch}/{self.total_epochs}")

            # start of epoch routine
            sched_weights = self.model.at_epoch_begin(epoch)
            if sched_weights:
                self.log_scalars_to_tensorboard(sched_weights, epoch)

            # read and log learning rate:
            self.log_scalars_to_tensorboard(
                {
                    f"lr/param_group_{i}": pg["lr"]
                    for i, pg in enumerate(self.opt.param_groups)
                },
                epoch,
            )

            torch.cuda.synchronize()
            t0 = cmn.get_datetime()

            train_dict = self.do_epoch(epoch=epoch, train_or_val="train")

            torch.cuda.synchronize()
            tn = cmn.get_datetime()

            print(" Epoch Time: {}".format(tn - t0))

            save = epoch % self.epoch_save_period == 0 and epoch > 0
            render = (
                self.render_save_period > 0
                and epoch > 0
                and epoch % self.render_save_period == 0
            )

            metrics = {}
            if save:
                if self.do_val:
                    metrics.update(self.do_epoch(epoch=epoch, train_or_val="val"))
                else:
                    metrics.update(train_dict)

            # render grasps
            if render:
                metrics.update(self.do_eval(epoch=epoch, train_or_val="train"))
                if self.do_val:
                    metrics.update(self.do_eval(epoch=epoch, train_or_val="val"))

            if save:
                if not self.do_val:
                    # without validation, the train metrics stand in for the val ones
                    metrics = {
                        k.replace("/train", "/val"): v for k, v in metrics.items()
                    }
                val_loss = metrics[self.ckpt_metric]

                # update best first, so every checkpoint stores the current best
                is_best = self.is_better(val_loss, self.best_val_loss)
                if is_best:
                    self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss)
                if is_best:
                    self.save_checkpoint(epoch, val_loss, best=True)

            # end of epoch routine
            self.model.at_epoch_end(epoch)

            self.epoch_now += 1

        self.writer.flush()
        self.writer.close()
