"""
Evaluate trained checkpoints on the dataset; the task is the config's _target_.

Usage:
  python eval.py ckpt=runs-dir/<sess>/checkpoints/<ckpt>.pth [split=test] [sampler=<name>] [nsteps=1]
  python eval.py -cn val ckpt=... [split=val] [nsteps=[null,1,20]]         # training-time render eval
  python eval.py -cn test_ds_partial ckpt=... pc_dir=data-partial/<seed>    # frozen partial clouds
  python eval.py -cn validate_grasps dir=<dir of *-grasp-gt.npy> [headless=true]
Config: configs/<name>.yaml (default: test); any key can be overridden as key=value.
"""

import hydra

from lib_wkspace.common import run_workspace


@hydra.main(config_path="configs", config_name="test", version_base="1.3")
def main(cfg):
    return run_workspace(cfg)


if __name__ == "__main__":
    main()
