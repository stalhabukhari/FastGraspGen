"""
Train a grasp model; the workspace and all its parts are instantiated from the config.

Usage: python train.py [-cn train_rmf] [desc=...] [+debug=one_obj] [resume_sess=runs-dir/<sess>]
Config: configs/train_rmf.yaml; any key can be overridden as key=value.
"""

import hydra

from lib_wkspace.common import run_workspace


@hydra.main(config_path="configs", config_name="train_rmf", version_base="1.3")
def main(cfg):
    return run_workspace(cfg)


if __name__ == "__main__":
    main()
