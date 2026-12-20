"""
Infer grasps on a real-world object point cloud; writes <object_pc>.rmf.grasps.npy.

Usage: python eval_rw.py ckpt=runs-dir/<sess>/checkpoints/<ckpt>.pth object_pc=pc.npy [num_samples=10] [debug=true]
Config: configs/test_rw.yaml; any key can be overridden as key=value.
"""

import hydra

from lib_wkspace.common import run_workspace


@hydra.main(config_path="configs", config_name="test_rw", version_base="1.3")
def main(cfg):
    return run_workspace(cfg)


if __name__ == "__main__":
    main()
