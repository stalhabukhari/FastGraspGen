"""
Curate, preprocess and summarize the dataset; the task is the config's _target_.

Usage:
  python data.py                                       # dataset statistics (read-only)
  python data.py -cn data_curate [test=true classes=[Cat1,Cat2]]   # data-splits/ yml files
  python data.py -cn data_prep [classes=[Mug,Cup]] [npts=10000]    # mesh-sampled pc and sdf as numpy
  python data.py -cn create_ds_partial sess_dir=runs-dir/<sess> seeds=[0,1,2]   # frozen partial clouds
Config: configs/<name>.yaml (default: data_summary); any key can be overridden as key=value.
"""

import hydra

from lib_wkspace.common import run_workspace


@hydra.main(config_path="configs", config_name="data_summary", version_base="1.3")
def main(cfg):
    return run_workspace(cfg)


if __name__ == "__main__":
    main()
