# Fast Generative Grasping

<!-- Shields-->
[<img src="https://img.shields.io/badge/arXiv-%230077B5.svg?&style=plastic&logo=arxiv&labelColor=ff0000&color=ffffff" />](https://arxiv.org/abs/2608.26076)
[<img src="https://img.shields.io/badge/Demos-%230077B5.svg?&style=plastic&logo=youtube&labelColor=cd201f&color=ffffff" />](https://youtu.be/hTlnZfDrh74?si=va3x-xHpwRw-pox_)

Official implementation for "Fast Generative Grasping via Lie Group-Constrained MeanFlow"

## TL;DR

We formulate MeanFlow on the product Lie group $\mathrm{SO}(3) \times \mathbb{R}^3$ that samples reliable grasps in $\leq5$ network evaluations, matching state-of-the-art diffusion and flow-based models on the ACRONYM dataset at millisecond-scale inference latency (up to $39\times$ speed-up).

## setup

Requires [pixi](https://pixi.sh) and an NVIDIA driver supporting CUDA 12.8.

```sh
pixi install
pixi shell
```

Without a display (training and evaluation render offscreen): `sudo apt install libdrm-dev mesa-common-dev`, then `pixi shell -e headless`.

## dataset

`data-dir/` holds the ACRONYM grasps ([Eppner et al. 2021](https://arxiv.org/abs/2011.09584)), their ShapeNetSem meshes and SDF samples; the dataset code follows SE(3)-DiffusionFields ([Urain et al. 2023](https://arxiv.org/abs/2209.03855)):

- `grasps/<Category>/<Category>_<mesh id>_<scale>.h5`
- `meshes/<Category>/<mesh id>.obj`
- `sdf/<Category>/<mesh id>.json` (a pickle), also for the test categories

The train/val and test splits are in `data-splits/`. Write the numpy point clouds and SDFs of the training and test categories:

```sh
python data.py -cn data_prep
python data.py -cn data_prep classes=[Car,Donut,Laptop,Pencil,RubiksCube,Spoon]
```

## train

```sh
python train.py                  # 9000 epochs (configs/train_rmf.yaml)
python train.py +debug=one_obj   # quick check: one object, 1000 epochs
```

Writes `runs-dir/<datetime>_rmf/` with `checkpoints/ckpt_best.pth` (best 1-step valid rate on val), `tensorboard/` and `config.yaml`.

## eval

```sh
python eval.py ckpt=runs-dir/<sess>/checkpoints/ckpt_best.pth
```

Samples 100 grasps per test object with one sampling step, checks them against the mesh, and writes the grasps, renders and `test-info.yaml` (valid rate, sampling time) to `tests-dir/test-split/<sess>/<run>/`. `seed` (default: 0) makes the results reproducible.

## advanced

The scripts are configured with [Hydra](https://hydra.cc) from `configs/`: `-cn <name>` selects a config, `key=value` overrides a key, `--cfg job` prints the composed config. A dataset outside `data-dir/` is set with `dataset.data_dir=<path>` for training and `data_dir=<path>` for the scripts that read the dataset or meshes.

```sh
# training
python train.py -cn train_rmf_partial                # partial point clouds
python train.py desc=rmf_v2 training.epochs=100      # desc names the session
python train.py resume_sess=runs-dir/<sess>          # continue from its latest checkpoint, in a new session
python train.py -m seed=0,1,2                        # one run per seed

# sampling: sampler=<name> from configs/sampler/; nsteps (default: 1) sets the steps
python eval.py ckpt=... split=val sampler=annealed_flow nsteps=4
python eval.py -m ckpt=... seed=0,1,2

# frozen partial point clouds
python data.py -cn create_ds_partial sess_dir=runs-dir/<sess> seeds=[0,1,2]
python eval.py -cn test_ds_partial ckpt=... pc_dir=data-partial/0

# training-time render eval (renders to tmp/); mesh checks of saved grasps
python eval.py -cn val ckpt=...
python eval.py -cn validate_grasps dir=tests-dir/test-split/<sess>/<run> headless=true

# dataset: train/val split, test split, statistics
python data.py -cn data_curate
python data.py -cn data_curate test=true classes=[Car,Donut,Laptop,Pencil,RubiksCube,Spoon]
python data.py

# real-world point cloud (.npy N x 3, or any format Open3D reads); writes <name>.rmf.grasps.npy next to it, in its frame
python eval_rw.py ckpt=... object_pc=pc.npy num_samples=10
```

## Citation

```bibtex
@article{bukhari26,
  title={Fast Generative Grasping via Lie Group-Constrained MeanFlow},
  author={Bukhari, S. Talha and Wei, Yi and Ni, Ruiqi and Kingston, Zachary and Bera, Aniket},
  journal={arXiv preprint arXiv:2608.26076},
  year={2026}
}
```

## Acknowledgement

We thank the authors of the following repositories, which we adapt code from:
- https://github.com/robotgradient/grasp_diffusion
- https://github.com/FlyingGiraffe/vnn
- https://github.com/dongyeop3813/Protein-RMF

## License

Code is released under the MIT License. See the LICENSE file for more details. The licenses of the adapted code are in THIRD_PARTY_LICENSES.
