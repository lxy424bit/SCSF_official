# SCSF: Self-Contrastive Single-Forward Learning

Code for the SCSF training procedure: layer-wise Forward-Forward training with
single-forward feature-domain contrastive pairing. Run all commands below from
the repository root (the scripts use relative paths `./data`, `./weights`, and
`config.json`).

## Requirements

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended (Tiny-ImageNet training is slow on CPU). If you need
a CUDA build of PyTorch, install `torch` and `torchvision` from the matching
index at https://pytorch.org/get-started/locally/ first.

## Repository layout

```
SCSF_CIFAR.py / SCSF_STL.py / SCSF_TinyImageNet.py   main SCSF training scripts
run_tiny.sh                                          Tiny-ImageNet two-phase launcher
readout_scsf.py                                      linear readout from released checkpoints
config.json                                          layer configs and training/readout settings
scsf_config.py                                       shared config, runtime and layer helpers
weights/                                             released checkpoints (CIFAR-10, Tiny-ImageNet)
data/                                                datasets (auto-downloaded if missing)
ablations/                                           input-domain-sum (IDS) and PostNorm variants
eqnorm/                                              equal-norm (EQNORM) control + calibration JSONs
probe/probe_scsf.py                                  representation-collapse diagnostics
LICENSE                                              license and attribution
```

## Datasets

- **CIFAR-10 / STL-10**: downloaded automatically by `torchvision` into `./data`
  when absent.
- **Tiny-ImageNet**: the Tiny scripts download and extract
  `http://cs231n.stanford.edu/tiny-imagenet-200.zip` into
  `./data/tiny-imagenet-200/tiny-imagenet-200` when absent.

## Main experiments

Default hyperparameters are set inside the scripts; no arguments are needed.
`--concats` marks the pairing layers: `1` = feature-domain pairing
(`stdnorm -> conv -> x + x`), `0` = plain convolutional layer.

### CIFAR-10

```bash
python SCSF_CIFAR.py
```

Defaults: `--NL 3`, `--concats 1 0 1`, `--seed_num 1234`, softplus loss. Add
`--save_model` to save layer weights to `weights/SCSF_CIFAR_l{i}.pth`.

### STL-10

```bash
python SCSF_STL.py
```

Defaults: `--NL 4`, `--concats 1 1 1 1`, `--seed_num 1234`. Weights are saved
to `weights/SCSF_STL_l{i}.pth`.

### Tiny-ImageNet (two phases)

```bash
bash run_tiny.sh
```

The script runs the two phases serially; only `--NL` and `--concats` differ:

- Phase A: `--NL 2 --concats 1 1` — trains and saves layers 0–1
  (`weights/SCSF_TinyImageNet_l0.pth`, `_l1.pth`).
- Phase B: `--NL 5 --concats 1 0 0 0 1` — loads layers 0–1 frozen, trains
  layers 2–4, then runs the linear readout and saves all five layers.

The frozen-layer count is inferred from `--NL` (`freezelayer = 0` for `NL=2`,
`2` for `NL=5`). Training with saving enabled overwrites checkpoints of the
same name under `weights/`.

Each training script prints `[TIME]` lines with per-epoch wall-clock time and
peak GPU memory (`peak_alloc` / `peak_reserved`).

## Readout from released checkpoints

The released CIFAR-10 and Tiny-ImageNet checkpoints can be evaluated without
retraining the backbone: the script loads `weights/SCSF_<DATASET>_l{i}.pth` and
runs the linear readout only.

```bash
python readout_scsf.py --dataset cifar
python readout_scsf.py --dataset tiny
```

STL-10 is not supported here because its checkpoints are not distributed: the
last STL layer alone is about 340 MB, which exceeds the GitHub per-file size
limit, so there are no released STL weights to read out. Train `SCSF_STL.py`
first if you need STL-10 results.

## Representation probe

Computes effective rank, kNN accuracy (k = 20), uniformity, and alignment of
the representation at each layer.

```bash
python probe/probe_scsf.py --dataset cifar
python probe/probe_scsf.py --dataset tiny
```

The probe loads `weights/SCSF_<DATASET>_l{i}.pth`. For STL-10, train the model
first or provide checkpoints via `--weights-dir`.

## Ablations

Both ablation variants use the same command-line interface as the main scripts.
For CIFAR-10 and STL-10 the defaults apply, so no arguments are needed.

Input-domain sum (IDS) — pairing layers sum the two inputs and then convolve:

```bash
python ablations/SCSF_CIFAR_ids.py
python ablations/SCSF_STL_ids.py
```

PostNorm — pairing layers concatenate the pair and normalize each half before
convolution:

```bash
python ablations/SCSF_CIFAR_postnorm.py
python ablations/SCSF_STL_postnorm.py
```

Tiny-ImageNet ablations are also two-phase; only `--NL` and `--concats` differ:

```bash
# IDS
python ablations/SCSF_TinyImageNet_ids.py --NL 2 --concats 1 1
python ablations/SCSF_TinyImageNet_ids.py --NL 5 --concats 1 0 0 0 1
# PostNorm
python ablations/SCSF_TinyImageNet_postnorm.py --NL 2 --concats 1 1
python ablations/SCSF_TinyImageNet_postnorm.py --NL 5 --concats 1 0 0 0 1
```

Variant checkpoints are written under variant-specific names
(`weights/SCSF_<DATASET>_ids_l{i}.pth`, `weights/SCSF_<DATASET>_postnorm_l{i}.pth`).

## Equal-norm control (EQNORM)

The EQNORM control rescales the positive and negative features to a common norm
before goodness. `eqnorm/calib_*_eqnorm.json` contains the per-layer calibrated
thresholds (`th1_eq`, `th2_eq`); the same values are the script defaults, so
`--calib_json` is optional.

```bash
python eqnorm/SCSF_CIFAR_eqnorm.py --calib_json eqnorm/calib_cifar_eqnorm.json
python eqnorm/SCSF_STL_eqnorm.py --calib_json eqnorm/calib_stl_eqnorm.json
python eqnorm/SCSF_TinyImageNet_eqnorm.py --NL 2 --concats 1 1 \
    --calib_json eqnorm/calib_timgnet_eqnorm.json
python eqnorm/SCSF_TinyImageNet_eqnorm.py --NL 5 --concats 1 0 0 0 1 \
    --calib_json eqnorm/calib_timgnet_eqnorm.json
```

## License

This repository is licensed under CC BY 4.0. Parts of the code are adapted
from the SCFF codebase; see `LICENSE` for attribution and the list of changes.
