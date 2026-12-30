"""Shared configuration, runtime and model utilities for the SCSF scripts.

All entry points import this module for dataset configuration, runtime
initialisation (seeding and backend flags) and the common layer primitives.
"""
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "config.json")
DATA_ROOT = os.path.join(ROOT, "data")
WEIGHTS_ROOT = os.path.join(ROOT, "weights")

DEFAULT_SEED = 1234
DATASET_SECTIONS = ("CIFAR", "STL_Parallel", "IMAGENET")

_LAYER_KEYS = (
    "num", "ch_in", "channels", "kernel_size", "pad", "padding_mode",
    "pooltype", "pool_size", "stride_size", "padding", "extra_pool_size",
)
_OPT_KEYS = ("lr", "weight_decay", "gamma")

_WEIGHT_PREFIX = {
    "CIFAR": "SCSF_CIFAR",
    "STL_Parallel": "SCSF_STL",
    "IMAGENET": "SCSF_TinyImageNet",
}

_DATASET_ALIASES = {
    "cifar": "CIFAR",
    "cifar10": "CIFAR",
    "stl": "STL_Parallel",
    "stl10": "STL_Parallel",
    "tiny": "IMAGENET",
    "tinyimagenet": "IMAGENET",
}


# ---------------------------------------------------------------------------
# Configuration loading and validation
# ---------------------------------------------------------------------------
def _read_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _validate_section(name, section):
    for key in ("layer_configs", "opt_configs"):
        if key not in section or not isinstance(section[key], list):
            raise KeyError(f"{name}.{key} must be a list")
    layers, opts = section["layer_configs"], section["opt_configs"]
    if len(layers) != len(opts):
        raise ValueError(f"{name}: layer_configs and opt_configs length mismatch")
    for i, (layer_cfg, opt_cfg) in enumerate(zip(layers, opts)):
        for key in _LAYER_KEYS:
            if key not in layer_cfg:
                raise KeyError(f"{name}.layer_configs[{i}] missing '{key}'")
        for key in _OPT_KEYS:
            if key not in opt_cfg:
                raise KeyError(f"{name}.opt_configs[{i}] missing '{key}'")
    return section


def _load_validated_config():
    config = _read_config()
    for name in DATASET_SECTIONS:
        if name not in config:
            raise KeyError(f"config.json missing section '{name}'")
        _validate_section(name, config[name])
    return config


CONFIG = _load_validated_config()


def load_config(section=None):
    """Return the full config dict, or a single dataset section."""
    if section is None:
        return CONFIG
    return CONFIG[section]


def dataset_section(dataset):
    """Resolve a short dataset name to its load_config() section name."""
    return _DATASET_ALIASES.get(str(dataset).lower(), dataset)


def weights_path(dataset, layer_index, variant=None):
    """Return the checkpoint path for a dataset layer."""
    prefix = _WEIGHT_PREFIX[dataset_section(dataset)]
    if variant:
        prefix = f"{prefix}_{variant}"
    return os.path.join(WEIGHTS_ROOT, f"{prefix}_l{layer_index}.pth")


# ---------------------------------------------------------------------------
# Runtime setup
# ---------------------------------------------------------------------------
def resolve_device(device_num=0):
    """Return the CUDA device string when available, otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda:{0}".format(device_num)
    return "cpu"


def _configure_determinism():
    """Enable deterministic cuDNN settings for reproducible runs."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_runtime(seed=DEFAULT_SEED):
    """Seed all RNGs and configure deterministic execution for a run."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    _configure_determinism()
    return seed


def cuda_memory_snapshot():
    """Return current/peak CUDA memory in MiB, or (0, 0) on CPU."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (torch.cuda.memory_allocated() / 1024 ** 2,
            torch.cuda.max_memory_allocated() / 1024 ** 2)


# ---------------------------------------------------------------------------
# Pair construction helpers
# ---------------------------------------------------------------------------
def _validate_pair_inputs(batch_pos1, batch_pos2, p):
    if batch_pos1.shape != batch_pos2.shape:
        raise ValueError("paired batches must have the same shape")
    if p < 1:
        raise ValueError("p must be >= 1")


def pair_batch(batch_pos1, batch_pos2, p=1, concat=False):
    """Build the positive and negative inputs used by a pairing layer.

    With ``concat=False`` the two views are combined additively; with
    ``concat=True`` they are concatenated along the channel dimension.
    """
    _validate_pair_inputs(batch_pos1, batch_pos2, p)
    return get_pos_neg(batch_pos1, batch_pos2, p=p, concat=concat)


def get_pos_neg(batch_pos1, batch_pos2, p=1, concat=False):
    """Build the positive and negative inputs for SCSF pairing layers."""
    if concat:
        batch_pos = torch.cat((batch_pos1, batch_pos2), dim=1)
    else:
        batch_pos = batch_pos1 + batch_pos2

    batch_negs = _sample_negative_batch(batch_pos1, batch_pos2, p, concat=concat)
    return batch_pos, batch_negs


# ---------------------------------------------------------------------------
# Common layer primitives
# ---------------------------------------------------------------------------
def stdnorm(x, dims=[1, 2, 3]):
    x = x - torch.mean(x, dim=(dims), keepdim=True)
    x = x / (1e-10 + torch.std(x, dim=(dims), keepdim=True))
    return x


class standardnorm(nn.Module):
    def __init__(self, dims=[1, 2, 3]):
        super(standardnorm, self).__init__()
        self.dims = dims

    def forward(self, x):
        x = x - torch.mean(x, dim=(self.dims), keepdim=True)
        x = x / (1e-10 + torch.std(x, dim=(self.dims), keepdim=True))
        return x


class L2norm(nn.Module):
    def __init__(self, dims=[1, 2, 3]):
        super(L2norm, self).__init__()
        self.dims = dims

    def forward(self, x):
        return x / (x.norm(p=2, dim=(self.dims), keepdim=True) + 1e-10)


class triangle(nn.Module):
    def __init__(self):
        super(triangle, self).__init__()

    def forward(self, x):
        x = x - torch.mean(x, axis=1, keepdims=True)
        return F.relu(x)


class EvaluationConfig:
    """Container for the supervised readout / evaluation settings."""

    def __init__(self, device, dims, dims_in, dims_out, stdnorm_out, out_dropout,
                 Layer_out, pre_std, all_neurons):
        self.device = device
        self.dims = dims
        self.dims_in = dims_in
        self.dims_out = dims_out
        self.stdnorm_out = stdnorm_out
        self.out_dropout = out_dropout
        self.Layer_out = Layer_out
        self.pre_std = pre_std
        self.all_neurons = all_neurons


class CustomStepLR(StepLR):
    """Step schedule used for supervised training of the linear readout."""

    def __init__(self, optimizer, nb_epochs):
        threshold_ratios = [0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9]
        self.step_thresold = [int(nb_epochs * r) for r in threshold_ratios]
        super().__init__(optimizer, -1, False)

    def get_lr(self):
        if self.last_epoch in self.step_thresold:
            return [group['lr'] * 0.5
                    for group in self.optimizer.param_groups]
        return [group['lr'] for group in self.optimizer.param_groups]


# ---------------------------------------------------------------------------
# Small experiment helpers
# ---------------------------------------------------------------------------
def save_json(path, payload):
    """Write a JSON-serialisable payload to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def load_json(path):
    """Read a JSON file from disk."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def format_duration(seconds):
    """Format an elapsed time in seconds for progress logs."""
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes)}m{seconds:.0f}s"
