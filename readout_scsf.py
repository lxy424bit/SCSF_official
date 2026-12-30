#!/usr/bin/env python
"""Linear readout from the released SCSF checkpoints (CIFAR-10, Tiny-ImageNet).

Loads weights/SCSF_<DATASET>_l{i}.pth, builds the SCSF layers with the same
configuration used in training, and runs the linear readout only (no backbone
training).  STL-10 checkpoints are not distributed, so STL-10 is not supported
here; train SCSF_STL.py first.

Usage:
    python readout_scsf.py --dataset cifar
    python readout_scsf.py --dataset tiny
"""
import argparse
import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from scsf_config import load_config, init_runtime, resolve_device, pair_batch

import torch

DEVICE = resolve_device(0)
init_runtime()

SPEC = {
    "cifar": dict(module="SCSF_CIFAR", cfg="CIFAR", NL=3,
                  act=["triangle", "triangle", "relu"], concats=[1, 0, 1],
                  weights="weights/SCSF_CIFAR_l{i}.pth",
                  out_dropout=0.2, Layer_out=[2, 1, 0]),
    "tiny": dict(module="SCSF_TinyImageNet", cfg="IMAGENET", NL=5,
                 act=["triangle", "triangle", "triangle", "triangle", "relu"],
                 concats=[1, 0, 0, 0, 1],
                 weights="weights/SCSF_TinyImageNet_l{i}.pth",
                 out_dropout=0.3, Layer_out=[1, 2, 3, 4]),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(SPEC), required=True)
    args = p.parse_args()
    s = SPEC[args.dataset]
    ref = importlib.import_module(s["module"])
    cfg = load_config(s["cfg"])

    nets, pools, extra = [], [], []
    for i in range(s["NL"]):
        net, pool, ep, _, _ = ref.create_layer(
            cfg["layer_configs"][i], cfg["opt_configs"][i],
            load_params=False, device=DEVICE, act=s["act"][i])
        net.load_state_dict(torch.load(s["weights"].format(i=i), map_location=DEVICE))
        net.concat = bool(s["concats"][i])
        net.eval()
        nets.append(net)
        pools.append(pool)
        extra.append(ep)

    config = ref.EvaluationConfig(
        device=DEVICE, dims=(1, 2, 3), dims_in=(1, 2, 3), dims_out=(1, 2, 3),
        stdnorm_out=True, out_dropout=s["out_dropout"], Layer_out=s["Layer_out"],
        pre_std=True, all_neurons=False)

    if args.dataset == "cifar":
        loaders = ref.get_train(batchsize=100, augment="no", Factor=1)
        ref.evaluate_model(nets, pools, extra, config, loaders, False, 0)
    else:
        loaders = ref.get_train(batchsize=200)
        # Dims: pooled feature size (C * H * W) per layer, as used by the readout
        with torch.no_grad():
            x = torch.zeros(1, 3, 64, 64, device=DEVICE)
            Dims = []
            for j, net in enumerate(nets):
                if net.concat:
                    x = ref.stdnorm(x, dims=(1, 2, 3))
                    x = net(x)
                    x, _ = pair_batch(x, x, p=1)
                else:
                    x = net(x)
                x = pools[j](net.act(x))
                Dims.append(x.shape[1] * x.shape[2] * x.shape[3])
        ref.evaluate_model(nets, pools, extra, config, loaders, False, Dims)


if __name__ == "__main__":
    main()
