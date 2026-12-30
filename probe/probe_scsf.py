#!/usr/bin/env python
"""Representation-collapse diagnostics (E3) for the released SCSF checkpoints.

Computes effective rank (spectral entropy), kNN accuracy (k=20), uniformity and
alignment of the representation at every layer, following the released SCSF
forward path:

  concat=1 (pairing layer): stdnorm -> conv -> x + x -> pool(act)
  concat=0 (plain layer)  : conv -> pool(act)

Usage:
    python probe/probe_scsf.py --dataset cifar|stl|tiny
"""
import argparse
import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from scsf_config import load_config, init_runtime, resolve_device, pair_batch

import torch
import torch.nn.functional as F

DEVICE = resolve_device(0)
init_runtime()
DIMS = (1, 2, 3)

SPEC = {
    "cifar": dict(module="SCSF_CIFAR", cfg="CIFAR", NL=3,
                  act=["triangle", "triangle", "relu"], concats=[1, 0, 1],
                  weights="weights/SCSF_CIFAR_l{i}.pth",
                  ref_split="train", ref_n=50000, qry_split="test", qry_n=10000),
    "stl": dict(module="SCSF_STL", cfg="STL_Parallel", NL=4,
                act=["triangle", "triangle", "relu", "triangle"], concats=[1, 1, 1, 1],
                weights="weights/SCSF_STL_l{i}.pth",
                ref_split="sup", ref_n=5000, qry_split="test", qry_n=8000),
    "tiny": dict(module="SCSF_TinyImageNet", cfg="IMAGENET", NL=5,
                 act=["triangle", "triangle", "triangle", "triangle", "relu"],
                 concats=[1, 0, 0, 0, 1],
                 weights="weights/SCSF_TinyImageNet_l{i}.pth",
                 ref_split="train", ref_n=20000, qry_split="val", qry_n=10000),
}


def build(ds):
    s = SPEC[ds]
    ref = importlib.import_module(s["module"])
    cfg = load_config(s["cfg"])
    nets, pools, extra = [], [], []
    for i in range(s["NL"]):
        net, pool, ep, _, _ = ref.create_layer(
            cfg["layer_configs"][i], cfg["opt_configs"][i],
            load_params=False, device=DEVICE, act=s["act"][i])
        net.load_state_dict(torch.load(s["weights"].format(i=i), map_location=DEVICE))
        net.eval()
        net.concat = bool(s["concats"][i])
        nets.append(net)
        pools.append(pool)
        extra.append(ep)
    return ref, s, nets, pools, extra


def get_loaders(ref, s):
    if s["module"] == "SCSF_CIFAR":
        tr, _, te, _ = ref.get_train(batchsize=500, augment="no", Factor=1)
        loaders = {"train": tr, "test": te}
    elif s["module"] == "SCSF_STL":
        _, _, te, sup = ref.get_train(batchsize=500, augment="no", Factor=1)
        loaders = {"sup": sup, "test": te}
    else:
        tr, va, _, _ = ref.get_train(batchsize=500)
        loaders = {"train": tr, "val": va}
    for v in loaders.values():
        v.num_workers = 0
    return loaders


@torch.no_grad()
def feats_of(ref, s, nets, pools, extra, loader, max_n):
    per = [[] for _ in range(s["NL"])]
    labels = []
    n = 0
    for x, y in loader:
        x = x.to(DEVICE)
        for j, net in enumerate(nets):
            if net.concat:
                x = ref.stdnorm(x, dims=DIMS)
                x = net(x)
                x, _ = pair_batch(x, x, p=1)
            else:
                x = net(x)
            x = pools[j](net.act(x))
            out = extra[j](x)
            out = ref.stdnorm(out, dims=DIMS)
            per[j].append(out.flatten(1).to(torch.float16).cpu())
        labels.append(y)
        n += x.shape[0]
        if n >= max_n:
            break
    feats = [torch.cat(v, 0) for v in per]
    labels = torch.cat(labels, 0)
    k = min(max_n, feats[0].shape[0], labels.shape[0])
    return [f[:k] for f in feats], labels[:k]


def effective_rank(f):
    x = f.to(DEVICE).float()
    x = x - x.mean(0, keepdim=True)
    n, d = x.shape
    if d > n:
        gram = (x @ x.t()) / max(1, n)
        ev = torch.linalg.eigvalsh(gram.double())
    else:
        cov = (x.t() @ x) / max(1, n)
        ev = torch.linalg.eigvalsh(cov.double())
    ev = torch.clamp(ev, min=0)
    sv = torch.sqrt(ev)
    sv = sv[sv > 0]
    p = sv / sv.sum()
    ent = -(p * torch.log(p)).sum()
    return float(torch.exp(ent))


def knn_acc(f_train, y_train, f_test, y_test, k=20):
    a = F.normalize(f_train.to(DEVICE).float(), dim=1)
    b = F.normalize(f_test.to(DEVICE).float(), dim=1)
    ytr = y_train.to(DEVICE)
    yte = y_test.to(DEVICE)
    correct = 0
    chunk = 512
    for s in range(0, b.shape[0], chunk):
        sim = b[s:s + chunk] @ a.t()
        idx = sim.topk(k, dim=1).indices
        labs = ytr[idx]
        pred = torch.zeros(labs.shape[0], dtype=torch.long, device=DEVICE)
        for r in range(labs.shape[0]):
            pred[r] = torch.mode(labs[r]).values
        correct += int((pred == yte[s:s + chunk]).sum())
    return correct / b.shape[0]


def uniformity_alignment(f, y, t=2.0, n_pairs=2000, seed=0):
    x = F.normalize(f.to(DEVICE).float(), dim=1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = x.shape[0]
    i = torch.randint(0, N, (n_pairs,), generator=g)
    j = torch.randint(0, N, (n_pairs,), generator=g)
    d2 = (x[i.to(DEVICE)] - x[j.to(DEVICE)]).pow(2).sum(1)
    uni = float(torch.log(torch.exp(-t * d2).mean()) / t)
    yi = y.to(DEVICE)
    i2 = torch.randint(0, N, (n_pairs,), generator=g).to(DEVICE)
    order = torch.argsort(yi)
    y_sorted = yi[order]
    same = []
    for idx in i2.tolist():
        lo = int(torch.searchsorted(y_sorted, yi[idx]))
        hi = int(torch.searchsorted(y_sorted, yi[idx], right=True))
        pos = order[lo + (idx % max(1, hi - lo))]
        same.append(int(pos))
    same = torch.tensor(same, device=DEVICE)
    al = float((x[i2] - x[same]).pow(2).sum(1).mean())
    return uni, al


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(SPEC), required=True)
    p.add_argument("--weights-dir", default=None,
                   help="Optional alternative weights directory (default: weights/)")
    args = p.parse_args()

    if args.weights_dir is not None:
        for k in SPEC:
            SPEC[k]["weights"] = os.path.join(args.weights_dir, "SCSF_%s_l{i}.pth" % {
                "cifar": "CIFAR", "stl": "STL", "tiny": "TinyImageNet"}[k])

    ref, s, nets, pools, extra = build(args.dataset)
    loaders = get_loaders(ref, s)
    print(f"### scsf {args.dataset}", flush=True)
    ftr, ytr = feats_of(ref, s, nets, pools, extra, loaders[s["ref_split"]], s["ref_n"])
    fte, yte = feats_of(ref, s, nets, pools, extra, loaders[s["qry_split"]], s["qry_n"])
    for i in range(s["NL"]):
        a, b = ftr[i], fte[i]
        er = effective_rank(a)
        kn = knn_acc(a, ytr, b, yte)
        uni, al = uniformity_alignment(b, yte)
        print(f"l{i}\tdim={a.shape[1]}\terank={er:.1f}\tknn={kn*100:.2f}\t"
              f"uniformity={uni:.3f}\talignment={al:.4f}", flush=True)


if __name__ == "__main__":
    main()
