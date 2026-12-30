#!/usr/bin/env bash
# Train SCSF on Tiny-ImageNet in two phases:
#   phase A: train and save layers 0-1
#   phase B: load layers 0-1 (frozen), train layers 2-4, then run the readout
# Only --NL and --concats differ between the two phases; freezelayer is
# inferred from --NL in SCSF_TinyImageNet.py.
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

"$PY" -u SCSF_TinyImageNet.py --NL 2 --concats 1 1
"$PY" -u SCSF_TinyImageNet.py --NL 5 --concats 1 0 0 0 1
