#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p results weights
python run.py
python verify.py > results/verification.json
python diagnostics.py > results/fisher.json
python discovery.py > results/acquisition.json
python structure.py > results/structure.json
python direct.py
python scaling.py
python copy_stress.py
python anchors.py
python summarize.py > results/summary.json
python query.py weights/joint-17-0.05.npz example.json > results/query-example.json
