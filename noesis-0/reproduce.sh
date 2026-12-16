#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/run.py
python src/placement.py --out results
python src/verify.py
python src/arithmetic_audit.py
python src/latent.py
python src/order2.py
python src/query.py example.json --top 4 > results/example-posterior.json
