# Reproduction entry point

Use a disposable full Git checkout with tags, historical objects and Python 3.12. From the repository root run uv sync --locked --group dev. Activate .venv, set PYTHONPATH=src:. and OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1 (each variable separately). START.json and uv.lock pin the base. Regenerate only in an isolated checkout. Keep historic outcomes read-only. No locked outcomes are used.

    export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    sha256sum -c research/icml27_lh002/evidence.sha256
    python -m experiments.lh003.history
    python -m pytest tests/test_guardrail_e4.py tests/test_lh003_preflight.py

For paired replay create a new temporary directory, set ORIG to the current full repository path, unpack git archive 761afc3 src experiments results/OPEN-WORLD-001 configs there. Set DATA to the absolute mvlearn/datasets/UCImultifeature directory of the mvlearn/mvlearn mirror at 003dccea563926fca5d957f5bbf39c1494acfe94 after product rights checks. Check the six input hashes relative to DATA with research/icml27_lh002/external.sha256. From the archive root run in the same virtual environment with PYTHONPATH=src:.

    mkdir replay
    for i in 0 1 2 3; do python "$ORIG/experiments/lh003/replay.py" "$i" "$DATA" "$PWD/replay"; done

For v3.1 use CONFIRMATORY_HANDOFF.md. Do not set release variables for reproduction. The public ledger contains preflight receipts only.

For exact controls use an empty output directory (never replace registered evidence).

    LH003_RESULTS=/tmp/lh003-check python -m experiments.lh003.exact
    python -m pytest tests/test_lh003_exact.py tests/test_guardrail_e4.py
    sha256sum -c research/aiwild27_lh003/evidence.sha256
