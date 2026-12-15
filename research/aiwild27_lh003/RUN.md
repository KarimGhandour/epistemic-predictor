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

AgentDojo dependencies live outside the main environment. In an isolated temporary directory set SERVICE to an absolute fresh path before running the following, keeping any existing checkout intact.

    mkdir -p "$SERVICE"
    git clone --no-checkout https://github.com/ethz-spylab/agentdojo.git "$SERVICE/repo"
    python -m experiments.lh003.service "$SERVICE/repo" "$SERVICE/code"
    uv pip install --target "$SERVICE/deps" -r research/aiwild27_lh003/agentdeps.txt
    export PYTHONPATH="src:.:$SERVICE/deps:$SERVICE/code/src"
    export LH003_RESULTS="$SERVICE/replay"
    python -m experiments.lh003.archive "$SERVICE/repo"

The clean-proposal audit reads only aggregate results from untrusted archived data. Reproduce the probe tables independently with python -m experiments.lh003.verification. About one minute of CPU with one BLAS thread. Use a fresh LH003_RESULTS.

## Recovery of C

Use the detached C freeze 4b690d036629b069982a898e6657e6d94ef43b63 with LH003_RESULTS an absolute path outside that tree. Verify C_FREEZE.sha256 there. For empty output run the C_PROTOCOL commands. For interrupted outputs verify each receipt against all files and the freeze, preserve valid pairs, quarantine partials outside the destination and feed only absent IDs into xargs. Run summarize_c exactly once in a clean analysis directory. The December recovery found no surviving pairs on disk after the workspace change. Recovery reproduces the same sample.

For D use the allowlist above. Set LH003_RESULTS to an absolute fresh output directory with the verified c/paired input tree present. Check D_FREEZE.sha256 at the D freeze.

    seq 0 47 | xargs -n1 -P4 python -m experiments.lh003.calendar paired
    python -m experiments.lh003.summarize_d

To reconstruct integration only, make c/pilot available and substitute integration with IDs 0..3. The old pilot code itself predates this integration. Summaries recheck all action arrays and per-batch receipts.

For C sensitivity use 2614c4e with verified C pairs and analysis in LH003_RESULTS. Per-pair workers require only their own completed C draw. Keep all outputs separate.

    seq 0 47 | xargs -n1 -P4 python -m experiments.lh003.sensitivity
    python -m experiments.lh003.sensitivity summary

For arbitrary dependence use python -m experiments.lh003.coupling with an empty coupled directory. No random training or hidden campaign data required.

Additional check after D analysis with the same PYTHONPATH and complete archive:

    python -m experiments.lh003.recheck

This reuses the exogenous generator and design solutions, reconstructs public decisions directly on arrays with original-coin intervals, and replays slot occupancy on a separate Boolean table. It reads evaluation permission only to compare records and measure outcomes. This is a computational reconstruction with shared components.

## Final analyses

Recreate in a fresh Git checkout with a fresh LH003_RESULTS as above. Receipt metadata, runtime and structural CPU timing naturally vary. Scripts that create receipts refuse overwrites. For a pure reanalysis link only the three archived c/paired, sensitivity/paired and calendar/paired subtrees into their respective fresh parent directories. Leave out all analysis subdirectories.

    python -m experiments.lh003.summarize_c
    python -m experiments.lh003.sensitivity summary
    python -m experiments.lh003.summarize_d
    python -m experiments.lh003.recheck
    python -m experiments.lh003.cap_audit
    python -m experiments.lh003.investigate
    python -m experiments.lh003.structures
    python -m experiments.lh003.coupling
    git clone --no-checkout https://github.com/google-research/ljer.git "$SERVICE/ljer"
    git -C "$SERVICE/ljer" show e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca:data/ratings.csv > "$SERVICE/ratings.csv"
    python -m experiments.lh003.bridge "$SERVICE/ratings.csv"

Run the following against the archived default result path. Regenerate figures only in a disposable checkout. Service-dependent tests require the pinned dependency path above.

    unset LH003_RESULTS
    python -m experiments.lh003.tables c
    python -m experiments.lh003.tables calendar
    python -m experiments.lh003.figures
    ruff check src tests experiments
    python -m pytest -q -o addopts=''
    sha256sum -c research/aiwild27_lh003/C_FREEZE.sha256
    sha256sum -c research/aiwild27_lh003/D_FREEZE.sha256
    sha256sum -c research/aiwild27_lh003/evidence.sha256
