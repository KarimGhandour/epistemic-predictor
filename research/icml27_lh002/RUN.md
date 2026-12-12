# Reconstruction

Use a disposable checkout with the repository dependencies and source path. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 and PYTHONPATH=src:. before Python. Run from repository root. For a read of primary scores, run python -m experiments.ear002.lh_analyze and compare summary.json with git. For spot replay supply the pinned mvlearn/mvlearn directory datasets/UCImultifeature as the sole argument to python -m experiments.ear002.lh_verify. Compare hashes of input CSVs first (external.sha256 lists filenames relative to that directory). Replay checks one seed per study including recurrent and external, both contrasts across all pairs, utility identity and irrelevant-law equality. Compare loaded arrays, not zip timestamps.

For full regeneration use a fresh output root and the following Python. Run diagnostics and analysis in a throwaway checkout pointing results/OPEN-WORLD-001 to that output. Use separate processes for matching historical timing. External requires the mirror as argument.
    
    import sys
    from pathlib import Path
    from experiments.ear002.lh2 import run, a1, a2
    from experiments.ear002.lh_aux import b1,b2,recurrent,exact,b4,a3
    from experiments.ear002.lh_decision import secondary
    root=Path('fresh')
    for j in range(4):
        for f,b in [(a2,13100000),(a1,13000000)]:
            run(f,b+1200*j,12,root/f'A{j}')
    for f,b,n in [(exact,0,1),(b4,0,1),(b1,14000000,64),(b2,14100000,64),(recurrent,14100000,64)]:
        run(f,b,n,root/'B')
    def external(s):
        return a3(Path(sys.argv[1]))
    run(external,13200000,1,root/'external')
    run(secondary,0,1,root/'secondary')

Run modules experiments.ear002.lh_checks, experiments.ear002.lh_analyze then experiments.ear002.lh_verify as above. dev contains pilots only. In each shard local row i uses base+100i. Summary intervals are [mean, lower, upper, raw p, optional Holm p]. Operations list rematched H, rematched net, transported H. Score columns are Brier, NLL clipped at 1e−12, mean forecast minus outcome and cost at .2 decline. A1 estimator order is anchor, joint EM and product EM each with joint then product reading, logistic, half anchor product logit. A2 axes are REG, rematched then transported, historical METHODS excluding law-aware, OUTCOMES. Frontier second axis is calibration then evaluation. B2 test order is trained copy rate, independent, duplicate and long, first scarce then abundant. See lh_aux for B1 and B4 field order.

Use python -m pytest and ruff check src tests experiments. Spot replay is a deterministic computational check. Acquisition counts in the reports exclude simulated scoring outcomes from learner access. Resource ledger counts completed instrumented runs. Analysis, tooling, early failures and manuscript preparation are outside the meter.
