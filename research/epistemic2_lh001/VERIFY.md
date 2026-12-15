# Verify the release offline

Use the research branch or the extracted release root. The SHA-256 inventory covers the listed source, tests, notebooks, numerical evidence, selected immutable messages and reports. It excludes itself. Compare its digest against the pinned Git revision before trusting a copy. No pretrained weights, Drive contents, Hub cache, tokens or executable pickle checkpoints are required for these checks.

```bash
L=research/epistemic2_lh001
R=results/EPISTEMIC2-LH001
sha256sum --quiet -c "$L/SHA256SUMS"
```

For a new environment the following package installation requires internet access. Alternatively reuse the qualified CPU interpreter from the notebook. Run these commands from the same root under Linux x86-64.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip install -r experiments/epistemic2/requirements.txt
python -m pip check
```

Run with assertions enabled. No training campaigns or external downloads are needed in this block. Unit tests use tiny local models.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -o addopts='' tests/epistemic2
python "$L/tools/qualify_notebook.py" "$R/integration/cpu-v1"
OUT=$(mktemp -d)
python "$L/tools/consolidate.py" "$R" "$OUT/check"
diff -qr "$R/consolidated" "$OUT/check"
```

The clean reconstruction reproduced four consolidated files. It checked 63,474 scalar summaries in the 938-entry matrix and predictions from 168 attention fits, with maximum absolute error 1.82×10⁻¹². Separately reconstructed 3,072 scale scores from 240 arrays agreed within 5.33×10⁻¹⁵. The routine also checks 10,464 rare-event summaries and 864 prior-adjustment rows. Timings describe the original work. Agreement of archived arrays is computational reconstruction.

The PDF is generated with `python research/epistemic2_lh001/tools/report.py` in a working copy. Matplotlib may change PDF metadata. Keep the archived PDF for digest verification. The Qwen notebook embeds the trainer and includes a digest check. The executed copies preserve outputs with local paths sanitized. The real GPT-1 smoke used pin `a69b5c43b0452462890bca8ff92fb75dee9290cf`. Its second pass resumed completed jobs. The interrupted-versus-continuous check uses small CPU fixtures for trainable arms, including optimizer state and random streams. See [the archived receipt](../../results/EPISTEMIC2-LH001/integration/qwen/verification.json).

To inspect partner calculations, follow [the separate audit](RECONCILIATION.md). The full repository suite additionally needs historical dependencies and optional calendar fixtures. The recorded run used `python -m pytest -q -o addopts=''` with those fixtures on PYTHONPATH. The portable package has only LH001 tests. Do not fetch model weights to reconstruct the CPU scores. For fresh model qualification use [GPU_PROTOCOL.md](GPU_PROTOCOL.md).
