# LH001 · Current Colab runtime

[Open in Colab](https://colab.research.google.com/github/KarimGhandour/epistemic-predictor/blob/e6ac646df3d68bd471c9d771f7a88938b6bfc29b/notebooks/EPISTEMIC2_LH001_Qwen_Current.ipynb) · [Download](https://raw.githubusercontent.com/KarimGhandour/epistemic-predictor/e6ac646df3d68bd471c9d771f7a88938b6bfc29b/notebooks/EPISTEMIC2_LH001_Qwen_Current.ipynb) · [Original operator protocol](../epistemic2_lh001/GPU_PROTOCOL.md)

Use the latest recommended runtime. Select CPU, run all eight cells with defaults and check for 45 passes. For PREP use a fresh STUDY, USE_DRIVE=True and ALLOW_DOWNLOAD=True, then run 1–4. Stay on the same Python minor for subsequent stages. Never reuse a grant across environments. After successful model validation and PI approval, choose one L4 or A100, BF16, stage A and INSTALL_CUDA=True. Preview through cell 5. Cell 6 requires explicit approval. Keep all original limits and gates.

[Google's published GPU image](https://github.com/googlecolab/backend-info/blob/9da3c37e6c181137923aeade1573b1d14e5abace/os-info-gpu.txt) lists Python 3.13.18 on Ubuntu 24.04.5. Its [package inventory](https://github.com/googlecolab/backend-info/blob/9da3c37e6c181137923aeade1573b1d14e5abace/pip-freeze.gpu.txt) lists torch 2.14.1+cu130. Actual assignments may vary. This notebook supports regular Linux x86-64 CPython 3.12 and 3.13. Drive runs in the host kernel and now has a five-minute mount timeout plus a MyDrive check. A timeout still stops execution. Check account authorization and reconnect before retrying.

The isolated worker retains PyTorch 2.15.0, Transformers 5.27.1 and the original requirements. CUDA uses the [official cu132 wheel](https://download.pytorch.org/whl/cu132/torch/) with a separate SHA-256 per ABI. A preinstalled CUDA 13.0 package does not certify the host driver for this build. Stop on driver errors or failed stage A. No live Colab, Drive, Qwen download or GPU execution has been verified here.

## Local qualification

- Clean Jupyter kernel on CPython 3.13.18, all eight default CPU cells executed through nbclient, pip check clean and 45 tests passed. Another isolated CPython 3.13.5 CPU environment passed 45 tests.
- Repository Python 3.12 suite passed 245 tests with optional calendar fixtures available. Ruff passed on compatibility scripts.
- The original 436 inventory entries verified. Only the introductory markdown and setup cells 2 and 3 changed. Repacking the pinned trainer reproduced the identical embedded SHA-256 6317b93c190c533ce70993504cfc0b5969f6c6aa9363aa74d07aa1fce7368188. All later cells remain unchanged.

From the release clone on this branch with nbformat installed, run the following to reproduce the notebook and check integrity.

```bash
python research/lh001_colab_compat/build.py
python research/lh001_colab_compat/verify.py
sha256sum --quiet -c research/epistemic2_lh001/SHA256SUMS
sha256sum --quiet -c research/lh001_colab_compat/SHA256SUMS
```

## CUDA package check

The SHA-pinned cp313 cu132 wheel installed with the release requirements in a separate 3.13.5 environment. Its installed footprint was 5.8 GiB before model downloads. Allow additional space for installation and cache. The notebook worker pin checks and pip check passed. The same site packages loaded Qwen2ForCausalLM on 3.13.18 with GPU access disabled. See cuda-observed.txt for the observed resolution, including transitive CUDA packages.

An additional cross-build diagnostic ran the CPU tests against that CUDA wheel under 3.13.18. 44 passed and test_launcher_receipts_restart_and_tampering failed at its deliberate ban on any CUDA availability query. Adam's internal graph capture check calls torch.cuda.is_available even on CPU tensors in that build. The supported CPU, PREP and D modes use the separate CPU wheel, where the test passes. Do not override them with CUDA PyTorch. No test was weakened. Hardware execution, mixed precision and persistence remain for live qualification.
