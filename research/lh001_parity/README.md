# LH001 Qwen parity amendment

Use the [standalone notebook](../../notebooks/EPISTEMIC2_LH001_Qwen_Parity.ipynb) on current Colab. Python 3.13 or 3.12, torch 2.15.0, Transformers 5.27.1, CUDA build cu132. This engineering branch descends from 8da4aa4f. Trainer d93477686f6d116cb5505f95b47351bd070c14b1. The four archived scientific plans A, B, C and PLUS reproduce exactly except for code_sha256. Every approval is bound to the new code and study.

## New run

1. Preserve the interrupted folder, including both generations, active pointers, approvals, resource ledger and errors. For a partial export use the previous notebook's D with its original study. Record any outstanding failed attempt separately. The new notebook writes under MyDrive/EPISTEMIC2-LH001/prefix-v1/STUDY. Start with a fresh name and RESUME=False. The shared qwen-cache holds the original verified snapshot and PREP receipt. The launcher checks them again. Never import old optimizer states or approval files.
2. CPU defaults run the local tests. PREP on CPU, cells 1–4 with USE_DRIVE and ALLOW_DOWNLOAD, checks the snapshot if already present. Use the same study, Python minor and account throughout. Keep PYTHON_OVERRIDE empty.
3. On one BF16-capable GPU, set STAGE="P", PRECISION="bf16", USE_DRIVE=True, INSTALL_CUDA=True, LIMIT_SECONDS=0 and MEMORY_MIB=10000. Cells 1–5 preview. Only confirm the displayed P phrase in 6 after personal approval. P caps the guarded session at 180 seconds and has an empty training job list. Setup and Drive time can add overhead. Cell 7 prints the paths and both maxima. Cell 8 verifies the evidence ZIP. Return P/parity-*.json and the ZIP. In case of a stop preserve the printed error and any partial JSON. Use D on CPU to package a partial directory.
4. Require passed=true. Legacy discrepancies are diagnostic. An error in the new path stops execution. Review the per-slot and reference comparisons. With a separate A approval, change STAGE to A, leave RESUME=False and repeat cells 1–8. A repeats the check before controls or any optimizer update within its 600-second budget. Memory accounting includes the FP32 diagnostic copy. A must finish frozen, four exact and four Hellinger updates with successful checks before B. C additionally requires B's evidence gate. P cannot satisfy the A receipt check.
5. Use RESUME=True only for an interrupted run of the same patched stage with matching files, grant, device and remaining budget. A reruns parity on resume. Changing precision or code requires a new study. Do not modify any grant.

## Diagnosis and test design

PI-reported BF16 incident under 8ad544cf, Python 3.13.18. Frozen TV .6429700017012888, KL 1.5637548423384997. Exact distillation completed four updates reaching .6000419946601584 and 1.2609904360554904 with finite nonzero gradients and reported peak 1546 MiB. First Hellinger group stopped before any optimizer step at .12084150314331055 versus .06. These are reported values. The prior notebook and the PI's Drive hold the original evidence.

Decoder.sample previously called the transformer with B rows and no suffix, then B×G rows with one and two suffix tokens. Decoder.score read all decision positions from B×G rows with two suffix tokens. For B=2 and G=8 these are 2, 16 and 16 versus 16. Neither uses KV caching. Both use right padding, attention masks through the last real input, and offsets length−1 through length+1. Qwen2's default positions are zero-based sequential indices for uncached inputs. Dropout is disabled. LoRA computes its update in FP32 and casts the residual back to the base dtype. Allowed output projections and grammar log-softmax already used FP32. Forced EOS adds zero. Stage A temperature 1 and epsilon 0 return the very same log probabilities for the sampling and untempered policies. Both therefore incur the same gap. The scientific simulator log joint is separate from this comparison.

The original code relied on causal equivalence across tensor shapes, attention dispatch and gradient modes. BF16 hidden states can round differently before projection. The incident scalar cannot identify a particular token or kernel. To isolate execution differences P uses the checked Qwen/Qwen2.5-0.5B snapshot 060db6499f32faf8b98477b0a26969ef7d8b9987, the same data preparation, fresh LoRA initialization, seed 715101, NumPy context seed 715131 (indices 1 and 13), and device sampling seed 715133. The five probes each draw 16 paths, without simulator rewards. Each restarts its stream. Read dense_contrasts for comparisons aligned on all 16 terminals even if sampled paths diverge.

* legacy versus legacy_math tests default dispatch versus math SDPA under the original tensor shapes.
* legacy_math versus prefix isolates the change to canonical prefixes with the math backend.
* legacy_fp32_math and prefix_fp32_math upcast the same loaded weights. This measures execution precision conditional on the initial quantization.
* Each result stores token and summed log probabilities, signed trajectory differences, maximum errors across all choices at visited prefixes, normalization, and dense scores. The probe records attention configuration. Actual default kernel dispatch needs GPU profiling for definitive attribution.

PrefixDecoder evaluates each distinct prefix once per context at each depth in fixed radix order (1, 4, 8). Both passes independently compute the same tables. The sampler draws from the behavior conditional. The separate differentiable pass gathers each selected conditional, including repeated draws with full multiplicity. The group loss, terminal score requests and gradient estimator are preserved. Prefix enumeration is specific to this small grammar and incurs extra forward calls. Stage A timings should be remeasured.

The original .06 BF16, .01 FP16 and 5e-5 FP32 trajectory guards still apply. The same tolerances now cover individual conditional entries. P and A additionally require prefix parity within 5e-5, normalization within 2e-5, finite positive gradient norms, unchanged weights, and agreement of the two FP32 dense paths within 5e-5. Training saves the first sampled batch and mismatch diagnostics alongside checkpoints. The FP32 comparisons are stricter engineering checks and can stop on hardware-specific numerical differences.

## Reproduction

From the clone root with the pinned CPU environment and PYTHONPATH=. use these commands in a scratch copy.

```bash
python research/lh001_parity/build.py
python research/lh001_parity/cpu.py
python -m pytest -q -o addopts='' tests/epistemic2
```

The random 24-layer 128-wide CPU Qwen2 stress fixture used BF16, prompts of 65 and 77 tokens and the profile stream. Its original maximum was 2.38e-7, patched maximum zero for both policies and FP32 dense path difference 4.77e-7. The local fixture did not reproduce the live failure. Unit tests also check unequal lengths, grammar normalization, behavior mixtures, independent gradient agreement, repeated terminals, cancellation of opposing token errors, finite updates, frozen weights and approval separation. The full repository suite passed 251 tests with the historical optional calendar dependencies. The public Hub returned HTTP 403 from this workspace and CUDA was unavailable. Live qualification remains pending.

All eight default notebook code cells ran in a fresh CPython 3.13.18 CPU worker, with 51 tests passing in 15.67 seconds and dependency checks clean. P requires the PI's separate GPU approval. Embedded SHA-256 ab954b68ef732cbe341c0e15fb41286dfe303063ace6bf61b2e79a4479746b21.
