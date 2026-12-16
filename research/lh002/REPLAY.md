# Replay from the repository root

Use a fresh checkout to avoid overwriting original results. Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0 CPU and Matplotlib 3.11.2. First check the archive, then rerun in a disposable copy. Binary compression metadata and timing fields vary.

```bash
sha256sum -c research/lh002/SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=research/lh002
python -m pytest -q "$R"
python "$R/audit.py"
python "$R/report.py"
# Training requires the pinned upstream files
tmp=$(mktemp -d)
git fetch https://github.com/KarimGhandour/ai-safety-autoresearch.git fb6f8580bb91d95ebc67ca68dabf2d596648c5c6
git show fb6f8580bb91d95ebc67ca68dabf2d596648c5c6:experiments/radar011_noesis/latent_identifiability.py > "$tmp/neon.py"
dot=2053418bff69aa08ba995da99f3931bb502fc3ac
git fetch https://github.com/KarimGhandour/epistemic-predictor.git "$dot"
git archive "$dot" noesis-1 | tar -xC "$tmp"
(cd "$tmp/noesis-1" && sha256sum -c CHECKSUMS.sha256)
for s in optim paths scale; do PYTHONPATH="$tmp" python "$R/$s.py"; done
for s in measure sensitivity phase graphs plot; do python "$R/$s.py"; done
for s in candidate projection; do PYTHONPATH="$tmp/noesis-1" python "$R/$s.py"; done
python "$R/audit.py"
python "$R/report.py"
```

## Evidence map in results/lh002

- opt and trace use seed and high-signal flag. D and N identify DOT and NEON starts. S is NEON spectral. M denotes regularized EM. L/R are unpenalized/penalized L-BFGS, C is continuation at D90, NC from N winner and B is full BFGS. EM rows contain observed LL and nine raw probabilities. Optimizer evaluations include line-search trials with LL, penalized loss, maximum absolute logit gradient, then probabilities. metrics arrays store aligned maximum parameter error, marginal KL, four-state event KL and held LL at each recorded vector. paired compares D0 against native NEON before each step. Scale uses the same trainer from privileged starts. ID seeds and controlled shifts are encoded in optim.py. Historical reproduction uses shared code and data.
- m files identify sensor count, dependence and informative-mask flag. Seeds 981300–329 follow measure.py product order. Each gzip JSON contains 24 paired vectors, final gradients, objective trajectories and parameter arrays. First array holds emission logits, second prevalence logits, optional next parameters hold copy or mask logits, with noisy flip rate half a sigmoid. Raw excludes priors, ind applies one pseudocount per outcome, pooled ties emissions. Exact and fixed tie emissions across sensors. Star allows distinct base rates and one shared directional rate. Aware fits the full table and state-specific mask rates. Primary runs used Adam .09 for 100 steps. Capped fits are retained without assuming stationarity. Prior-prefixed files are exploratory rescalings. The prospective protocol fixed contrasts and budgets but implementation details such as learning rate were not independently preregistered.
- phase.csv.gz contains the grid, known template assumptions and every replicate score. diagnostic.json times only additional diagnostic work. graphs.json uses NOESIS-0. candidate.json holds fitted NOESIS-1 parameters and evaluation results. projection.json replays baseline arrays before applying maximum mutual information spanning trees separately by state. All synthetic panels regenerate deterministically from source seeds. The two prospective families use separate protocols, with no combined significance claim.
- Instrumented CPU seconds were 509.04 initial optimization including debugging, 97.58 stabilized optimizer reruns, 148.07 trajectory audit, 42.32 scale, 211.26 measurement, 10.83 sensitivity, 5.72 candidate training. Partial accounting excludes setup, most phase computation, graph evaluations and reporting. No GPU. An initial unconstrained line search reached floating-point endpoints. The final harness bounds logits smoothly at ±25 for all quasi-Newton methods. EM traces were reused unchanged. The initial star implementation failed broadcasting before any panel scores were saved or inspected. Fixed tensor dimensions before restarting the same design. Exploratory Fisher uses the derivative at the estimated transition probability, correcting an initial posterior-average substitution. No changes to primary comparisons.
