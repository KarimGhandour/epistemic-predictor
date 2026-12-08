# Mathematical Specification — EPISTEMIC

This specification defines the synthetic epistemic-world generative models, exact Bayesian inference equations, identifiability conditions, and information-access regimes implemented in `src/epistemic/`.

---

## 1. Latent World and Independent Reporting Model

### 1.1 Latent Binary Proposition
Each independent world instance $w$ contains a latent binary factual state:

$$
Y \sim \mathrm{Bernoulli}(\pi), \qquad \pi \in (0, 1).
$$

### 1.2 Independent Symmetric Reporting Sources
Given $Y$, each source $i \in \{1, \dots, n\}$ produces a binary claim $S_i \in \{0, 1\}$ with source reliability $r_i \in [0, 1]$:

$$
P(S_i = Y \mid Y, r_i) = r_i, \qquad P(S_i \neq Y \mid Y, r_i) = 1 - r_i.
$$

Notice the regimes of $r_i$:
- $r_i = 1$: perfectly reliable truth-teller;
- $r_i \in (0.5, 1)$: noisy informative source;
- $r_i = 0.5$: uninformative/neutral coin-flip source (zero log-likelihood ratio);
- $r_i \in [0, 0.5)$: systematically inverted / adversarial source (still carries exact *inverse* Bayesian evidence when $r_i$ is known or identifiable).

### 1.3 Numerically Stable Log-Space Exact Posterior (Known $r_{1:n}$)
Under conditional independence $S_i \perp S_j \mid (Y, r_{1:n})$ for $i \neq j$, the log joint likelihoods for $y \in \{0, 1\}$ are:

$$
\ell(y) = \log P(Y = y) + \sum_{i=1}^{n} \log P(S_i \mid Y = y, r_i),
$$

where $\log P(S_i = y \mid Y = y, r_i) = \log r_i$ and $\log P(S_i \neq y \mid Y = y, r_i) = \log(1 - r_i)$.

To handle deterministic boundary cases ($r_i \in \{0, 1\}$) without `NaN` from $0 \cdot (-\infty)$:
- If $r_i = 1$ and $S_i \neq y$ (or $r_i = 0$ and $S_i = y$), the term contributes $-\infty$ to $\ell(y)$.
- If $\ell(1) = -\infty$ and $\ell(0) > -\infty$, $P(Y=1 \mid S_{1:n}, r_{1:n}) = 0$; symmetrically $1$ if $\ell(0) = -\infty$ and $\ell(1) > -\infty$.
- If both $\ell(0) = \ell(1) = -\infty$ (zero-probability contradiction between deterministic sources), the exact oracle explicitly raises a `ValueError` rather than returning silent `NaN`.
- Otherwise, normalized posterior probabilities are computed in log space via the log-sum-exp identity:

$$
\log P(Y = 1 \mid S_{1:n}, r_{1:n}) = \ell(1) - \log\big(\exp(\ell(0)) + \exp(\ell(1))\big), \qquad P(Y = 1 \mid S_{1:n}, r_{1:n}) = \sigma\big(\ell(1) - \ell(0)\big).
$$

---

## 2. Unknown Source Reliability and Exact Beta Marginalization

### 2.1 Beta Prior and Historical Track Record
Each source $i$ draws its latent reliability from a population prior:

$$
r_i \sim \mathrm{Beta}(\alpha_0, \beta_0), \qquad \alpha_0, \beta_0 > 0.
$$

Suppose before the current world $w$, we observe an independent historical labeled track record $h_i = (k_i, m_i)$ consisting of $k_i$ accurate statements out of $m_i$ verified past statements (generated from *disjoint* past worlds independent of $Y$). By Beta–Binomial conjugacy, the exact posterior over $r_i$ given $h_i$ is:

$$
r_i \mid h_i \sim \mathrm{Beta}(\alpha_i', \beta_i'), \qquad \alpha_i' = \alpha_0 + k_i, \quad \beta_i' = \beta_0 + (m_i - k_i).
$$

### 2.2 Exact Marginalization Over Unknown $r_i$
Suppose within the current world $w$, distinct source $s \in \mathcal{U}$ emits $n_s \ge 1$ conditionally independent claims $\{S_i : u_i = s\}$. For candidate truth value $y \in \{0, 1\}$, let $a_s(y) = \sum_{i : u_i = s} \mathbf{1}[S_i = y]$ be the number of claims matching $y$, and $b_s(y) = n_s - a_s(y)$ be the number contradicting $y$. Integrating $r_s \sim \mathrm{Beta}(\alpha_s', \beta_s')$ out analytically yields the exact Beta–Binomial marginal likelihood:

$$
P(\{S_i : u_i = s\} \mid Y = y, h_s) = \int_0^1 r_s^{a_s(y)} (1 - r_s)^{b_s(y)} \frac{r_s^{\alpha_s' - 1}(1-r_s)^{\beta_s' - 1}}{B(\alpha_s', \beta_s')}\, dr_s = \frac{B\big(\alpha_s' + a_s(y),\, \beta_s' + b_s(y)\big)}{B(\alpha_s', \beta_s')},
$$

computed in log space using $\log B(u, v) = \ln\Gamma(u) + \ln\Gamma(v) - \ln\Gamma(u + v)$ (`scipy.special.betaln`).

**Special Case ($n_s = 1$, each source reports once per world):**
When $a_s(y) + b_s(y) = 1$, the Beta ratio simplifies **identically** to the posterior predictive mean reliability:

$$
P(S_i = y \mid Y = y, h_i) = \bar{r}_i = \frac{\alpha_i'}{\alpha_i' + \beta_i'}, \qquad P(S_i \neq y \mid Y = y, h_i) = 1 - \bar{r}_i.
$$

When $n_s > 1$ (same source issues multiple independent claims in one world), full Beta–Binomial marginalization strictly differs from plugging in $\bar{r}_i^{a_s}(1-\bar{r}_i)^{b_s}$ because it accounts for correlation induced by shared uncertainty in $r_s$. Both cases are handled exactly by our `betaln` implementation.

### 2.3 Five Epistemic Reliability Regimes
1. **Known reliability (`O1` Privileged Oracle):** Exact $r_i$ known.
2. **Historical labeled track record ($m_i > 0$):** Observable $(k_i, m_i)$ from disjoint prior worlds; exact Beta-marginalized posterior defines the single-world observable reference (`O2_single_world`, historically aliased `O1_info_matched`).
3. **Repeated unlabeled interactions (Dawid–Skene regime) and cross-world pooling (`O3`):** Multiple worlds observed from a shared persistent source pool; reliability estimated jointly with latent truths via EM (`B3_DS`) or conditioned on labeled training worlds (`O3_cross_world`).
4. **Unseen sources ($m_i = 0$):** New source IDs at test time; exact Beta prior predicts $`\bar{r}_{\mathrm{new}} = \alpha_0 / (\alpha_0 + \beta_0)`$ (for symmetric $\alpha_0 = \beta_0$, $`\bar{r}_{\mathrm{new}} = 0.5`$, yielding neutral evidence).
5. **Reliability shift:** Deployment reliability $`r_i^{\mathrm{deploy}} \neq r_i^{\mathrm{train}}`$ (e.g., compromised/degraded previously reliable sources); causes severe misspecification in both `B2` (ID-memorizing) and `B3_EB` unless shift is observable via recent outcomes or modeled with a shift-robust mixture (`B6`).

### 2.4 Identifiability Analysis
In the **unsupervised** repeated-interaction setting (no gold labels, symmetric prior $\pi = 0.5$, symmetric reliability priors $\alpha_0 = \beta_0$), the likelihood is invariant under global label inversion:

$$
(Y^{(1:W)},\, r_{1:M}) \longmapsto (1 - Y^{(1:W)},\, 1 - r_{1:M}).
$$

Without at least one symmetry-breaking anchor—such as (a) an asymmetric prior $\mathbb{E}[r_i] > 0.5$ (majority of sources better than chance), (b) verified anchor observations $h_i = (k_i, m_i)$ with $m_i > 0$, or (c) labeled training worlds—simultaneous unsupervised inference of $(Y, r)$ is **strictly non-identifiable** up to sign flip. Our test suite and E1/E2 design explicitly separate identifiable settings (with labeled training worlds or verified track records $h_i$) from deliberately ambiguous unsupervised/unseen settings, and our Dawid–Skene baseline (`B3_DS`) documents its exact majority-vote initialization anchor.

---

## 3. Epistemic Contextualization Representation

Each report $i$ is represented as a structured communication event:

$$
e_i = (s_i,\, u_i,\, h_i,\, g_i,\, c_i),
$$

where:
- $s_i \in \{0, 1\}$ is the binary claim communicated by report $i$;
- $u_i$ is the observable source identifier (`source_id`, masked when provenance is hidden under strict anti-leakage mode);
- $h_i = (k_i, m_i)$ is the observable historical track record ($k_i$ verified accurate claims out of $m_i$ disjoint past worlds);
- $g_i = (\kappa_i, v_i)$ is the observable provenance metadata, comprising the reported cluster identifier $\kappa_i$ (`cluster_id`) and visibility flag $v_i \in \{0, 1\}$ (`provenance_known`);
- $c_i \in [0.5, 1]$ is the observable copying/transmission fidelity estimate (`copy_prob_est`, masked when $v_i = 0$).

This representation preserves the four-way epistemic distinction:
1. $Y = 1$: the latent proposition is true.
2. $s_i = 1$: source $i$ communicated that the proposition is true.
3. $h_i = (k_i, m_i)$: observable historical evidence regarding source $i$'s reliability.
4. $(g_i, c_i)$: observable evidence regarding whether report $i$ is an independent observation or derived from a shared latent cluster.

---

## 4. Dependent-Source Generative Model (Shared Latent Observations & Copying)

### 4.1 Hierarchical Cluster Model
Partition the $n$ reports in a world into $C$ conditionally independent evidence clusters $j \in \{1, \dots, C\}$ of sizes $k_1, \dots, k_C$ ($\sum_{j=1}^C k_j = n$). Each cluster $j$ has a single underlying latent observation $Z_j \in \{0, 1\}$ generated from the latent world $Y$:

$$
Y \longrightarrow Z_j \longrightarrow (S_{j,1}, \dots, S_{j,k_j}),
$$

with:
- **Cluster observation accuracy:** $P(Z_j = Y \mid Y, q_j) = q_j \in [0, 1]$ (where $q_j$ is either known or drawn $`q_j \sim \mathrm{Beta}(\alpha_0, \beta_0)`$ with observable cluster/origin track record $`h_j = (k_j^{\mathrm{hist}}, m_j^{\mathrm{hist}})`$).
- **Report transmission / copying fidelity:** Given $Z_j$, each report $\ell \in \{1, \dots, k_j\}$ in cluster $j$ is conditionally independent of $Y$ and of other reports in the cluster:

$$
P(S_{j,\ell} = Z_j \mid Z_j, c_{j,\ell}) = c_{j,\ell} \in [0.5, 1].
$$

This unified model captures the target dependence regimes:
- **Independent observation:** $k_j = 1$, $c_{j,1} = 1$, $q_j = r_i$.
- **Exact copies:** $k_j > 1$, $c_{j,\ell} = 1$ for all $\ell \in \{1, \dots, k_j\}$.
- **Noisy copies / shared common cause:** $k_j > 1$, $c_{j,\ell} \in (0.5, 1)$ (weak dependence as $c \to 0.5^+$, strong dependence as $c \to 1^-$).
- **Variable cluster sizes:** Heterogeneous $k_j \ge 1$ within the same world.
- **Provenance visibility:** `observed` (100% true `cluster_id` provided), `partial` (MCAR or MNAR masking of cluster links), `hidden` (0% provenance exposed, with strict source-ID masking), and `misattributed` (corrupted cluster links).

### 4.2 Exact Cluster-Factorized Log-Space Posterior
Because clusters are conditionally independent given $Y$, the exact log-likelihood decomposes additively over clusters $j = 1, \dots, C$:

$$
\log P(S \mid Y = y) = \sum_{j=1}^{C} \log P(S_{j,1:k_j} \mid Y = y),
$$

where for each cluster $j$, marginalizing over the binary latent observation $Z_j \in \{0, 1\}$ gives:

$$
P(S_{j,1:k_j} \mid Y = y) = \sum_{z \in \{0,1\}} P(Z_j = z \mid Y = y) \prod_{\ell=1}^{k_j} P(S_{j,\ell} \mid Z_j = z, c_{j,\ell}),
$$

evaluated stably in log space as:

$$
\log P(S_{j,1:k_j} \mid Y = y) = \log \sum_{z \in \{0,1\}} \exp\left( \log P(Z_j = z \mid Y = y) + \sum_{\ell=1}^{k_j} \log P(S_{j,\ell} \mid Z_j = z, c_{j,\ell}) \right).
$$

**Exact Marginalization Over Unknown Cluster Reliability $q_j \sim \mathrm{Beta}(\alpha_j', \beta_j')$:**
Because each cluster $j$ has a **single** latent draw $Z_j \in \{0, 1\}$ in world $w$, linearity of expectation yields the exact marginalized cluster likelihood:

$$
\int_0^1 P(S_{j,1:k_j} \mid Y = y, q_j)\, p(q_j \mid h_j)\, dq_j = \sum_{z \in \{0,1\}} \underbrace{\left(\int_0^1 P(Z_j = z \mid Y = y, q_j)\, p(q_j \mid h_j)\, dq_j\right)}_{\bar{q}_j \text{ if } z=y,\; 1-\bar{q}_j \text{ if } z \neq y} \prod_{\ell=1}^{k_j} P(S_{j,\ell} \mid Z_j = z, c_{j,\ell}),
$$

where $\bar{q}_j = (\alpha_0 + k_j^{\mathrm{hist}}) / (\alpha_0 + \beta_0 + m_j^{\mathrm{hist}})$.

**Key Mathematical Properties (Verified in E0):**
1. **Exact Duplication Invariance:** When $c_{j,\ell} = 1$ (exact copies) and $S_{j,1} = \dots = S_{j,k_j} = s$, the $z \neq s$ term has likelihood $0$ ($-\infty$ in log space) and the $z = s$ term has copy likelihood $1$ ($0$ in log space), so $\log P(S_{j,1:k_j} \mid Y = y) = \log P(Z_j = s \mid Y = y)$ **independently of $k_j$**. Thus the exact oracle has $D_k = 0$ identically.
2. **Bounded Evidence Under Noisy Copies:** Even as $k_j \to \infty$ for $c_{j,\ell} \in (0.5, 1)$, the cluster log-odds contribution is strictly bounded by $|\log(q_j / (1-q_j))|$, whereas a naive independent Bayesian model (`B4`) multiplies the log-odds linearly by $k_j$, driving $p_{\mathrm{B4}} \to \{0, 1\}$ and causing severe false-consensus overconfidence.

---

## 5. Information-Access Regimes & Repaired `O1`–`O4` Reference Hierarchy

Every model in `epistemic-predictor` receives **only** the fields permitted by its declared regime (enforced structurally by separating `ObservableBatch` from `PrivilegedBatch` and verified by automated firewall tests in `tests/test_epistemic.py` and `tests/test_audit_002.py`).

Following `EPISTEMIC-AUDIT-002`, the legacy two-tier oracle (`O1_privileged`, `O1_info_matched`) was refined into a four-tier Bayesian reference hierarchy (`O1`–`O4`) to eliminate cross-world information confounders when comparing persistent-ID models. See [`research/audits/AUDIT-002-information-matching.md`](audits/AUDIT-002-information-matching.md) for the complete per-model matrix, double-counting audit, and excess Brier decomposition.

| Reference / Model Family | Observable Inputs | Train Labels $Y$ | Latent $(r, q, Z)$ | Role |
| :--- | :--- | :---: | :---: | :--- |
| `O1_privileged` | Claims, true clusters & $c$ | N/A | **Yes** | Diagnostic Bayes lower bound |
| `O2_single_world` | Claims, $(k_i, m_i)$, observed prov. | No | No | Single-world exact Bayes (unseen / no-ID) |
| `O3_cross_world` | Claims, source ID, $(k_i, m_i)$, prov. | **Yes** | No | Cross-world exact Bayes (seen persistent IDs) |
| `O4_latent_partition_exact` | Claims, $(k_i, m_i)$, partial constraints | No | No | Exact small-world ($n \le 7$) partition Bayes |
| `B0a`, `B0b`, `B1` | Claims only | `B1` only | No | Uncontextualized baselines |
| `B2`, `B3_DS` | Claims + source ID | `B2` only | No | Attribution-only baselines |
| `B3_EB` / `B4`, `B5`, `B6` | Claims + $(k_i, m_i)$ (+ prov. for `B5`/`B6`) | Priors ($\hat{\pi}$) | No | Strong 3–4 param classical Bayesian baselines |
| `M1_*` (`deepsets`, `dropout`, `gated`, `hist_only`) | Claims + $(k_i, m_i)$ (+ optional ID) | **Yes** | No | Permutation-invariant neural predictors |
| `M2_*`, `M3_set_attention`, `B5_fallback_hybrid` | Claims + $(k_i, m_i)$ + masked prov. | **Yes** | No | Provenance-aware / uncertainty-aware models |
