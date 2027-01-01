# Pre-Registered Hypothesis and Analysis Plan (v4)

**Registration Date**: November 12, 2026  
**Target Configuration**: `configs/frozen.yaml`  
**Configuration SHA-256 Hash**: `28d0339c240d`  
**Parent Commit**: `0ccac2ceefeebda6febda8a1e725decbb607a1b4`  
**Status**: FROZEN / PRE-SPECIFIED  

---

## 1. Provenance, Prior Looks, and Seed Protocol

To eliminate confirmation bias, data peeking, and selective reporting, evaluation streams in DRIFT-X are strictly partitioned into disjoint sets. Full historical look disclosure:
1. **Look 1 (Exploratory Prototype, Seeds 1000–1029)**: Early pipeline prototyping and bug detection (`_exploratory`).
2. **Look 2 (Confirmatory v2, Seeds 2000–2029)**: Evaluated under `HYPOTHESIS_v2.md`.
3. **Look 3 (Confirmatory v3 Look, Seeds 3000–3029)**: Evaluated under `HYPOTHESIS_v3.md`; identified the change-point covariate-bleed artifact in legacy `mixed` streams and motivated the design of the decoupled generator (`mixed_decoupled`).
4. **Look 4 (Decoupled Confirmatory Look, Seeds 4000–4029)**: Confirmatory evaluation on `mixed_decoupled`; revealed that when harmless covariate drift is isolated to non-concept features, pre-registered label-free advantage tests cannot achieve sufficient budget coverage, and exploratory relaxed tests show equivalence with baselines ($p_{\text{Holm}} \ge 0.673$).
5. **Spent Seed Policy (Rule R3)**: Seeds 1–10 (tuning/smoke only), 1000–1029, 2000–2029, 3000–3029, 4000–4029, and 5000–5029 (invalidated standard look; see Amendment A2) are permanently spent. No new confirmatory claims may be derived from them.
6. **Fresh v4 Evaluation Seeds**:
   - Standard synthetic generators: Seeds **7000–7029** ($N=30$ for each generator: `sea`, `agrawal`, `hyperplane`, `rbf`, registered under Amendment A2).
   - Dose-response streams: Seeds **6000–6019** ($N=20$, registered under Amendment A1).

---

## 2. Amendment A1 (Pre-Evaluation Formalization)

**Date**: November 12, 2026  
**Context**: Executed after Phase 3 smoke evaluations on tuning seeds 1–2, and strictly BEFORE observing any confirmatory v4-seed output (seeds 5000+ or 6000+).

### Findings from Smoke Execution:
On standard River concept drift benchmarks (`sea`, `agrawal`, `hyperplane`), the marginal feature distribution $P(X)$ is completely stationary across all windows. Label-free statistical detectors (KS test, SHAP magnitude, DIS-fused) observe only null sampling noise ($z_{\text{stat}} \approx 0.05 - 0.22$). Because $z_{\text{stat}} < 0.5$ (the lower bound of the frozen threshold grid) and soft gating suppresses DIS to 0.0 when fewer than 2 channels reach 2.0, label-free detectors trigger ~0 retrains across the parameter grid. This is a fundamental scientific finding regarding the domain of applicability of label-free drift detection, not a software bug.

### Pre-Specified Adjustments:
1. **Generator Reclassification**:
   - **Pure-Concept Drift Regime (`sea`, `agrawal`, `hyperplane`)**: Marginal distribution $P(X)$ is strictly stationary. Pre-specified expectation: label-free policies retrain ~0 times at all grid thresholds. Max retrains reached is recorded; matched-budget paired tests are omitted because budget coverage cannot be met. Supervised and schedule baselines (`p1_fixed`, `p8_random_budget`, `p13_page_hinkley`, `p14_oracle`) are reported descriptively. Sample size: $N = 10$ streams (seeds 5000–5009).
   - **Covariate-Coupled Drift Regime (`rbf`)**: Changing RBF centroid seeds alters cluster coordinates, creating genuine covariate shift ($P(X)$ drift) coupled to concept changes. Sample size: $N = 30$ streams (seeds 5000–5029). An empirical, objective test computed solely from $X$ defines covariate visibility: a change point is **covariate-visible** if the mean over features of $D/D_{\text{crit}}$ (two-sample KS between window $cp-1$ and window $cp$) is $\ge 1.0$; otherwise **invisible**. The full reduced policy grid and strict/relaxed paired tests are executed.
2. **Policy Grid Refinement**:
   - `p10_adwin`: Evaluated across tuning seeds 1–10 over $\delta \in [10^{-10}, 0.99]$. Because ADWIN monitors true classification error on ground-truth labels, it detects error jumps at change points identically across all thresholds, yielding flat retrains on stationary streams. Per protocol, `p10_adwin` is dropped from the standard generator sweep.
   - `p13_page_hinkley`: Verified to produce 5–6 distinct retrain counts across all generators; retained as the supervised baseline reference.
   - Resulting REDUCED grid consists of 9 policies (98 jobs/stream), with unique grid hash `V4_GRIDS_HASH: 475a5bd1d745`.
3. **Phase 6 Elevation**:
   - Phase 6 (dose-response sweep across coupling $c \in \{0.0, 0.25, 0.50, 1.0\}$) is designated as a **MUST-HAVE** core deliverable, providing primary mechanism evidence of the transition from decoupled to coupled drift.

---

## 3. Standard Generator Specifications

All streams comprise $n_{\text{windows}} = 24$ temporal windows with $n = 1500$ observations per window (36,000 rows), monthly timestamps $T \in [w \cdot 2.592 \times 10^6, (w+1) \cdot 2.592 \times 10^6 - 1]$, and $n_{\text{cp}} \in [2, 4]$ change points drawn uniformly at random in windows $[4, 21]$.

1. **SEA (`sea`)**: River `synth.SEA(variant, noise=0.0, seed)`. Variant in $\{0, 1, 2, 3\}$, transitioning to a different variant at each change point. 3 features.
2. **Agrawal (`agrawal`)**: River `synth.Agrawal(classification_function, seed, balance_classes=False, perturbation=0.0)`. Function in $\{0..9\}$, transitioning to a different function at each change point. 9 features.
3. **Hyperplane (`hyperplane`)**: River `synth.Hyperplane(seed, n_features=10, n_drift_features=2, mag_change=0.0, noise_percentage=0.05, sigma=0.1)`. New seed per segment. 10 features.
4. **Random RBF (`rbf`)**: River `synth.RandomRBF(seed_model, seed_sample, n_classes=2, n_features=10, n_centroids=50)`. New model seed per segment. 10 features. Covariate visibility computed objectively from $X$ via two-sample KS ratio threshold 1.0.

---

## 4. Reduced Policy Evaluation Set (9 Policies, 98 Jobs/Stream)

- `p0_never`: 1 job (retrains = 0 anchor)
- `p1_fixed`: 10 jobs (interval $\in [1, 2, 3, 4, 5, 6, 8, 10, 12, 23]$)
- `p2_drift_only`: 14 jobs ($Z_{\text{stat}} \in \text{geo}(0.5, 1000, 14)$)
- `p5_dis_fused`: 14 jobs ($\theta_{\text{dis}} \in [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 4.9, 5.0]$)
- `p7_weighted_ks`: 19 jobs (dense grid $[0.4, \dots, 25.0]$)
- `p5_wstat_only`: 20 jobs (dense grid $[0.5, \dots, 1000.0]$)
- `p8_random_budget`: 10 jobs ($p_{\text{retrain}} \in [0.02, \dots, 1.0]$)
- `p13_page_hinkley`: 9 jobs ($\lambda_{\text{ph}} \in [1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 100.0, 300.0]$)
- `p14_oracle`: 1 job (retrains exclusively at true change-point windows)

**Grid Hash**: `475a5bd1d745`

---

## 5. Statistical Hypotheses & Primary Family (RBF Generator)

For `rbf` ($N=30$), the primary testing family consists of 5 pre-declared pairwise comparisons:
1. `p7_weighted_ks` vs `p2_drift_only`
2. `p5_wstat_only` vs `p2_drift_only`
3. `p5_dis_fused` vs `p2_drift_only`
4. `p5_dis_fused` vs `p1_fixed`
5. `p7_weighted_ks` vs `p1_fixed`

Evaluated across two primary metrics:
- **AUC**: Area under the budget-accuracy curve for $B \in [1, 10]$
- **acc@4**: Interpolated accuracy at matched budget $B = 4$ retrains

### Testing Protocol:
- Two-sided Wilcoxon signed-rank test.
- Multiplicity correction: Holm-Bonferroni within generator across the 5 tests per metric.
- 95% bootstrap confidence interval (5000 resamples, `RandomState(42)`).
- **Strict Coverage Thresholds**: Minimum coverage $\ge 0.70$ for AUC, and near-budget coverage $\ge 0.80$ for acc@4. Any comparison failing coverage is recorded in `*_dropped_tests.csv`.
- **Relaxed Coverage (Exploratory)**: Coverage $\ge 0.50$ for AUC, $\ge 0.60$ for acc@4, strictly labeled EXPLORATORY.

---

## 6. Descriptive & Mechanism Evaluations

1. **Change-Point Recall vs Chance**: For all policies, report visible and invisible change-point recall at matched budget $B=4$ compared to simulated random chance level.
2. **Dose-Response Protocol (Phase 6, MUST-HAVE)**:
   - Evaluated on `scripts/random_streams_v2.py` with `drift_mode="mixed_decoupled"` and coupling $c \in \{0.0, 0.25, 0.50, 1.0\}$.
   - Seeds 6000–6019 ($N=20$, paired across $c$).
   - Policies: {P0, P1, P2, P5, P7, wstat, P14}.
   - Primary metric: Invisible-CP recall at matched budget $\approx 4$ as a function of $c$, and Spearman rank correlation between $c$ and invisible recall.

---

## 7. Equivalence Testing (TOST)

- Pre-specified equivalence margins: $\pm 0.01$ for AUC, $\pm 0.02$ for acc@4.
- Equivalence is supported iff the 90% bootstrap confidence interval (5000 resamples, `RandomState(42)`) lies entirely within the margin $(-\Delta, +\Delta)$.

---

## 8. Decision Rules (Section 5, Verbatim)

- **D1**: For each generator and metric: "label-free advantage detected" iff the Holm-adjusted $p < 0.05$ AND the bootstrap CI excludes 0 for (P7 vs P2), (wstat vs P2) or (P5 vs P2). Otherwise "no detectable advantage". If tests were dropped for coverage, say so next to the verdict.
- **D2**: "Equivalence supported" iff the 90% bootstrap CI lies inside the pre-specified margin; otherwise "not supported".
- **D3**: Confound scope: if in ANY standard generator the invisible-CP recall of P7 or wstat at matched budget exceeds chance by more than 0.15 (absolute), report "importance-weighted recall above chance in <gen>"; else "no above-chance recall in standard generators". Report the dose-response table without a verdict.
- **D4**: Do not write sentences about novelty, significance, or what the findings "mean".

---

## 9. Amendment Policy

Any future modifications must be appended as dated amendments before running the affected seed tier. Results produced prior to an amendment retain the labels and registration status under which they were executed.

---

## 10. Amendment A2 (Stream Generator Fix & Confirmatory Re-Registration)

**Date**: November 14, 2026  
**Context**: Executed after Diagnostic D2 revealed that `scripts/standard_streams.py` duplicated every window within concept segments due to River's iterator reset, and strictly BEFORE observing any result from seeds 7000+.

### Findings & Invalidation:
1. **Prior Smoke Invalidation**: The expectation in Amendment A1 that label-free policies retrain ~0 times on pure-concept generators (`sea`, `agrawal`, `hyperplane`) was formed from a buggy smoke run where River's generator reset per window, repeating the first 1,500 samples identically within each segment.
2. **Invalidation of 5000-series Seeds**: Confirmatory seeds 5000–5029 for standard generators run with `scripts/standard_streams.py` are invalidated and quarantined to `results/v4/INVALID_phase5_duplication/`. They are permanently spent.
3. **Replacement Confirmatory Seeds**: Fresh confirmatory seeds for standard generators (`sea`, `agrawal`, `hyperplane`, `rbf`) are **7000–7029** ($N = 30$ streams per generator, total 120 streams).

### Pre-Specified Protocol Adjustments:
1. **Generator Implementation**: All standard streams are generated using `scripts/standard_streams_v2.py`, which advances River stream iterators sequentially across windows (`it = iter(gen)` per segment, pulling $n$ samples via `itertools.islice(it, n)`), creating a new generator object with a fresh seed strictly at change points. `assert_no_duplication(df, n_windows)` is enforced inside the generator and prior to every run.
2. **Covariate Visibility Rule**: Across ALL four standard generators (`sea`, `agrawal`, `hyperplane`, `rbf`), `cp_info` is computed strictly from $X$ only: a change point is defined as **covariate-visible** if the mean over features of $D/D_{\text{crit}}$ (two-sample KS between window $cp-1$ and window $cp$) is $\ge 1.0$; otherwise **invisible**.
3. **Policy Evaluation & Testing**:
   - The same reduced policy set (9 policies, 98 jobs/stream, grid hash `475a5bd1d745`) is evaluated across all four generators.
   - Primary family strict and relaxed paired tests (the 5 pre-declared comparisons: P7 vs P2, wstat vs P2, P5 vs P2, P5 vs P1, P7 vs P1 for AUC and acc@4) are executed for ALL four generators (`sea`, `agrawal`, `hyperplane`, `rbf`).
   - No directional expectation is assumed for label-free policies beyond mechanical reporting of the pre-specified decision rules D1–D4.