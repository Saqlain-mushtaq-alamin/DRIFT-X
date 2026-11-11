"""Random multi-stream generator v2 with auditable metadata, Bayes ceiling, and coupling control.

Preserves exact bit-identity with scripts/random_streams.py when coupling=0.0.
Supports continuous coupling c in [0, 1] scaling harmless drift on non-informative
features of the harmful pool (features 0-5) using an independent secondary RNG.

Note: coupling=1.0 is NOT identical to the legacy 'mixed' mode:
- In legacy 'mixed', informative features are chosen from all p features {0..p-1},
  and harmless drift is applied to all non-informative features via the primary RNG.
- In 'mixed_decoupled' with coupling=c, informative features are strictly confined
  to pool_h {0..5}, and harmless drift on non-informative features in pool_h is drawn
  from a secondary RNG (seed + 10_000_000) scaled by c, keeping the primary stream paired.
"""
from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import pandas as pd


def generate_random_drift_stream_v2(
    seed: int,
    n_windows: int = 24,
    n: int = 1500,
    p: int = 15,
    drift_mode: str = "mixed_decoupled",
    coupling: float = 0.0,
    return_info: bool = False,
):
    """
    Generate a non-stationary stream with controlled harmful and harmless drift,
    recording auditable mean vectors, Bayes ceiling accuracy, and coupling control.

    Args:
        seed: Random seed for reproducibility.
        n_windows: Number of sequential temporal windows.
        n: Number of samples per window.
        p: Total number of features.
        drift_mode: Drift mode (default: 'mixed_decoupled').
        coupling: Coupling factor in [0, 1] scaling harmless drift on non-informative
            features in pool_h (0-5). c=0.0 exactly reproduces decoupled stream.
        return_info: If True, returns (df, cps, cp_info).

    Returns:
        (df, cps) or (df, cps, cp_info)
    """
    rng = np.random.RandomState(seed)
    rng_coupling = np.random.RandomState(seed + 10_000_000)

    # Random change points (not aligned with any fixed retraining schedule)
    n_cp = rng.randint(2, 5)
    cps_all = sorted(rng.choice(range(4, n_windows - 2), n_cp, replace=False))
    cps = [int(c) for c in cps_all] if drift_mode in ("mixed", "mixed_decoupled", "concept_only", "abrupt_only") else []
    cp_info = {}

    if drift_mode == "mixed_decoupled":
        pool_h, pool_d = np.arange(0, 6), np.arange(6, p)

    # Initial informative features and concept coefficients
    informative = rng.choice(pool_h if drift_mode == "mixed_decoupled" else p, 4, replace=False)
    coef = np.zeros(p)
    coef[informative] = rng.uniform(0.8, 2.0, 4) * rng.choice([-1, 1], 4)
    mean = np.zeros(p)

    inform_by_window = {}
    mean_by_window = []
    bayes_acc_by_window = []
    coef_by_window = {}
    rows = []

    for w in range(n_windows):
        # Harmful concept change at a change point: new coefficients
        if w in cps and drift_mode in ("mixed", "mixed_decoupled", "concept_only", "abrupt_only"):
            informative = rng.choice(pool_h if drift_mode == "mixed_decoupled" else p, 4, replace=False)
            coef = np.zeros(p)
            coef[informative] = rng.uniform(0.8, 2.0, 4) * rng.choice([-1, 1], 4)
            # Sometimes abrupt covariate shift on informative features (visible to KS/SHAP on X)
            cov_visible = False
            if drift_mode != "concept_only" and rng.rand() < 0.5:
                mean[informative] += rng.uniform(-1.5, 1.5, 4)
                cov_visible = True
            cp_info[w] = cov_visible

        inform_by_window[w] = list(informative)
        coef_by_window[w] = coef.copy()

        # Harmless drift: slow mean shift on non-informative features every window
        if drift_mode in ("mixed", "mixed_decoupled", "gradual_only", "harmless_only"):
            harmless = pool_d if drift_mode == "mixed_decoupled" else np.setdiff1d(np.arange(p), informative)
            mean[harmless] += rng.normal(0, 0.15, len(harmless))

            # Coupling: harmless drift on non-informative features in the harmful pool (0-5)
            if drift_mode == "mixed_decoupled":
                non_inf_h = np.setdiff1d(pool_h, informative)
                coupling_shift = rng_coupling.normal(0, 0.15, len(non_inf_h))
                if coupling > 0.0:
                    mean[non_inf_h] += coupling * coupling_shift

        if drift_mode == "gradual_only":
            coef += rng.normal(0, 0.05, p)

        mean_by_window.append(mean.copy())

        X = rng.normal(mean, 1.0, size=(n, p))
        # Centering by (X - mean) @ coef preserves balanced decision boundaries
        logits = (X - mean) @ coef
        probs = 1.0 / (1.0 + np.exp(-logits))
        bayes_acc = float(np.mean(np.maximum(probs, 1.0 - probs)))
        bayes_acc_by_window.append(bayes_acc)

        y = (rng.uniform(size=n) < probs).astype(int)

        # Monthly timestamp spacing (approx 30 days = 2.592e6 seconds)
        t = np.sort(rng.uniform(w * 2.592e6, (w + 1) * 2.592e6 - 1, n))

        d = pd.DataFrame(X, columns=[f"feature_{j}" for j in range(p)])
        d["TransactionDT"] = t
        d["isFraud"] = y
        d["true_cp"] = int(w in cps)
        rows.append(d)

    df = pd.concat(rows, ignore_index=True)
    df.attrs["informative"] = inform_by_window
    df.attrs["mean_by_window"] = mean_by_window
    df.attrs["bayes_acc_by_window"] = bayes_acc_by_window
    df.attrs["coef_by_window"] = coef_by_window
    df.attrs["coupling"] = coupling
    df.attrs["drift_mode"] = drift_mode

    if return_info:
        return df, cps, cp_info
    return df, cps


if __name__ == "__main__":
    df_test, cps_test = generate_random_drift_stream_v2(seed=1000)
    print(f"Generated v2 stream with {len(df_test)} rows across {df_test['true_cp'].sum()} change points at windows {cps_test}.")
    print(f"Fraud rate: {df_test['isFraud'].mean():.4f}")
    print(f"Bayes ceiling window 0: {df_test.attrs['bayes_acc_by_window'][0]:.4f}")

