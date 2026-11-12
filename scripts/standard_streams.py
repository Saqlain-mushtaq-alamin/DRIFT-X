"""Standard concept drift benchmark streams using River generators.

Supported generators:
1. sea: River synth.SEA (variant in 0..3)
2. agrawal: River synth.Agrawal (classification_function in 0..9)
3. hyperplane: River synth.Hyperplane (rotating hyperplane, segment seed)
4. rbf: River synth.RandomRBF (random radial basis function, segment model seed)

Constructed by concatenating segments with change points at identical random CP windows
as the original study generator (rng.randint(2, 5) change points in range [4, n_windows - 2]).
"""
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
from river.datasets import synth

from driftx.data.windower import WindowSplitter


def generate_standard_stream(
    gen: str,
    seed: int,
    n_windows: int = 24,
    n: int = 1500,
) -> Tuple[pd.DataFrame, List[int], Dict[int, bool]]:
    """
    Generate a benchmark drift stream using standard River generators.

    Args:
        gen: One of {'sea', 'agrawal', 'hyperplane', 'rbf'}.
        seed: Random seed for stream and concept generation.
        n_windows: Number of temporal windows (default: 24).
        n: Number of samples per window (default: 1500).

    Returns:
        (df, cps, cp_info)
        where:
            df: DataFrame containing feature_*, TransactionDT, isFraud, true_cp.
            cps: List of change-point window indices.
            cp_info: Mapping cp -> False (no covariate shift at change points).
    """
    gen = gen.lower().strip()
    valid_gens = {"sea", "agrawal", "hyperplane", "rbf"}
    if gen not in valid_gens:
        raise ValueError(f"Unknown generator '{gen}'. Must be one of {valid_gens}")

    rng = np.random.RandomState(seed)

    # Change points at the same random CP windows as the original generator
    n_cp = rng.randint(2, 5)
    cps_all = sorted(rng.choice(range(4, n_windows - 2), n_cp, replace=False))
    cps = [int(c) for c in cps_all]
    cp_info = {cp: False for cp in cps}

    # Initialize concept generator for segment 0
    if gen == "sea":
        concept_id = int(rng.choice(4))
        stream_gen = synth.SEA(variant=concept_id, noise=0.0, seed=int(rng.randint(0, 1_000_000_000)))
    elif gen == "agrawal":
        concept_id = int(rng.choice(10))
        stream_gen = synth.Agrawal(
            classification_function=concept_id,
            seed=int(rng.randint(0, 1_000_000_000)),
            balance_classes=False,
            perturbation=0.0,
        )
    elif gen == "hyperplane":
        concept_id = int(rng.randint(0, 1_000_000_000))
        stream_gen = synth.Hyperplane(
            seed=concept_id,
            n_features=10,
            n_drift_features=2,
            mag_change=0.0,
            noise_percentage=0.05,
            sigma=0.1,
        )
    elif gen == "rbf":
        concept_id = int(rng.randint(0, 1_000_000_000))
        sample_seed = int(rng.randint(0, 1_000_000_000))
        stream_gen = synth.RandomRBF(
            seed_model=concept_id,
            seed_sample=sample_seed,
            n_classes=2,
            n_features=10,
            n_centroids=50,
        )

    rows = []
    for w in range(n_windows):
        # Change concept at change points
        if w in cps:
            if gen == "sea":
                concept_id = int(rng.choice([v for v in range(4) if v != concept_id]))
                stream_gen = synth.SEA(variant=concept_id, noise=0.0, seed=int(rng.randint(0, 1_000_000_000)))
            elif gen == "agrawal":
                concept_id = int(rng.choice([f for f in range(10) if f != concept_id]))
                stream_gen = synth.Agrawal(
                    classification_function=concept_id,
                    seed=int(rng.randint(0, 1_000_000_000)),
                    balance_classes=False,
                    perturbation=0.0,
                )
            elif gen == "hyperplane":
                concept_id = int(rng.randint(0, 1_000_000_000))
                stream_gen = synth.Hyperplane(
                    seed=concept_id,
                    n_features=10,
                    n_drift_features=2,
                    mag_change=0.0,
                    noise_percentage=0.05,
                    sigma=0.1,
                )
            elif gen == "rbf":
                concept_id = int(rng.randint(0, 1_000_000_000))
                sample_seed = int(rng.randint(0, 1_000_000_000))
                stream_gen = synth.RandomRBF(
                    seed_model=concept_id,
                    seed_sample=sample_seed,
                    n_classes=2,
                    n_features=10,
                    n_centroids=50,
                )

        # Generate window observations
        w_records = []
        for x, y in stream_gen.take(n):
            record = {f"feature_{k}": float(v) for k, v in enumerate(x.values())}
            record["isFraud"] = int(bool(y))
            record["true_cp"] = int(w in cps)
            w_records.append(record)

        # Window timestamps uniform in [w * 2.592e6, (w + 1) * 2.592e6 - 1]
        t = np.sort(rng.uniform(w * 2.592e6, (w + 1) * 2.592e6 - 1, n))
        for i in range(n):
            w_records[i]["TransactionDT"] = float(t[i])

        rows.extend(w_records)

    df = pd.DataFrame(rows)
    df.attrs["generator"] = gen
    df.attrs["seed"] = seed
    df.attrs["cps"] = cps

    # Assert exactly 24 windows after WindowSplitter and all sizes >= 1000
    splitter_cfg = {
        "timestamp_col": "TransactionDT",
        "target_col": "isFraud",
        "window_size": n_windows,
        "min_window_samples": 1000,
    }
    splitter = WindowSplitter(splitter_cfg)
    windows = splitter.split(df)
    assert len(windows) == n_windows, f"Expected {n_windows} windows, got {len(windows)}"
    assert all(w.n_samples >= 1000 for w in windows), "Found window with < 1000 samples"

    # Compute empirical covariate visibility for RBF change points (Amendment A1)
    if gen == "rbf":
        from scipy import stats
        features = [c for c in df.columns if c.startswith("feature_")]
        cp_info = {}
        for cp in cps:
            w_prev = windows[cp - 1].X
            w_curr = windows[cp].X
            ratios = []
            for f in features:
                stat, _ = stats.ks_2samp(w_prev[f], w_curr[f])
                n_p, n_c = len(w_prev[f]), len(w_curr[f])
                d_crit = 1.358 * np.sqrt((n_p + n_c) / (n_p * n_c))
                ratios.append(stat / (d_crit + 1e-10))
            mean_ratio = float(np.mean(ratios))
            cp_info[cp] = bool(mean_ratio >= 1.0)
    else:
        cp_info = {cp: False for cp in cps}

    return df, cps, cp_info


if __name__ == "__main__":
    for g in ["sea", "agrawal", "hyperplane", "rbf"]:
        df_demo, cps_demo, info_demo = generate_standard_stream(g, seed=1000)
        print(f"Generator {g}: {len(df_demo)} rows, {len(cps_demo)} CPs at {cps_demo}, features: {len([c for c in df_demo.columns if c.startswith('feature_')])}")

