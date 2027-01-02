"""Standard concept drift benchmark streams using River generators (v2 - sequential iterator).

Fixes the segment window duplication bug in standard_streams.py:
creates ONE iterator per segment (`it = iter(stream_gen)` once) and pulls n samples
per window with itertools.islice(it, n) so generator state advances sequentially.
Creates a fresh generator (new seed) only at change points.
Computes covariate visibility cp_info from X only across all 4 generators.
"""
from collections import Counter
import itertools
from typing import Tuple, List, Dict, Any, Optional

import numpy as np
import pandas as pd
from river.datasets import synth
from scipy import stats

from driftx.data.windower import WindowSplitter


def assert_no_duplication(df: pd.DataFrame, n_windows: int = 24, max_overlap_fraction: float = 0.01) -> None:
    """
    Assert that no two temporal windows in df share more than max_overlap_fraction of exact (X, y) rows.

    Checks each window w against the immediately previous window (w-1) and all earlier windows (j < w).
    Raises ValueError if duplication threshold is violated.
    """
    splitter_cfg = {
        "timestamp_col": "TransactionDT",
        "target_col": "isFraud",
        "window_size": n_windows,
        "min_window_samples": 1000,
    }
    splitter = WindowSplitter(splitter_cfg)
    windows = splitter.split(df)
    features = [c for c in df.columns if c.startswith("feature_")]
    cols = features + ["isFraud"]

    window_counters: List[Counter] = []
    for w_idx, win in enumerate(windows):
        df_w = win.X.copy()
        df_w["isFraud"] = win.y.values
        rows_tuples = [tuple(r) for r in df_w[cols].values]
        n_w = len(rows_tuples)
        current_counter = Counter(rows_tuples)

        for prev_idx, prev_counter in enumerate(window_counters):
            overlap_count = sum((current_counter & prev_counter).values())
            overlap_frac = overlap_count / float(n_w)
            if overlap_frac > max_overlap_fraction:
                raise ValueError(
                    f"Data duplication detected! Window {w_idx} shares {overlap_count}/{n_w} "
                    f"({overlap_frac:.4%}) exact (X, y) rows with Window {prev_idx} "
                    f"(exceeds maximum permitted overlap of {max_overlap_fraction:.2%})."
                )
        window_counters.append(current_counter)


def _init_river_generator(gen: str, rng: np.random.RandomState) -> Tuple[Any, int]:
    """Instantiate a fresh River generator with random seed drawn from rng."""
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
    else:
        raise ValueError(f"Unknown generator: {gen}")
    return stream_gen, concept_id


def generate_standard_stream_v2(
    gen: str,
    seed: int,
    n_windows: int = 24,
    n: int = 1500,
) -> Tuple[pd.DataFrame, List[int], Dict[int, bool]]:
    """
    Generate a benchmark drift stream using River generators with continuous state advance.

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
            cp_info: Mapping cp -> bool (True if mean D/D_crit >= 1.0, False otherwise).
    """
    gen = gen.lower().strip()
    valid_gens = {"sea", "agrawal", "hyperplane", "rbf"}
    if gen not in valid_gens:
        raise ValueError(f"Unknown generator '{gen}'. Must be one of {valid_gens}")

    rng = np.random.RandomState(seed)

    # Change points at the same random CP windows as the original study generator
    n_cp = rng.randint(2, 5)
    cps_all = sorted(rng.choice(range(4, n_windows - 2), n_cp, replace=False))
    cps = [int(c) for c in cps_all]

    # Initialize concept generator and create ONE iterator for segment 0
    stream_gen, concept_id = _init_river_generator(gen, rng)
    stream_it = iter(stream_gen)

    rows = []
    for w in range(n_windows):
        # Change concept at change points: create new generator and fresh iterator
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
            stream_it = iter(stream_gen)

        # Pull n observations sequentially from the segment iterator
        w_records = []
        for x, y in itertools.islice(stream_it, n):
            record = {f"feature_{k}": float(v) for k, v in enumerate(x.values())}
            record["isFraud"] = int(bool(y))
            record["true_cp"] = int(w in cps)
            w_records.append(record)

        if len(w_records) < n:
            raise RuntimeError(f"Stream iterator exhausted early at window {w}: got {len(w_records)}/{n} records")

        # Window timestamps uniform in [w * 2.592e6, (w + 1) * 2.592e6 - 1]
        t = np.sort(rng.uniform(w * 2.592e6, (w + 1) * 2.592e6 - 1, n))
        for i in range(n):
            w_records[i]["TransactionDT"] = float(t[i])

        rows.extend(w_records)

    df = pd.DataFrame(rows)
    df.attrs["generator"] = gen
    df.attrs["seed"] = seed
    df.attrs["cps"] = cps

    # Split into temporal windows to assert window count and compute cp_info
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

    # Pre-specified Amendment A2 Rule: cp_info computed from X only across ALL generators
    # A change point is covariate-visible if mean D / D_crit >= 1.0; otherwise invisible.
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

    # Invariant: assert no data duplication across any pair of windows
    assert_no_duplication(df, n_windows=n_windows, max_overlap_fraction=0.01)

    return df, cps, cp_info


if __name__ == "__main__":
    for g in ["sea", "agrawal", "hyperplane", "rbf"]:
        df_demo, cps_demo, info_demo = generate_standard_stream_v2(g, seed=1000)
        print(f"Generator {g} v2: {len(df_demo)} rows, CPs={cps_demo}, cp_info={info_demo}")

