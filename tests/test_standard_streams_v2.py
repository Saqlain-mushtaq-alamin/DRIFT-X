"""Tests for standard_streams_v2: verification of sequential iterator and no duplication."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scripts.standard_streams_v2 import generate_standard_stream_v2, assert_no_duplication
from scripts.random_streams_v2 import generate_random_drift_stream_v2
from driftx.data.windower import WindowSplitter


@pytest.fixture
def splitter():
    splitter_cfg = {
        "timestamp_col": "TransactionDT",
        "target_col": "isFraud",
        "window_size": 24,
        "min_window_samples": 1000,
    }
    return WindowSplitter(splitter_cfg)


def compute_window_ks_ratios(windows, cps, features):
    """Compute mean KS D/D_crit for CP and non-CP window transitions."""
    cp_ratios = []
    non_cp_ratios = []
    for w in range(1, len(windows)):
        n_prev, n_curr = len(windows[w - 1].X), len(windows[w].X)
        d_crit = 1.358 * np.sqrt((n_prev + n_curr) / (n_prev * n_curr))
        ratios = []
        for f in features:
            stat, _ = stats.ks_2samp(windows[w - 1].X[f], windows[w].X[f])
            ratios.append(stat / d_crit)
        mean_ratio = float(np.mean(ratios))
        if w in cps:
            cp_ratios.append(mean_ratio)
        else:
            non_cp_ratios.append(mean_ratio)
    return cp_ratios, non_cp_ratios


def test_no_duplicated_rows_across_any_window_pair():
    """(a) No duplicated rows across any window pair for all standard generators."""
    for gen in ["sea", "agrawal", "hyperplane", "rbf"]:
        for seed in [1, 2]:
            df, cps, cp_info = generate_standard_stream_v2(gen, seed=seed)
            # assert_no_duplication raises ValueError if any window shares >1% exact (X, y) rows
            assert_no_duplication(df, n_windows=24, max_overlap_fraction=0.01)


def test_ks_consecutive_windows_pure_concept(splitter):
    """(b) For sea, agrawal, hyperplane, mean KS D/D_crit between consecutive windows is in [0.55, 0.75]."""
    test_cases = [
        ("sea", 1),
        ("hyperplane", 1),
        ("agrawal", 6),
    ]
    for gen, seed in test_cases:
        df, cps, _ = generate_standard_stream_v2(gen, seed=seed)
        windows = splitter.split(df)
        features = [c for c in df.columns if c.startswith("feature_")]
        cp_ratios, non_cp_ratios = compute_window_ks_ratios(windows, cps, features)

        mean_non_cp = np.mean(non_cp_ratios)
        mean_cp = np.mean(cp_ratios)

        assert 0.55 <= mean_non_cp <= 0.75, (
            f"{gen} (seed {seed}) non-CP mean KS ratio {mean_non_cp:.4f} not in [0.55, 0.75]"
        )
        assert 0.55 <= mean_cp <= 0.75, (
            f"{gen} (seed {seed}) CP mean KS ratio {mean_cp:.4f} not in [0.55, 0.75]"
        )


def test_ks_consecutive_windows_rbf_non_cp(splitter):
    """(c) For rbf non-CP pairs mean KS D/D_crit is in [0.55, 0.75]."""
    for seed in [1, 2]:
        df, cps, _ = generate_standard_stream_v2("rbf", seed=seed)
        windows = splitter.split(df)
        features = [c for c in df.columns if c.startswith("feature_")]
        _, non_cp_ratios = compute_window_ks_ratios(windows, cps, features)

        mean_non_cp = np.mean(non_cp_ratios)
        assert 0.55 <= mean_non_cp <= 0.75, (
            f"rbf (seed {seed}) non-CP mean KS ratio {mean_non_cp:.4f} not in [0.55, 0.75]"
        )


def test_window_sizes(splitter):
    """(d) Window sizes within 1500 +- 5."""
    for gen in ["sea", "agrawal", "hyperplane", "rbf"]:
        for seed in [1, 2]:
            df, _, _ = generate_standard_stream_v2(gen, seed=seed)
            windows = splitter.split(df)
            for w in windows:
                assert abs(w.n_samples - 1500) <= 5, (
                    f"{gen} (seed {seed}) window {w.window_id} size {w.n_samples} not in [1495, 1505]"
                )


def test_y_not_identical_across_windows(splitter):
    """(e) y is not identical across windows."""
    for gen in ["sea", "agrawal", "hyperplane", "rbf"]:
        for seed in [1, 2]:
            df, _, _ = generate_standard_stream_v2(gen, seed=seed)
            windows = splitter.split(df)
            for w in range(1, len(windows)):
                y_prev = windows[w - 1].y.values
                y_curr = windows[w].y.values
                min_len = min(len(y_prev), len(y_curr))
                identical_fraction = (y_prev[:min_len] == y_curr[:min_len]).mean()
                # If y were identical across windows, identical_fraction would be 1.0
                assert identical_fraction < 0.90, (
                    f"{gen} (seed {seed}) window {w-1} and {w} have {identical_fraction:.2%} identical y labels"
                )


def test_random_streams_v2_controls(splitter):
    """No-duplication and non-CP KS checks for generate_random_drift_stream_v2."""
    for coupling in [0.0, 0.25, 0.5, 1.0]:
        for seed in [6000, 6001, 6002]:
            df, cps = generate_random_drift_stream_v2(seed, drift_mode="mixed_decoupled", coupling=coupling)
            # Invariant: assert no duplication
            assert_no_duplication(df, n_windows=24, max_overlap_fraction=0.01)

            windows = splitter.split(df)
            features = [c for c in df.columns if c.startswith("feature_")]
            _, non_cp_ratios = compute_window_ks_ratios(windows, cps, features)
            mean_non_cp = np.mean(non_cp_ratios)
            # Controls have continuous harmless drift on features 6-14, so mean ratio is ~1.0
            assert 0.85 <= mean_non_cp <= 1.25, (
                f"mixed_decoupled_v2 (coupling {coupling}, seed {seed}) non-CP ratio {mean_non_cp:.4f} not in [0.85, 1.25]"
            )

