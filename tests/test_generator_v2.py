"""Tests for generate_random_drift_stream_v2."""
import numpy as np
import pandas as pd
import pytest

from scripts.random_streams import generate_random_drift_stream
from scripts.random_streams_v2 import generate_random_drift_stream_v2


def test_coupling_zero_bit_identical_to_v1():
    """(a) for seeds 4000-4004, coupling=0 equals the original stream exactly."""
    for s in range(4000, 4005):
        df_v1, cps_v1 = generate_random_drift_stream(seed=s, drift_mode="mixed_decoupled")
        df_v2, cps_v2 = generate_random_drift_stream_v2(seed=s, drift_mode="mixed_decoupled", coupling=0.0)

        assert cps_v1 == cps_v2
        pd.testing.assert_frame_equal(df_v1, df_v2, check_exact=True)


def test_mean_by_window_invariants():
    """(b) invariants on v2's recorded mean_by_window:
    - features 6-14 may change every window
    - features 0-5 change ONLY at change-point windows (and only on informative features when coupling=0)
    - every informative feature is in {0..5}
    """
    for s in range(4000, 4005):
        df_v2, cps, cp_info = generate_random_drift_stream_v2(
            seed=s, drift_mode="mixed_decoupled", coupling=0.0, return_info=True
        )
        means = df_v2.attrs["mean_by_window"]
        informs = df_v2.attrs["informative"]

        for w in range(len(means)):
            # Every informative feature is in {0..5}
            assert all(feat in range(6) for feat in informs[w])

            if w > 0:
                prev_m = means[w - 1]
                curr_m = means[w]

                # Features 0-5 change ONLY at change-point windows (when cov_visible was True)
                h_diff = np.where(np.abs(curr_m[:6] - prev_m[:6]) > 1e-12)[0]
                if w not in cps:
                    assert len(h_diff) == 0, f"Seed {s}, window {w} is not a CP but features {h_diff} shifted"
                else:
                    # At CP windows, if features 0-5 changed, they must be among informative features
                    for feat in h_diff:
                        assert feat in informs[w]


def test_coupling_invariance_on_y_and_timestamps():
    """(c) coupling>0 leaves y-generating coefficients, window timestamps, and y unchanged vs coupling=0."""
    for s in range(4000, 4003):
        df_c0, cps_0 = generate_random_drift_stream_v2(seed=s, drift_mode="mixed_decoupled", coupling=0.0)
        for c in [0.25, 0.5, 1.0]:
            df_c, cps_c = generate_random_drift_stream_v2(seed=s, drift_mode="mixed_decoupled", coupling=c)

            assert cps_0 == cps_c
            pd.testing.assert_series_equal(df_c0["TransactionDT"], df_c["TransactionDT"], check_exact=True)
            pd.testing.assert_series_equal(df_c0["isFraud"], df_c["isFraud"], check_exact=True)
            pd.testing.assert_series_equal(df_c0["true_cp"], df_c["true_cp"], check_exact=True)

            # Check coef by window unchanged
            coef_0 = df_c0.attrs["coef_by_window"]
            coef_c = df_c.attrs["coef_by_window"]
            for w in coef_0:
                np.testing.assert_allclose(coef_0[w], coef_c[w])

