"""Test Kolmogorov-Smirnov detector null calibration."""
import numpy as np
import pandas as pd
import pytest

from driftx.detection.ks_detector import KSDriftDetector


def test_ks_calibration():
    """Verify that under iid N(0,1), n=1500 per side, 15 features, 20 repetitions,
    the empirical mean of mean_d_ratio lies within [0.60, 0.68].
    """
    rng = np.random.RandomState(42)
    n = 1500
    p = 15
    repetitions = 20
    d_ratios = []

    detector = KSDriftDetector(alpha=0.05)

    for _ in range(repetitions):
        ref_data = rng.normal(0, 1, size=(n, p))
        cur_data = rng.normal(0, 1, size=(n, p))

        ref_df = pd.DataFrame(ref_data, columns=[f"feat_{j}" for j in range(p)])
        cur_df = pd.DataFrame(cur_data, columns=[f"feat_{j}" for j in range(p)])

        detector.set_reference(ref_df)
        res = detector.detect(cur_df)
        d_ratios.append(res["mean_d_ratio"])

    avg_d_ratio = float(np.mean(d_ratios))
    assert 0.60 <= avg_d_ratio <= 0.68, f"Mean d_ratio {avg_d_ratio} outside [0.60, 0.68]"

