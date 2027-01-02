"""Tests for budget metrics and change-point scoring."""
import numpy as np
import pandas as pd
import pytest

from scripts.run_budget_curves import curve_at, cp_scores


def test_curve_at_interpolation():
    """Toy check for curve_at:
    p0=0.5, always=0.9, n_eval=10
    points: (retrains 2 -> acc 0.6, 6 -> acc 0.8)
    value at B=4 is 0.7, at B=0 is 0.5, at B=10 is 0.9.
    """
    df_points = pd.DataFrame({
        "retrains": [2, 6],
        "acc": [0.6, 0.8]
    })
    p0 = 0.5
    always = 0.9
    n_eval = 10

    val_b4 = curve_at(df_points, p0_acc=p0, always_acc=always, n_eval=n_eval, B=4.0)
    assert np.isclose(val_b4, 0.7), f"Expected 0.7 at B=4, got {val_b4}"

    val_b0 = curve_at(df_points, p0_acc=p0, always_acc=always, n_eval=n_eval, B=0.0)
    assert np.isclose(val_b0, 0.5), f"Expected 0.5 at B=0, got {val_b0}"

    val_b10 = curve_at(df_points, p0_acc=p0, always_acc=always, n_eval=n_eval, B=10.0)
    assert np.isclose(val_b10, 0.9), f"Expected 0.9 at B=10, got {val_b10}"


def test_cp_scores():
    """Toy check for cp_scores:
    cps={5, 10}, tol=2, retrained windows {3, 6, 12}
    gives recall 1.0 and precision 2/3.
    """
    # Create mock res_pol with window_id and retrained boolean
    # window_id > 0 is checked by cp_scores
    rows = []
    retrained_windows = {3, 6, 12}
    for w in range(1, 15):
        rows.append({
            "window_id": w,
            "retrained": (w in retrained_windows)
        })
    res_pol = pd.DataFrame(rows)

    cps = {5, 10}
    recall, precision, _, _ = cp_scores(res_pol, cps=cps, tol=2)

    assert np.isclose(recall, 1.0), f"Expected recall 1.0, got {recall}"
    assert np.isclose(precision, 2.0 / 3.0), f"Expected precision 2/3, got {precision}"

