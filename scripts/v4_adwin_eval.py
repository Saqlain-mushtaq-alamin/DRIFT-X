"""Check p10_adwin on standard_streams_v2 with TUNING seeds 1-10 ONLY.

Rule R3: Seeds 1-10 are tuning/smoke ONLY. Do NOT run seeds >= 7000.
Do NOT modify any confirmatory files. Report only.
"""
import os
import sys
import unittest.mock
sys.modules['cv2'] = unittest.mock.MagicMock()
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np

os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.standard_streams_v2 import generate_standard_stream_v2
from driftx.experiment.runner import ExperimentRunner
from driftx.experiment.load_config import load_frozen
import driftx.training.trainer
import sklearn.model_selection

# Safe fallback
_orig_train_test_split = sklearn.model_selection.train_test_split

def _safe_train_test_split(*arrays, **options):
    if "stratify" in options and options["stratify"] is not None:
        strat = options["stratify"]
        if hasattr(strat, "value_counts") and (strat.value_counts().min() < 2):
            options["stratify"] = None
    return _orig_train_test_split(*arrays, **options)

sklearn.model_selection.train_test_split = _safe_train_test_split
driftx.training.trainer.train_test_split = _safe_train_test_split

DELTAS = [1e-10, 0.0001, 0.001, 0.002, 0.01, 0.05, 0.1, 0.3, 0.6, 0.9, 0.99]


def run_one_adwin(gen: str, s: int, delta: float, df) -> dict:
    cfg = load_frozen({
        "project": {"seed": s, "n_seeds": 1},
        "policy": {
            "active_policies": ["p10_adwin"],
            "adwin_delta": delta,
        },
        "mlflow": {"enabled": False},
        "output": {"save_csv": False, "export_artifacts": False},
        "model": {"params": {"n_jobs": 1}},
    })
    ev = ExperimentRunner(cfg).run_all(df_override=df, output_filename=f"temp_adwin_{gen}_{s}_{delta}.csv")
    ev_active = ev[ev["window_id"] > 0]
    return {
        "generator": gen,
        "seed": s,
        "delta": delta,
        "retrains": int(ev_active["retrained"].sum()),
        "mean_acc": float(ev_active["accuracy"].mean()),
    }


def main():
    gens = ["sea", "agrawal", "hyperplane", "rbf"]
    tuning_seeds = list(range(1, 11))

    for s in tuning_seeds:
        assert 1 <= s <= 10, f"Violation: seed {s} is not a tuning seed!"

    records = []
    for gen in gens:
        print(f"Evaluating {gen} across tuning seeds {tuning_seeds}...", flush=True)
        for s in tuning_seeds:
            df, cps, cp_info = generate_standard_stream_v2(gen, s)
            for d in DELTAS:
                res = run_one_adwin(gen, s, d, df)
                records.append(res)
            print(f"  {gen} seed {s} done.", flush=True)

    df_res = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "results" / "v4" / "adwin_tuning_seeds.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(df_res)} rows)", flush=True)

    piv = df_res.pivot_table(index="delta", columns="generator", values="retrains", aggfunc=["mean", "min", "max", "nunique"])
    print("\nADWIN Retrain Summary Across Tuning Seeds 1-10:\n", flush=True)
    print(piv.to_string(), flush=True)


if __name__ == "__main__":
    main()

