"""Diagnostic script to evaluate P4 calibration and z-score distributions.

Runs policy p4_shap_rank via ExperimentRunner on seeds 1-5 on:
(a) null streams (generate_null_stream)
(b) mixed_decoupled streams (generate_random_drift_stream_v2)

Saves:
- results/v4/diag_z_quantiles.csv
- results/v4/diag_z_distributions.png
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from driftx.experiment.runner import ExperimentRunner
from driftx.experiment.load_config import load_frozen
from scripts.run_null_stream import generate_null_stream
from scripts.random_streams_v2 import generate_random_drift_stream_v2


def run_condition(seeds, condition_type="null"):
    records = []
    for s in seeds:
        if condition_type == "null":
            df = generate_null_stream(n_windows=24, samples_per_window=1500, n_features=15, seed=s)
        else:
            df, _ = generate_random_drift_stream_v2(
                seed=s, n_windows=24, n=1500, p=15, drift_mode="mixed_decoupled", coupling=0.0
            )

        cfg = load_frozen({
            "project": {"seed": s, "n_seeds": 1},
            "policy": {"active_policies": ["p4_shap_rank"]},
            "mlflow": {"enabled": False},
            "output": {"save_csv": False, "export_artifacts": False},
            "model": {"params": {"n_jobs": 1}},
        })

        ev = ExperimentRunner(cfg).run_all(df_override=df, output_filename=f"temp_diag_{condition_type}_{s}.csv")
        ev_active = ev[ev["window_id"] > 0]

        for _, row in ev_active.iterrows():
            records.append({
                "condition": condition_type,
                "seed": s,
                "window_id": int(row["window_id"]),
                "z_stat": float(row["z_stat"]),
                "z_mag": float(row["z_mag"]),
                "z_rank": float(row["z_rank"]),
            })
    return pd.DataFrame(records)


def main():
    seeds = [1, 2, 3, 4, 5]
    os.makedirs("results/v4", exist_ok=True)

    print("Running P4 diagnostic on null streams...")
    df_null = run_condition(seeds, condition_type="null")

    print("Running P4 diagnostic on mixed_decoupled streams...")
    df_mixed = run_condition(seeds, condition_type="mixed_decoupled")

    df_all = pd.concat([df_null, df_mixed], ignore_index=True)

    # Compute quantiles (0, 50, 90, 99, 100) per condition and metric
    quantiles = [0.0, 0.50, 0.90, 0.99, 1.00]
    q_names = ["q0 (min)", "q50 (median)", "q90", "q99", "q100 (max)"]

    rows = []
    for cond in ["null", "mixed_decoupled"]:
        sub = df_all[df_all["condition"] == cond]
        for metric in ["z_stat", "z_mag", "z_rank"]:
            vals = sub[metric].values
            q_vals = np.quantile(vals, quantiles)
            row = {"condition": cond, "metric": metric}
            for q_name, q_val in zip(q_names, q_vals):
                row[q_name] = round(float(q_val), 4)
            rows.append(row)

    df_quantiles = pd.DataFrame(rows)
    df_quantiles.to_csv("results/v4/diag_z_quantiles.csv", index=False)
    print("Saved results/v4/diag_z_quantiles.csv:")
    print(df_quantiles.to_string(index=False))

    # Plot histograms
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharey="row")
    metrics = ["z_stat", "z_mag", "z_rank"]
    conditions = ["null", "mixed_decoupled"]

    for i, m in enumerate(metrics):
        for j, c in enumerate(conditions):
            ax = axes[i, j]
            vals = df_all[df_all["condition"] == c][m]
            ax.hist(vals, bins=20, color="steelblue" if c == "null" else "darkorange", edgecolor="black", alpha=0.7)
            ax.set_title(f"{m} ({c})")
            ax.set_xlabel("Score / Z-score")
            ax.set_ylabel("Count")
            ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = "results/v4/diag_z_distributions.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved histogram plot to {plot_path}")


if __name__ == "__main__":
    main()

