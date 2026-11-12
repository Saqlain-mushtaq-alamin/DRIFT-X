"""DRIFT-X v4: Real-Stream Temporal Replicates (Phase 7, SHOULD-HAVE).

Evaluates sensitivity to window alignment across 5 overlapping temporal replicates:
- NOAA Weather (NEweather): drop first r * 150 rows (r in 0..4)
- Australian NSW Electricity (ELEC2): drop first r * 450 rows (r in 0..4)

METHODOLOGICAL NOTE ON REPLICATES:
These temporal replicates OVERLAP heavily (e.g. >95% shared observations).
They evaluate sensitivity to window alignment and phase shifts, NOT independent samples.
They must be reported descriptively, NOT as confirmatory independent hypothesis tests.
"""
import os
import sys
import json
import yaml
import logging
import argparse
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from driftx.experiment.runner import ExperimentRunner, get_git_commit, get_git_dirty, get_frozen_hash
from driftx.experiment.load_config import load_frozen
from driftx.data.ingestor import DataIngestor
from scripts.run_budget_curves import (
    GRIDS, curve_at
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("V4RealReplicates")

REAL_POLICIES = [
    "p0_never",
    "p1_fixed",
    "p2_drift_only",
    "p5_dis_fused",
    "p7_weighted_ks",
    "p5_wstat_only",
]

REAL_GRIDS = {p: GRIDS[p] for p in REAL_POLICIES}
import hashlib
REAL_GRIDS_HASH = hashlib.sha256(json.dumps(REAL_GRIDS, sort_keys=True).encode()).hexdigest()[:12]


def load_dataset_full(dataset: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    config_path = PROJECT_ROOT / "configs" / "datasets" / f"{dataset}.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        d_cfg = yaml.safe_load(f)
    ingestor = DataIngestor(d_cfg["data"])
    df = ingestor.load(data_dir=str(PROJECT_ROOT / "data" / "raw"))
    return df, d_cfg


def run_one_real(
    df: pd.DataFrame,
    dataset: str,
    d_cfg: Dict[str, Any],
    r: int,
    pol: str,
    sec: str,
    key: str,
    val: Any
) -> Dict[str, Any]:
    """Execute a single policy evaluation job on a real-stream temporal replicate."""
    real_pol, extra_fusion = pol, {}
    if pol == "p5_stat_only":
        real_pol = "p5_dis_fused"
        extra_fusion = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "gating_mode": "none",
                        "stat_weighting": "none", "clip_max": 1000.0}
    elif pol == "p5_wstat_only":
        real_pol = "p5_dis_fused"
        extra_fusion = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "gating_mode": "none",
                        "stat_weighting": "shap", "clip_max": 1000.0}
    elif pol == "p5_mag_only":
        real_pol = "p5_dis_fused"
        extra_fusion = {"alpha": 0.0, "beta": 1.0, "gamma": 0.0, "gating_mode": "none",
                        "clip_max": 1000.0}

    cfg = load_frozen({
        "project": {"seed": 42 + r, "n_seeds": 1},
        "policy": {"active_policies": [real_pol]},
        "mlflow": {"enabled": False},
        "output": {"save_csv": False, "export_artifacts": False},
        "model": {"params": {"n_jobs": 1}},
    })
    cfg["data"].update(d_cfg["data"])
    if extra_fusion:
        cfg["fusion"].update(extra_fusion)
    if key != "unused":
        cfg[sec][key] = val
        if sec == "fusion" and key == "dis_threshold":
            cfg["fusion"]["fixed_threshold"] = val

    runner = ExperimentRunner(cfg)
    ev = runner.run_all(df_override=df, output_filename=f"temp_real_{dataset}_{r}_{pol}.csv")
    ev_active = ev[ev["window_id"] > 0]

    return {
        "dataset": dataset,
        "replicate": r,
        "policy": pol,
        "param_key": key,
        "param_val": val,
        "retrains": int(ev_active["retrained"].sum()),
        "acc": float(ev_active["accuracy"].mean()),
        "n_eval": len(ev_active),
        "data_source": "real",
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
        "frozen_hash": get_frozen_hash(),
        "grids_hash": REAL_GRIDS_HASH,
    }


def chunk_is_valid(chunk_path: Path, expected_rows: int = 78) -> bool:
    if not chunk_path.exists():
        return False
    try:
        df = pd.read_csv(chunk_path)
        if len(df) != expected_rows:
            return False
        if df["frozen_hash"].iloc[0] != get_frozen_hash():
            return False
        if df["grids_hash"].iloc[0] != REAL_GRIDS_HASH:
            return False
        if bool(df["git_dirty"].iloc[0]):
            return False
        return True
    except Exception:
        return False


def process_dataset_replicates(
    dataset: str,
    offsets: List[int],
    n_jobs: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=" * 60)
    logger.info(f"Processing real-stream dataset: {dataset.upper()} ({len(offsets)} replicates)")
    df_full, d_cfg = load_dataset_full(dataset)
    logger.info(f"Full dataset shape: {df_full.shape}")

    parts_dir = PROJECT_ROOT / "results" / "v4" / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    expected_jobs_per_rep = sum(len(g[2]) for g in REAL_GRIDS.values())
    assert expected_jobs_per_rep == 78

    raw_dfs = []
    metrics_rows = []

    for r, offset in enumerate(offsets):
        chunk_file = parts_dir / f"real_{dataset}_r{r}.csv"
        if chunk_is_valid(chunk_file, expected_jobs_per_rep):
            logger.info(f"Reusing verified chunk: {chunk_file.name}")
            df_rep_raw = pd.read_csv(chunk_file)
        else:
            logger.info(f"Replicate r={r} (offset={offset} rows): slicing data...")
            df_slice = df_full.iloc[offset:].copy().reset_index(drop=True)

            job_specs = [
                (pol, g[0], g[1], v)
                for pol, g in REAL_GRIDS.items()
                for v in g[2]
            ]
            logger.info(f"Running {len(job_specs)} jobs for {dataset} r={r} (n_jobs={n_jobs})")
            results = Parallel(n_jobs=n_jobs, verbose=0)(
                delayed(run_one_real)(
                    df_slice, dataset, d_cfg, r, pol, sec, key, val
                )
                for pol, sec, key, val in job_specs
            )
            df_rep_raw = pd.DataFrame(results)
            tmp_file = chunk_file.with_suffix(".csv.tmp")
            df_rep_raw.to_csv(tmp_file, index=False)
            tmp_file.replace(chunk_file)
            logger.info(f"Saved chunk: {chunk_file} ({len(df_rep_raw)} rows)")

        raw_dfs.append(df_rep_raw)

        # Compute budget curves for this replicate
        p0 = df_rep_raw[df_rep_raw["policy"] == "p0_never"]
        always = df_rep_raw[(df_rep_raw["policy"] == "p1_fixed") & (df_rep_raw["param_val"] == 1)]
        p0_acc, always_acc = float(p0["acc"].iloc[0]), float(always["acc"].iloc[0])
        n_eval = int(df_rep_raw["n_eval"].iloc[0])

        for pol, g in df_rep_raw.groupby("policy"):
            if pol == "p0_never":
                continue
            at = {f"acc@{B}": curve_at(g, p0_acc, always_acc, n_eval, B) for B in (3, 4, 5)}
            for B in (3, 4, 5):
                at[f"near@{B}"] = bool((g["retrains"] - B).abs().min() <= 1)
            budgets = range(1, 11)
            auc = float(np.mean([curve_at(g, p0_acc, always_acc, n_eval, B) for B in budgets]))
            auc_cov = float(np.mean([(g["retrains"] - B).abs().min() <= 1 for B in budgets]))
            metrics_rows.append({
                "dataset": dataset,
                "replicate": r,
                "offset_rows": offset,
                "policy": pol,
                **at,
                "auc": auc,
                "auc_cov": auc_cov,
                "min_retrains": int(g["retrains"].min()),
                "max_retrains": int(g["retrains"].max()),
                "p0_acc": p0_acc,
                "always_acc": always_acc,
                "n_eval": n_eval,
            })

    df_all_raw = pd.concat(raw_dfs, ignore_index=True)
    df_metrics = pd.DataFrame(metrics_rows)

    # Save real_<dataset>_replicates.csv
    replicates_csv = PROJECT_ROOT / "results" / "v4" / f"real_{dataset}_replicates.csv"
    df_metrics.to_csv(replicates_csv, index=False)
    logger.info(f"Saved replicates metrics: {replicates_csv} ({len(df_metrics)} rows)")

    raw_csv = PROJECT_ROOT / "results" / "v4" / f"real_{dataset}_replicates_raw.csv"
    df_all_raw.to_csv(raw_csv, index=False)
    logger.info(f"Saved replicates raw: {raw_csv} ({len(df_all_raw)} rows)")

    return df_all_raw, df_metrics


def main():
    parser = argparse.ArgumentParser(description="DRIFT-X v4 Real Replicates Runner (Phase 7)")
    parser.add_argument("--n-jobs", type=int, default=min(8, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    if get_git_dirty():
        raise RuntimeError("GUARD REFUSAL: Working tree is dirty. Commit all changes before running sweep.")

    dataset_offsets = {
        "weather": [r * 150 for r in range(5)],
        "electricity": [r * 450 for r in range(5)],
    }

    all_metrics = []
    for dataset, offsets in dataset_offsets.items():
        _, df_m = process_dataset_replicates(dataset, offsets, n_jobs=args.n_jobs)
        all_metrics.append(df_m)

    df_all_metrics = pd.concat(all_metrics, ignore_index=True)

    # Build real_replicates_summary.csv: mean/min/max across replicates
    summary_rows = []
    for (dataset, pol), g in df_all_metrics.groupby(["dataset", "policy"]):
        summary_rows.append({
            "dataset": dataset,
            "policy": pol,
            "n_replicates": int(len(g)),
            "acc@3_mean": float(g["acc@3"].mean()),
            "acc@3_min": float(g["acc@3"].min()),
            "acc@3_max": float(g["acc@3"].max()),
            "acc@4_mean": float(g["acc@4"].mean()),
            "acc@4_min": float(g["acc@4"].min()),
            "acc@4_max": float(g["acc@4"].max()),
            "acc@5_mean": float(g["acc@5"].mean()),
            "acc@5_min": float(g["acc@5"].min()),
            "acc@5_max": float(g["acc@5"].max()),
            "auc_mean": float(g["auc"].mean()),
            "auc_min": float(g["auc"].min()),
            "auc_max": float(g["auc"].max()),
            "near@4_mean": float(g["near@4"].mean()),
            "auc_cov_mean": float(g["auc_cov"].mean()),
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_path = PROJECT_ROOT / "results" / "v4" / "real_replicates_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    logger.info(f"Saved real replicates summary: {summary_path}")

    logger.info("Phase 7 Real-stream temporal replicates completed successfully.")


if __name__ == "__main__":
    main()
