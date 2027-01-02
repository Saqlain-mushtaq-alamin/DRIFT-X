"""DRIFT-X v4: Dose-Response Experiment (Phase 6, MUST-HAVE mechanism evidence).

Evaluates the transition from decoupled to coupled drift across coupling levels:
c in {0.0, 0.25, 0.50, 1.0} on seeds 6000-6019 (N=20 paired across c).

Policies:
- p0_never (1 job)
- p1_fixed (10 jobs)
- p2_drift_only (14 jobs)
- p5_dis_fused (14 jobs)
- p7_weighted_ks (19 jobs)
- p5_wstat_only (20 jobs)
- p14_oracle (1 job)
Total jobs per stream = 79.
"""
import os
import sys
import json
import logging
import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from driftx.experiment.runner import ExperimentRunner, get_git_commit, get_git_dirty, get_frozen_hash
from driftx.experiment.load_config import load_frozen
from driftx.policy.p14_oracle import cp_scores
from scripts.run_budget_curves import (
    GRIDS, compute_metrics, chance_level, curve_at
)
from scripts.random_streams_v2 import generate_random_drift_stream_v2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("V4DoseResponse")

DOSE_POLICIES = [
    "p0_never",
    "p1_fixed",
    "p2_drift_only",
    "p5_dis_fused",
    "p7_weighted_ks",
    "p5_wstat_only",
    "p14_oracle",
]

DOSE_GRIDS = {p: GRIDS[p] for p in DOSE_POLICIES}
import hashlib
DOSE_GRIDS_HASH = hashlib.sha256(json.dumps(DOSE_GRIDS, sort_keys=True).encode()).hexdigest()[:12]

SPENT_RANGES = [
    range(1, 11),
    range(1000, 1030),
    range(2000, 2030),
    range(3000, 3030),
    range(4000, 4030),
    range(5000, 5030),  # Spent on Phase 5 standard generators
]


def hypothesis_v4_is_committed() -> bool:
    r = subprocess.run(
        ["git", "status", "--porcelain", "HYPOTHESIS_v4.md"],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return r.returncode == 0 and len(r.stdout.strip()) == 0


def run_one_dose(
    df: pd.DataFrame,
    cps: List[int],
    cp_info: Dict[int, bool],
    s: int,
    c: float,
    pol: str,
    sec: str,
    key: str,
    val: Any
) -> Dict[str, Any]:
    """Execute a single policy evaluation job on a v2 drift stream with coupling c."""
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
        "project": {"seed": s, "n_seeds": 1},
        "policy": {"active_policies": [real_pol]},
        "mlflow": {"enabled": False},
        "output": {"save_csv": False, "export_artifacts": False},
        "model": {"params": {"n_jobs": 1}},
    })
    if extra_fusion:
        cfg["fusion"].update(extra_fusion)
    if real_pol == "p14_oracle":
        cfg["policy"]["oracle_cps"] = [int(cp) for cp in cps]
    elif key != "unused":
        cfg[sec][key] = val
        if sec == "fusion" and key == "dis_threshold":
            cfg["fusion"]["fixed_threshold"] = val

    runner = ExperimentRunner(cfg)
    ev = runner.run_all(df_override=df, output_filename=f"temp_dose_{s}_{c}_{pol}.csv")
    ev_active = ev[ev["window_id"] > 0]

    if len(cps) > 0:
        rec, prec, rec_vis, rec_invis = cp_scores(ev, cps, tol=2, cp_info=cp_info)
    else:
        rec, prec, rec_vis, rec_invis = np.nan, np.nan, np.nan, np.nan

    return {
        "stream": s,
        "coupling": c,
        "mode": "mixed_decoupled",
        "policy": pol,
        "param_key": key,
        "param_val": val,
        "retrains": int(ev_active["retrained"].sum()),
        "acc": float(ev_active["accuracy"].mean()),
        "n_eval": len(ev_active),
        "cp_recall": rec,
        "cp_precision": prec,
        "cp_recall_vis": rec_vis,
        "cp_recall_invis": rec_invis,
        "n_cps": len(cps),
        "cps": json.dumps([int(cp) for cp in cps]),
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
        "frozen_hash": get_frozen_hash(),
        "grids_hash": DOSE_GRIDS_HASH,
    }


def chunk_is_valid(chunk_path: Path, expected_rows: int = 79) -> bool:
    if not chunk_path.exists():
        return False
    try:
        df = pd.read_csv(chunk_path)
        if len(df) != expected_rows:
            return False
        if df["frozen_hash"].iloc[0] != get_frozen_hash():
            return False
        if df["grids_hash"].iloc[0] != DOSE_GRIDS_HASH:
            return False
        if bool(df["git_dirty"].iloc[0]):
            return False
        return True
    except Exception:
        return False


def process_dose_coupling(c: float, seeds: List[int], n_jobs: int) -> pd.DataFrame:
    c_tag = f"{c:.2f}".rstrip("0").rstrip(".") if c not in (0.0, 1.0) else f"{c:.1f}"
    parts_dir = PROJECT_ROOT / "results" / "v4" / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    expected_jobs_per_stream = sum(len(g[2]) for g in DOSE_GRIDS.values())
    assert expected_jobs_per_stream == 79

    dfs = []
    for s in seeds:
        chunk_file = parts_dir / f"dose_{c}_{s}.csv"
        if chunk_is_valid(chunk_file, expected_jobs_per_stream):
            logger.info(f"Reusing verified chunk: {chunk_file.name}")
            dfs.append(pd.read_csv(chunk_file))
            continue

        logger.info(f"Generating stream: coupling {c} seed {s}")
        df_stream, cps, cp_info = generate_random_drift_stream_v2(
            seed=s,
            n_windows=24,
            n=1500,
            p=15,
            drift_mode="mixed_decoupled",
            coupling=c,
            return_info=True,
        )

        job_specs = [
            (pol, g[0], g[1], v)
            for pol, g in DOSE_GRIDS.items()
            for v in g[2]
        ]

        logger.info(f"Running {len(job_specs)} jobs for coupling {c} seed {s} (n_jobs={n_jobs})")
        results = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(run_one_dose)(
                df_stream, cps, cp_info, s, c, pol, sec, key, val
            )
            for pol, sec, key, val in job_specs
        )

        df_chunk = pd.DataFrame(results)
        tmp_file = chunk_file.with_suffix(".csv.tmp")
        df_chunk.to_csv(tmp_file, index=False)
        tmp_file.replace(chunk_file)
        logger.info(f"Saved chunk: {chunk_file} ({len(df_chunk)} rows)")
        dfs.append(df_chunk)

    df_raw = pd.concat(dfs, ignore_index=True)
    expected_total = len(seeds) * expected_jobs_per_stream
    assert len(df_raw) == expected_total, f"Expected {expected_total} rows, got {len(df_raw)}"

    # Save dose_<c>_raw.csv
    raw_path_primary = PROJECT_ROOT / "results" / "v4" / f"dose_{c}_raw.csv"
    df_raw.to_csv(raw_path_primary, index=False)
    logger.info(f"Saved merged raw: {raw_path_primary}")

    # Also save standard float formatting aliases if needed (e.g., dose_0.50_raw.csv, dose_0.25_raw.csv)
    raw_path_alias = PROJECT_ROOT / "results" / "v4" / f"dose_{c:.2f}_raw.csv"
    if raw_path_alias != raw_path_primary:
        df_raw.to_csv(raw_path_alias, index=False)

    return df_raw


def make_dose_response_plot(df_summary: pd.DataFrame, df_metrics: pd.DataFrame, out_path: Path):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 6), dpi=150)

    # Policy color & marker mappings
    style_map = {
        "p7_weighted_ks": ("#1f77b4", "o", "P7 (Weighted KS)"),
        "p5_wstat_only":  ("#2ca02c", "s", "wstat (SHAP-weighted KS)"),
        "p5_dis_fused":   ("#ff7f0e", "^", "P5 (DIS Fused)"),
        "p2_drift_only":  ("#d62728", "D", "P2 (Unweighted KS)"),
        "p1_fixed":       ("#7f7f7f", "v", "P1 (Fixed Interval)"),
        "p14_oracle":     ("#9467bd", "*", "P14 (Oracle)"),
    }

    couplings = sorted(df_summary["c"].unique())
    mean_chance = df_summary["chance level"].mean()
    plt.axhline(mean_chance, color="black", linestyle="--", linewidth=1.2, label=f"Random Chance ({mean_chance:.3f})")

    for pol, (color, marker, label) in style_map.items():
        sub = df_summary[df_summary["policy"] == pol].sort_values("c")
        if sub.empty:
            continue
        # Also compute standard error across streams from df_metrics
        sems = []
        for c in couplings:
            m_sub = df_metrics[(df_metrics["coupling"] == c) & (df_metrics["policy"] == pol)]
            vals = m_sub["cp_recall_invis"].dropna()
            se = vals.sem() if len(vals) > 1 else 0.0
            sems.append(se)

        plt.errorbar(
            sub["c"],
            sub["invisible recall at budget ~4"],
            yerr=sems,
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2,
            capsize=4,
            label=label,
        )

    plt.xlabel("Coupling Factor $c$ (Scale of Harmless Drift in Harmful Feature Pool)", fontsize=11)
    plt.ylabel("Invisible Change-Point Recall at Budget $B \\approx 4$", fontsize=11)
    plt.title("Dose-Response: Sensitivity to Concept Drift under Varying Feature Coupling", fontsize=12, fontweight="bold")
    plt.xticks(couplings, [f"{c:.2f}" for c in couplings])
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper left", frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logger.info(f"Saved plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="DRIFT-X v4 Dose-Response Runner (Phase 6)")
    parser.add_argument("--couplings", nargs="+", type=float, default=[0.0, 0.25, 0.50, 1.0])
    parser.add_argument("--seed-start", type=int, default=6000)
    parser.add_argument("--n-streams", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=min(8, max(1, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--confirmatory", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if get_git_dirty():
        raise RuntimeError("GUARD REFUSAL: Working tree is dirty. Commit all changes before running sweep.")

    if args.smoke:
        seeds = [1, 2]
        couplings = [0.0, 1.0]
        logger.info(f"SMOKE MODE on seeds {seeds}, couplings {couplings}")
    elif args.confirmatory:
        if not hypothesis_v4_is_committed():
            raise RuntimeError("GUARD REFUSAL: HYPOTHESIS_v4.md is not committed to git.")
        seeds = list(range(args.seed_start, args.seed_start + args.n_streams))
        couplings = args.couplings
        for s in seeds:
            for spent_range in SPENT_RANGES:
                if s in spent_range:
                    raise ValueError(f"GUARD REFUSAL: Seed {s} in spent range {spent_range}!")
            if s < 6000 or s >= 6020:
                raise ValueError(f"GUARD REFUSAL: Dose-response confirmatory seeds must be in [6000, 6019] (got {s})")
        logger.info(f"CONFIRMATORY DOSE-RESPONSE on seeds {seeds}, couplings {couplings}")
    else:
        raise ValueError("Must specify either --smoke or --confirmatory")

    all_metrics = []
    for c in couplings:
        logger.info("=" * 60)
        logger.info(f"Processing coupling c = {c}")
        df_raw = process_dose_coupling(c, seeds, n_jobs=args.n_jobs)

        m = compute_metrics(df_raw)
        m["coupling"] = c
        all_metrics.append(m)

        metrics_path = PROJECT_ROOT / "results" / "v4" / f"dose_{c}_metrics.csv"
        m.to_csv(metrics_path, index=False)

    df_metrics = pd.concat(all_metrics, ignore_index=True)

    # Build dose_response_summary.csv
    # Columns requested: c, policy, invisible recall at budget ~4, chance level, n_streams
    summary_rows = []
    for (c, pol), g in df_metrics.groupby(["coupling", "policy"]):
        summary_rows.append({
            "c": c,
            "policy": pol,
            "invisible recall at budget ~4": float(g["cp_recall_invis"].mean()),
            "chance level": float(g["chance_recall"].mean()),
            "n_streams": int(len(g)),
            "cp_recall_vis": float(g["cp_recall_vis"].mean()),
            "cp_recall": float(g["cp_recall"].mean()),
            "acc_at_4": float(g["acc@4"].mean()),
            "k_matched": float(g["k_matched"].mean()),
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_path = PROJECT_ROOT / "results" / "v4" / "dose_response_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    logger.info(f"Saved dose-response summary: {summary_path}")

    # Correlation analysis: Spearman rank correlation between coupling c and cp_recall_invis
    corr_rows = []
    for pol, g in df_metrics.groupby("policy"):
        valid = g.dropna(subset=["cp_recall_invis"])
        if len(valid) >= 4 and valid["coupling"].nunique() > 1:
            rho, pval = spearmanr(valid["coupling"], valid["cp_recall_invis"])
        else:
            rho, pval = np.nan, np.nan
        corr_rows.append({
            "policy": pol,
            "spearman_rho": float(rho),
            "p_value": float(pval),
            "n_eval": int(len(valid)),
        })
    df_corr = pd.DataFrame(corr_rows)
    corr_path = PROJECT_ROOT / "results" / "v4" / "dose_response_correlation.csv"
    df_corr.to_csv(corr_path, index=False)
    logger.info(f"Saved Spearman correlations: {corr_path}")

    # Generate plot
    plot_path = PROJECT_ROOT / "results" / "v4" / "dose_response_recall.png"
    make_dose_response_plot(df_summary, df_metrics, plot_path)

    logger.info("Phase 6 Dose-Response sweep completed successfully.")


if __name__ == "__main__":
    main()

