"""DRIFT-X v4 sweep runner for standard synthetic drift generators.

Executes the reduced policy evaluation grid (10 policies, 107 jobs per stream)
on standard generators (sea, agrawal, hyperplane, rbf) with per-stream atomic chunking.
"""
import os
import sys
import json
import logging
import argparse
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import sklearn.model_selection

# Safe fallback for minority class count < 2 (Bug Entry 3 in results/v4/BUGS.md)
_orig_train_test_split = sklearn.model_selection.train_test_split


def _safe_train_test_split(*arrays, **options):
    if "stratify" in options and options["stratify"] is not None:
        strat = options["stratify"]
        if hasattr(strat, "value_counts") and (strat.value_counts().min() < 2):
            options["stratify"] = None
    return _orig_train_test_split(*arrays, **options)


sklearn.model_selection.train_test_split = _safe_train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from driftx.experiment.runner import ExperimentRunner, get_git_commit, get_git_dirty, get_frozen_hash
import driftx.training.trainer
driftx.training.trainer.train_test_split = _safe_train_test_split
from driftx.experiment.load_config import load_frozen
from scripts.run_budget_curves import (
    GRIDS, GRIDS_HASH, compute_metrics, run_family, cp_scores,
    MIN_COV_ACC4, MIN_COV_AUC, chance_level
)
from scripts.standard_streams_v2 import generate_standard_stream_v2, assert_no_duplication

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("V4Sweep")

# Amendment A1: p10_adwin dropped from standard generator sweep due to flat retrain counts
REDUCED_POLICIES = [
    "p0_never",
    "p1_fixed",
    "p2_drift_only",
    "p5_dis_fused",
    "p7_weighted_ks",
    "p5_wstat_only",
    "p8_random_budget",
    "p13_page_hinkley",
    "p14_oracle",
]

# Total jobs per stream = 98 (107 - 9 from adwin)
V4_GRIDS = {p: GRIDS[p] for p in REDUCED_POLICIES}
import hashlib
V4_GRIDS_HASH = hashlib.sha256(json.dumps(V4_GRIDS, sort_keys=True).encode()).hexdigest()[:12]

SPENT_RANGES = [
    range(1, 11),       # tuning / smoke
    range(1000, 1030),  # v1 exploratory
    range(2000, 2030),  # v2 tuning
    range(3000, 3030),  # v2 confirmatory / v3 look
    range(4000, 4030),  # v3 confirmatory / v4 look
    range(5000, 5030),  # v4 spent / invalid standard generator look (A1)
    range(6000, 6020),  # v4 dose-response look (Phase 6)
]

V4_PRIMARY_TESTS = {
    "p7_weighted_ks": ["p2_drift_only", "p1_fixed"],
    "p5_wstat_only":  ["p2_drift_only"],
    "p5_dis_fused":   ["p2_drift_only", "p1_fixed"],
}


def run_one_generic(
    df: pd.DataFrame,
    cps: List[int],
    cp_info: Dict[int, bool],
    s: int,
    gen: str,
    pol: str,
    sec: str,
    key: str,
    val: Any
) -> Dict[str, Any]:
    """
    Run one policy evaluation job on a pre-generated stream dataframe.

    Code correspondence with scripts/run_budget_curves.run_one:
    - Identical policy override and fusion ablation routing (p5_stat_only, p5_wstat_only, p5_mag_only)
    - Identical frozen config overrides (seed, active_policies, mlflow disabled, save_csv disabled, n_jobs=1)
    - Identical oracle change-point passing and fixed threshold mapping
    - Identical ExperimentRunner execution and active-window (window_id > 0) slicing
    - Identical change-point scoring (cp_scores with tol=2) and metadata recording

    Differences vs run_budget_curves.run_one:
    1. df, cps, cp_info are passed in directly (pre-generated) rather than calling generate_random_drift_stream.
    2. Returned dict includes "gen": gen.
    """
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
        cfg["policy"]["oracle_cps"] = [int(c) for c in cps]
    elif key != "unused":
        cfg[sec][key] = val
        if sec == "fusion" and key == "dis_threshold":
            cfg["fusion"]["fixed_threshold"] = val

    sklearn.model_selection.train_test_split = _safe_train_test_split
    driftx.training.trainer.train_test_split = _safe_train_test_split
    ev = ExperimentRunner(cfg).run_all(df_override=df, output_filename=f"temp_v4_{gen}_{s}_{pol}.csv")
    ev_active = ev[ev["window_id"] > 0]

    if len(cps) > 0:
        rec, prec, rec_vis, rec_invis = cp_scores(ev, cps, tol=2, cp_info=cp_info)
    else:
        rec, prec, rec_vis, rec_invis = np.nan, np.nan, np.nan, np.nan

    return {
        "stream": s, "gen": gen, "mode": gen, "policy": pol, "param_key": key, "param_val": val,
        "retrains": int(ev_active["retrained"].sum()),
        "acc": float(ev_active["accuracy"].mean()),
        "n_eval": len(ev_active),
        "cp_recall": rec, "cp_precision": prec,
        "cp_recall_vis": rec_vis, "cp_recall_invis": rec_invis,
        "n_cps": len(cps), "cps": json.dumps([int(c) for c in cps]),
        "git_commit": get_git_commit(), "git_dirty": get_git_dirty(),
        "frozen_hash": get_frozen_hash(), "grids_hash": V4_GRIDS_HASH,
    }


def chunk_is_valid(chunk_path: Path, expected_rows: int = 98) -> bool:
    """Verify chunk exists, has expected rows, and matches provenance."""
    if not chunk_path.exists():
        return False
    try:
        df = pd.read_csv(chunk_path)
        if len(df) != expected_rows:
            return False
        if df["frozen_hash"].iloc[0] != get_frozen_hash():
            return False
        if df["grids_hash"].iloc[0] != V4_GRIDS_HASH:
            return False
        if bool(df["git_dirty"].iloc[0]):
            return False
        return True
    except Exception:
        return False


def run_stream_chunk(gen: str, seed: int, n_jobs: int) -> pd.DataFrame:
    """Run all 98 jobs for a single stream and save chunk atomically."""
    parts_dir = PROJECT_ROOT / "results" / "v4" / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = parts_dir / f"{gen}_{seed}.csv"

    if chunk_is_valid(chunk_path, 98):
        logger.info(f"Skipping completed chunk: {gen} seed {seed}")
        return pd.read_csv(chunk_path)

    logger.info(f"Generating stream: {gen} seed {seed}")
    df_stream, cps, cp_info = generate_standard_stream_v2(gen, seed)
    assert_no_duplication(df_stream, n_windows=24)

    # Build 98 jobs for reduced policies (excluding adwin per Amendment A1)
    jobs = []
    for pol in REDUCED_POLICIES:
        sec, key, vals = GRIDS[pol]
        for val in vals:
            jobs.append((df_stream, cps, cp_info, seed, gen, pol, sec, key, val))

    assert len(jobs) == 98, f"Expected 98 jobs, got {len(jobs)}"

    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(run_one_generic)(*job) for job in jobs
    )
    df_chunk = pd.DataFrame(results)

    # Atomic write
    tmp_path = parts_dir / f"{gen}_{seed}.csv.tmp"
    df_chunk.to_csv(tmp_path, index=False)
    os.replace(tmp_path, chunk_path)
    logger.info(f"Saved chunk: {chunk_path} ({len(df_chunk)} rows)")
    return df_chunk


def process_generator(gen: str, seeds: List[int], n_jobs: int):
    """Run all streams for a generator, merge chunks, and compute metrics/tests."""
    logger.info("=" * 60)
    logger.info(f"Processing generator: {gen.upper()} ({len(seeds)} streams)")

    for seed in seeds:
        run_stream_chunk(gen, seed, n_jobs=n_jobs)

    # Merge all stream chunks for this generator
    parts_dir = PROJECT_ROOT / "results" / "v4" / "parts"
    chunks = []
    for seed in seeds:
        cp = parts_dir / f"{gen}_{seed}.csv"
        assert cp.exists(), f"Missing chunk {cp}"
        chunks.append(pd.read_csv(cp))

    df_raw = pd.concat(chunks, ignore_index=True)
    expected_total = len(seeds) * 98
    assert len(df_raw) == expected_total, f"Expected {expected_total} rows, got {len(df_raw)}"

    raw_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_raw.csv"
    df_raw.to_csv(raw_path, index=False)
    logger.info(f"Saved merged raw: {raw_path}")

    # Compute metrics
    m = compute_metrics(df_raw)
    metrics_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_metrics.csv"
    m.to_csv(metrics_path, index=False)
    logger.info(f"Saved metrics: {metrics_path}")

    # Tests handling: full strict and relaxed paired tests across ALL generators
    test_cols = ["family", "metric", "ref", "vs", "n", "diff_mean", "ci_95_lo", "ci_95_hi", "stat", "p_val", "p_holm", "wins", "losses", "ties"]
    tests, dropped = [], []
    for metric in ("auc", "acc@4"):
        t, dr = run_family(m, metric, "primary", V4_PRIMARY_TESTS)
        if not t.empty:
            tests.append(t)
        dropped += dr
    df_tests = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame(columns=test_cols)

    # Relaxed primary family tests (min_cov 0.5 auc / 0.6 acc@4)
    relaxed_tests, _ = [], []
    for metric, mc in (("auc", 0.5), ("acc@4", 0.6)):
        t_rel, _ = run_family(m, metric, "primary_relaxed", V4_PRIMARY_TESTS, min_cov=mc)
        if not t_rel.empty:
            relaxed_tests.append(t_rel)
    df_relaxed = pd.concat(relaxed_tests, ignore_index=True) if relaxed_tests else pd.DataFrame(columns=test_cols)

    tests_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_tests.csv"
    df_tests.to_csv(tests_path, index=False)

    dropped_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_dropped_tests.csv"
    pd.DataFrame(dropped).to_csv(dropped_path, index=False)
    logger.info(f"Saved strict tests: {tests_path} ({len(df_tests)} rows, {len(dropped)} dropped)")

    relaxed_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_relaxed_tests.csv"
    df_relaxed.to_csv(relaxed_path, index=False)
    logger.info(f"Saved relaxed tests: {relaxed_path}")

    # Summary table
    summary = m.groupby("policy").agg(
        n_streams=("stream", "count"),
        acc_at_3=("acc@3", "mean"), near_3=("near@3", "mean"),
        acc_at_4=("acc@4", "mean"), near_4=("near@4", "mean"),
        acc_at_5=("acc@5", "mean"), near_5=("near@5", "mean"),
        curve_auc=("auc", "mean"), auc_cov=("auc_cov", "mean"),
        k_matched=("k_matched", "mean"),
        cp_recall=("cp_recall", "mean"), cp_precision=("cp_precision", "mean"),
        chance_recall=("chance_recall", "mean"), chance_precision=("chance_precision", "mean"),
        cp_recall_vis=("cp_recall_vis", "mean"), cp_recall_invis=("cp_recall_invis", "mean"),
    ).reset_index().sort_values("curve_auc", ascending=False)
    summary_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")


def hypothesis_v4_is_committed() -> bool:
    """Verify HYPOTHESIS_v4.md is committed and tracked in git."""
    try:
        r = subprocess.run(["git", "ls-files", "--error-unmatch", "HYPOTHESIS_v4.md"],
                           cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return r.returncode == 0
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="DRIFT-X v4 sweep runner")
    parser.add_argument("--generators", nargs="+", default=["sea", "agrawal", "hyperplane", "rbf"])
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--n-streams", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=min(8, max(1, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--confirmatory", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    # Provenance guards
    if get_git_dirty():
        raise RuntimeError("GUARD REFUSAL: Working tree is dirty. Commit all changes before running sweep.")

    if args.smoke:
        logger.info(f"SMOKE MODE: running seeds [1, 2] on {args.generators}")
    elif args.confirmatory:
        if not hypothesis_v4_is_committed():
            raise RuntimeError("GUARD REFUSAL: HYPOTHESIS_v4.md is not committed to git.")
        logger.info(f"CONFIRMATORY MODE on {args.generators} (seeds {args.seed_start}..{args.seed_start + args.n_streams - 1})")
    else:
        raise ValueError("Must specify either --smoke or --confirmatory")

    for gen in args.generators:
        if args.smoke:
            gen_seeds = [1, 2]
        else:
            gen_seeds = list(range(args.seed_start, args.seed_start + args.n_streams))

            for s in gen_seeds:
                for spent_range in SPENT_RANGES:
                    if s in spent_range:
                        raise ValueError(f"GUARD REFUSAL: Seed {s} overlaps spent range {spent_range}!")
                if s < 7000:
                    raise ValueError(f"GUARD REFUSAL: Confirmatory run under Amendment A2 requires seeds >= 7000 (got {s})")

        process_generator(gen, gen_seeds, n_jobs=args.n_jobs)

    logger.info("Sweep completed successfully.")


if __name__ == "__main__":
    main()

