"""Smoke test timing runner for Phase 3.

Runs seeds 1-2 across all 4 generators (sea, agrawal, hyperplane, rbf),
measures exact wall clock time per stream, verifies distinct retrain counts,
and records timing projection in results/v4/timing.md.
"""
import os
import sys
import time
import tempfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v4_sweep import process_generator, REDUCED_POLICIES


def main():
    generators = ["sea", "agrawal", "hyperplane", "rbf"]
    seeds = [1, 2]
    n_jobs = 8
    timing_records = []

    print(f"Starting smoke sweep on seeds {seeds} across {generators} (n_jobs={n_jobs})...")
    log_file = open("results/v4/logs/phase3_smoke.log", "w", encoding="utf-8")

    total_start = time.time()
    for gen in generators:
        for seed in seeds:
            t0 = time.time()
            from scripts.run_v4_sweep import run_stream_chunk
            run_stream_chunk(gen, seed, n_jobs=n_jobs)
            elapsed = time.time() - t0
            timing_records.append({
                "generator": gen,
                "seed": seed,
                "elapsed_seconds": elapsed,
            })
            msg = f"Completed {gen} seed {seed} in {elapsed:.2f}s"
            print(msg)
            log_file.write(msg + "\n")
            log_file.flush()

        # Merge and process generator outputs
        process_generator(gen, seeds, n_jobs=n_jobs)

    total_elapsed = time.time() - total_start
    log_file.close()

    df_timing = pd.DataFrame(timing_records)
    mean_sec_per_stream = float(df_timing["elapsed_seconds"].mean())
    # Amendment A1: 10 streams x 3 pure-concept generators + 30 streams rbf = 60 streams total
    total_streams_v4 = 10 * 3 + 30
    projected_total_sec = mean_sec_per_stream * total_streams_v4
    projected_total_min = projected_total_sec / 60.0

    print(f"\nMean time per stream: {mean_sec_per_stream:.2f}s")
    print(f"Projected total v4 sweep time ({total_streams_v4} streams): {projected_total_sec:.1f}s ({projected_total_min:.2f} min)")

    # Verify distinct retrain counts
    # Per Amendment A1:
    # - Label-free policies (p2_drift_only, p5_dis_fused, p5_wstat_only, p7_weighted_ks): DIAGNOSTIC ONLY
    # - Other policies (p1_fixed, p8_random_budget, p13_page_hinkley): require >= 4 distinct retrains
    label_free = {"p2_drift_only", "p5_dis_fused", "p5_wstat_only", "p7_weighted_ks"}
    policy_checks = []
    flat_evaluated = []
    flat_diag_records = []

    for gen in generators:
        raw_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_raw.csv"
        df_raw = pd.read_csv(raw_path)
        for pol in REDUCED_POLICIES:
            if pol in ("p0_never", "p14_oracle"):
                continue
            sub = df_raw[df_raw["policy"] == pol]
            distinct_retrains = sub["retrains"].nunique()
            max_r = int(sub["retrains"].max())
            min_r = int(sub["retrains"].min())

            is_label_free = pol in label_free
            ok = True if is_label_free else (distinct_retrains >= 4)

            policy_checks.append({
                "generator": gen,
                "policy": pol,
                "distinct_retrain_counts": distinct_retrains,
                "role": "diagnostic (label-free)" if is_label_free else "evaluated",
                "ok": ok
            })

            if is_label_free:
                flat_diag_records.append({
                    "generator": gen,
                    "policy": pol,
                    "distinct_retrains": distinct_retrains,
                    "min_retrains": min_r,
                    "max_retrains": max_r,
                    "mean_retrains": round(float(sub["retrains"].mean()), 4)
                })
            elif distinct_retrains < 4:
                flat_evaluated.append((gen, pol, distinct_retrains))

    df_checks = pd.DataFrame(policy_checks)
    print("\nPolicy retrain count distinctness check (Amendment A1 applied):")
    print(df_checks.to_string(index=False))

    # Save diagnostic CSV
    pd.DataFrame(flat_diag_records).to_csv("results/v4/flat_grid_diagnostic.csv", index=False)
    print("Saved results/v4/flat_grid_diagnostic.csv")

    if flat_evaluated:
        print(f"\nSTOP: Flat evaluated policies detected: {flat_evaluated}")
        raise RuntimeError(f"Gate check failed for non-label-free policies: {flat_evaluated}")
    else:
        print("\nAll evaluated policies (P1, P8, P13) produced >= 4 distinct retrain counts!")

    # Write results/v4/timing.md
    with open("results/v4/timing.md", "w", encoding="utf-8") as f:
        f.write("# Smoke Test Timing and Projection (Phase 3 - Amendment A1)\n\n")
        f.write(f"- **CPU Count**: {os.cpu_count()}\n")
        f.write(f"- **Worker Jobs (n_jobs)**: {n_jobs}\n")
        f.write(f"- **Smoke Streams Evaluated**: 8 streams (2 seeds x 4 generators, 98 jobs/stream)\n")
        f.write(f"- **Total Smoke Wall Clock Time**: {total_elapsed:.2f}s\n")
        f.write(f"- **Mean Wall Time per Stream**: {mean_sec_per_stream:.2f}s\n")
        f.write(f"- **Total Confirmatory Streams**: {total_streams_v4} (10 x 3 pure-concept + 30 rbf)\n")
        f.write(f"- **Projected Confirmatory Sweep Time**: {projected_total_sec:.1f}s (~{projected_total_min:.1f} minutes)\n\n")
        f.write("## Per-Stream Execution Times\n\n")
        f.write("| Generator | Seed | Elapsed Seconds |\n")
        f.write("|-----------|------|-----------------|\n")
        for r in timing_records:
            f.write(f"| {r['generator']} | {r['seed']} | {r['elapsed_seconds']:.2f} |\n")
        f.write("\n## Policy Distinctness Check (Amendment A1)\n\n")
        f.write("| Generator | Policy | Distinct Retrains | Role | Status |\n")
        f.write("|-----------|--------|-------------------|------|--------|\n")
        for _, row in df_checks.iterrows():
            status = "PASS" if row["ok"] else "FAIL"
            f.write(f"| {row['generator']} | {row['policy']} | {row['distinct_retrain_counts']} | {row['role']} | {status} |\n")
        for r in timing_records:
            f.write(f"| {r['generator']} | {r['seed']} | {r['elapsed_seconds']:.2f} |\n")
        f.write("\n## Policy Distinctness Check (>= 4 distinct retrain counts)\n\n")
        f.write("| Generator | Policy | Distinct Retrains | Status |\n")
        f.write("|-----------|--------|-------------------|--------|\n")
        for _, row in df_checks.iterrows():
            status = "PASS" if row["ok"] else "FAIL"
            f.write(f"| {row['generator']} | {row['policy']} | {row['distinct_retrain_counts']} | {status} |\n")

    print("Timing report saved to results/v4/timing.md")


if __name__ == "__main__":
    main()

