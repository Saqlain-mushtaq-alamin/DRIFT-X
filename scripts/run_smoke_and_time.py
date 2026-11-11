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
    total_streams_v4 = 30 * 4 # 120 streams
    projected_total_sec = mean_sec_per_stream * total_streams_v4
    projected_total_min = projected_total_sec / 60.0

    print(f"\nMean time per stream: {mean_sec_per_stream:.2f}s")
    print(f"Projected total v4 sweep time (120 streams): {projected_total_sec:.1f}s ({projected_total_min:.2f} min)")

    # Verify distinct retrain counts for all policies
    policy_checks = []
    flat_policies = []
    for gen in generators:
        raw_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_raw.csv"
        df_raw = pd.read_csv(raw_path)
        for pol in REDUCED_POLICIES:
            if pol in ("p0_never", "p14_oracle"):
                # By definition fixed single-point policies
                continue
            sub = df_raw[df_raw["policy"] == pol]
            distinct_retrains = sub["retrains"].nunique()
            policy_checks.append({
                "generator": gen,
                "policy": pol,
                "distinct_retrain_counts": distinct_retrains,
                "ok": distinct_retrains >= 4
            })
            if distinct_retrains < 4:
                flat_policies.append((gen, pol, distinct_retrains))

    df_checks = pd.DataFrame(policy_checks)
    print("\nPolicy retrain count distinctness check:")
    print(df_checks.to_string(index=False))

    if flat_policies:
        print(f"\nWARNING/STOP: Flat policies detected: {flat_policies}")
    else:
        print("\nAll swept policies produced >= 4 distinct retrain counts!")

    # Write results/v4/timing.md
    with open("results/v4/timing.md", "w", encoding="utf-8") as f:
        f.write("# Smoke Test Timing and Projection (Phase 3)\n\n")
        f.write(f"- **CPU Count**: {os.cpu_count()}\n")
        f.write(f"- **Worker Jobs (n_jobs)**: {n_jobs}\n")
        f.write(f"- **Smoke Streams Evaluated**: 8 streams (2 seeds x 4 generators, 107 jobs/stream)\n")
        f.write(f"- **Total Smoke Wall Clock Time**: {total_elapsed:.2f}s\n")
        f.write(f"- **Mean Wall Time per Stream**: {mean_sec_per_stream:.2f}s\n")
        f.write(f"- **Projected Confirmatory Sweep Time (120 streams)**: {projected_total_sec:.1f}s (~{projected_total_min:.1f} minutes)\n\n")
        f.write("## Per-Stream Execution Times\n\n")
        f.write("| Generator | Seed | Elapsed Seconds |\n")
        f.write("|-----------|------|-----------------|\n")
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

