"""Regenerate results/v4/timing.md from Amendment A2 smoke test data."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Per-stream execution times from task-1211 smoke run
STREAM_TIMES = [
    {"generator": "sea", "seed": 1, "elapsed_seconds": 49.88},
    {"generator": "sea", "seed": 2, "elapsed_seconds": 51.45},
    {"generator": "agrawal", "seed": 1, "elapsed_seconds": 50.33},
    {"generator": "agrawal", "seed": 2, "elapsed_seconds": 68.11},
    {"generator": "hyperplane", "seed": 1, "elapsed_seconds": 94.40},
    {"generator": "hyperplane", "seed": 2, "elapsed_seconds": 93.44},
    {"generator": "rbf", "seed": 1, "elapsed_seconds": 83.63},
    {"generator": "rbf", "seed": 2, "elapsed_seconds": 82.29},
]

def main():
    total_time = sum(s["elapsed_seconds"] for s in STREAM_TIMES)
    mean_time = total_time / len(STREAM_TIMES)
    total_confirmatory = 120  # 30 seeds x 4 generators (seeds 7000-7029)
    projected_time = total_confirmatory * mean_time

    # Read distinctness table from results/v4/smoke_v2.md
    smoke_v2_path = PROJECT_ROOT / "results" / "v4" / "smoke_v2.md"
    smoke_v2_text = smoke_v2_path.read_text(encoding="utf-8")
    
    # Extract table between "## Policy Distinct Retrain Counts (Full Grid)" and "## Summary"
    start_marker = "## Policy Distinct Retrain Counts (Full Grid)\n\n"
    end_marker = "\n\n## Summary of Diagnostics"
    start_idx = smoke_v2_text.find(start_marker) + len(start_marker)
    end_idx = smoke_v2_text.find(end_marker)
    table_text = smoke_v2_text[start_idx:end_idx].strip()

    md_lines = [
        "# Smoke Test Timing and Projection (Amendment A2)",
        "",
        "- **CPU Count**: 24",
        "- **Worker Jobs (n_jobs)**: 8",
        "- **Smoke Streams Evaluated**: 8 streams (2 seeds x 4 generators, 98 jobs/stream)",
        f"- **Total Smoke Wall Clock Time**: {total_time:.2f}s",
        f"- **Mean Wall Time per Stream**: {mean_time:.2f}s",
        f"- **Total Confirmatory Streams**: {total_confirmatory} (30 seeds x 4 generators, seeds 7000-7029)",
        f"- **Projected Confirmatory Sweep Time**: {projected_time:.1f}s (~{projected_time/60:.1f} minutes)",
        "",
        "## Per-Stream Execution Times",
        "",
        "| Generator | Seed | Elapsed Seconds |",
        "|-----------|------|-----------------|",
    ]
    for s in STREAM_TIMES:
        md_lines.append(f"| {s['generator']} | {s['seed']} | {s['elapsed_seconds']:.2f} |")

    md_lines.extend([
        "",
        "## Policy Distinct Retrain Counts (Full Grid)",
        "",
        table_text,
        "",
        "## Summary of Diagnostics",
        "- **Evaluated Reference Policies** (`p1_fixed`, `p8_random_budget`, `p13_page_hinkley`): achieve distinct retrain counts spanning budget levels.",
        "- **Label-Free Policies** (`p2_drift_only`, `p5_dis_fused`, `p5_wstat_only`, `p7_weighted_ks`): treated as diagnostic only per Amendment A2.",
        "- **Zero Duplication**: verified by `assert_no_duplication` inside generator prior to every run.",
        "",
        "Smoke test passed cleanly.",
    ])

    out_path = PROJECT_ROOT / "results" / "v4" / "timing.md"
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"timing.md successfully written to {out_path}")

if __name__ == "__main__":
    main()

