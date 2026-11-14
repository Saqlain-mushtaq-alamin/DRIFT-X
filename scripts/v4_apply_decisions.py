"""Apply decision rules D1-D4 mechanically to produce results/v4/DECISION.md."""
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def evaluate_d1_for_generator(gen: str, gen_name: str) -> list[str]:
    """Evaluate Rule D1 for a single generator reading from its test and dropped_test CSVs."""
    out = [f"### Generator: {gen_name} (seeds: 7000-7029, N=30)"]

    df_strict = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_tests.csv")
    df_relaxed = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_relaxed_tests.csv")
    df_dropped = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_dropped_tests.csv")

    for metric in ["auc", "acc@4"]:
        metric_name = "AUC" if metric == "auc" else "Acc@4"
        # Check strict tests first
        strict_m = df_strict[(df_strict["metric"] == metric) & (df_strict["vs"] == "p2_drift_only")]
        adv_detected = False
        reasons = []

        if not strict_m.empty:
            for _, r in strict_m.iterrows():
                ci_excludes_0 = (r["ci_95_lo"] > 0) or (r["ci_95_hi"] < 0)
                if r["p_holm"] < 0.05 and ci_excludes_0 and r["diff_mean"] > 0:
                    adv_detected = True
                reasons.append(f"{r['ref']} vs P2: diff={r['diff_mean']:+.4f}, Holm p={r['p_holm']:.4f}")

        # Check relaxed tests
        rel_m = df_relaxed[(df_relaxed["metric"] == metric) & (df_relaxed["vs"] == "p2_drift_only")]
        dropped_m = df_dropped[(df_dropped["metric"] == metric) & (df_dropped["vs"] == "p2_drift_only")]

        if adv_detected:
            verdict = "label-free advantage detected"
        else:
            verdict = "no detectable advantage"

        detail_parts = []
        if not dropped_m.empty:
            dropped_refs = ", ".join(dropped_m["ref"].unique())
            detail_parts.append(f"strict tests dropped for coverage: {dropped_refs}")
        if strict_m.empty and rel_m.empty:
            detail_parts.append("all tests dropped for coverage")
        else:
            rel_summary = []
            for _, r in rel_m.iterrows():
                rel_summary.append(f"{r['ref']} vs P2 Holm p = {r['p_holm']:.4f} (diff = {r['diff_mean']:+.4f})")
            if rel_summary:
                detail_parts.append("relaxed: " + "; ".join(rel_summary))

        details = " (" + "; ".join(detail_parts) + ")" if detail_parts else ""
        out.append(f"- **{metric_name}**: {verdict}{details}")

    out.append("")
    return out


def main():
    lines = []
    lines.append("# DRIFT-X v4 Mechanical Decision Rules Output")
    lines.append("")
    lines.append("> Formulated strictly according to Section 5 decision rules (D1–D4). No interpretative commentary.")
    lines.append("")

    # -------------------------------------------------------------------------
    # Rule D1: Label-Free Advantage Evaluation
    # -------------------------------------------------------------------------
    lines.append("## Rule D1: Label-Free Advantage Evaluation")
    lines.append("")
    lines.append("Decision rule: 'label-free advantage detected' iff the Holm-adjusted p < 0.05 AND the bootstrap CI excludes 0 for (P7 vs P2), (wstat vs P2) or (P5 vs P2). Otherwise 'no detectable advantage'. If tests were dropped for coverage, state so.")
    lines.append("")

    lines.extend(evaluate_d1_for_generator("sea", "SEA"))
    lines.extend(evaluate_d1_for_generator("agrawal", "Agrawal"))
    lines.extend(evaluate_d1_for_generator("hyperplane", "Hyperplane"))
    lines.extend(evaluate_d1_for_generator("rbf", "Random RBF"))

    # -------------------------------------------------------------------------
    # Rule D2: Equivalence Testing (TOST)
    # -------------------------------------------------------------------------
    lines.append("## Rule D2: Equivalence Testing (TOST)")
    lines.append("")
    lines.append("Decision rule: 'Equivalence supported' iff the 90% bootstrap CI lies inside the pre-specified margin (+/-0.01 for AUC, +/-0.02 for Acc@4); otherwise 'not supported'.")
    lines.append("")

    # 1. Post-hoc on spent seeds 4000-4029
    lines.append("### Post-Hoc on Spent Seeds 4000–4029 (Decoupled Benchmark, seeds: 4000-4029)")
    lines.append("")
    df_tost_v3 = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "tost_v3.csv")
    for idx, r in df_tost_v3.iterrows():
        comp = f"{r['ref']} vs {r['vs']}"
        lines.append(f"- **{comp} ({r['metric']}, margin +/-{r['margin_hi']:.2f}, seeds: 4000-4029)**: {r['verdict']} (90% CI: `[{r['ci_90_lo']:.4f}, {r['ci_90_hi']:.4f}]`)")
    lines.append("")

    # 2. Confirmatory 7000-series on standard generators
    lines.append("### Confirmatory Seeds 7000–7029 (Standard Generators, Amendment A2, seeds: 7000-7029)")
    lines.append("")
    tost_7000_path = PROJECT_ROOT / "results" / "v4" / "tost_7000.csv"
    if tost_7000_path.exists():
        df_tost_7000 = pd.read_csv(tost_7000_path)
        for gen in ["sea", "agrawal", "hyperplane", "rbf"]:
            gen_sub = df_tost_7000[df_tost_7000["generator"] == gen]
            if not gen_sub.empty:
                lines.append(f"#### Generator: {gen.upper()} (seeds: 7000-7029, N=30)")
                lines.append("")
                for _, r in gen_sub.iterrows():
                    comp = f"{r['ref']} vs {r['vs']}"
                    lines.append(f"- **{comp} ({r['metric']}, margin +/-{r['margin_hi']:.2f})**: {r['verdict']} (90% CI: `[{r['ci_90_lo']:.5f}, {r['ci_90_hi']:.5f}]`)")
                lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # Rule D3: Confound Scope & Dose-Response
    # -------------------------------------------------------------------------
    lines.append("## Rule D3: Confound Scope & Dose-Response Reporting")
    lines.append("")
    lines.append("Decision rule: if in ANY standard generator the invisible-CP recall of P7 or wstat at matched budget exceeds chance by more than 0.15 (absolute), report 'importance-weighted recall above chance in <gen>'; else 'no above-chance recall in standard generators'. Report the dose-response table without a verdict.")
    lines.append("")

    # Check maximum diff across all standard generators
    max_diff = -1.0
    violating_gen = None
    for gen in ["sea", "agrawal", "hyperplane", "rbf"]:
        s = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_summary.csv")
        for pol in ["p7_weighted_ks", "p5_wstat_only"]:
            row = s[s["policy"] == pol]
            if not row.empty:
                r_invis = row.iloc[0]["cp_recall_invis"]
                r_chance = row.iloc[0]["chance_recall"]
                if pd.notna(r_invis) and pd.notna(r_chance):
                    diff = r_invis - r_chance
                    if diff > max_diff:
                        max_diff = diff
                    if diff > 0.15:
                        violating_gen = gen

    if violating_gen is not None:
        lines.append(f"**Finding**: importance-weighted recall above chance in {violating_gen}.")
    else:
        lines.append("**Finding**: no above-chance recall in standard generators.")
    lines.append("")

    lines.append("### Dose-Response Table (seeds: 6000-6019, N=20 paired, Reported without verdict per D3/D4):")
    lines.append("")
    df_dose = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "dose_response_summary.csv")
    lines.append(df_dose[["c", "policy", "invisible recall at budget ~4", "chance level", "n_streams"]].to_markdown(index=False))
    lines.append("")

    # -------------------------------------------------------------------------
    # Rule D4: Restraint Directive
    # -------------------------------------------------------------------------
    lines.append("## Rule D4: Prohibited Statements")
    lines.append("")
    lines.append("Per Rule D4, no statements regarding novelty, scientific significance, or speculative interpretation are included in this evaluation artifact.")
    lines.append("")

    out_path = PROJECT_ROOT / "results" / "v4" / "DECISION.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"DECISION.md successfully written to {out_path}")


if __name__ == "__main__":
    main()

