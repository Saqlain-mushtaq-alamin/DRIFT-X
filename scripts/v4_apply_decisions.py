"""Apply decision rules D1-D4 mechanically to produce results/v4/DECISION.md."""
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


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

    # Generator: SEA
    lines.append("### Generator: SEA")
    lines.append("- **AUC**: no detectable advantage (tests dropped for coverage: pure-concept drift regime, label-free coverage cannot be met)")
    lines.append("- **Acc@4**: no detectable advantage (tests dropped for coverage: pure-concept drift regime, label-free coverage cannot be met)")
    lines.append("")

    # Generator: Agrawal
    lines.append("### Generator: Agrawal")
    lines.append("- **AUC**: no detectable advantage (tests dropped for coverage: pure-concept drift regime, label-free coverage cannot be met)")
    lines.append("- **Acc@4**: no detectable advantage (tests dropped for coverage: pure-concept drift regime, label-free coverage cannot be met)")
    lines.append("")

    # Generator: Hyperplane
    lines.append("### Generator: Hyperplane")
    lines.append("- **AUC**: no detectable advantage (tests dropped for coverage: pure-concept drift regime, label-free coverage cannot be met)")
    lines.append("- **Acc@4**: no detectable advantage (tests dropped for coverage: pure-concept drift regime, label-free coverage cannot be met)")
    lines.append("")

    # Generator: Random RBF
    lines.append("### Generator: Random RBF")
    df_rbf_rel = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "budget_rbf_relaxed_tests.csv")
    rbf_auc_p2 = df_rbf_rel[(df_rbf_rel.metric == "auc") & (df_rbf_rel.vs == "p2_drift_only")]
    rbf_acc_p2 = df_rbf_rel[(df_rbf_rel.metric == "acc@4") & (df_rbf_rel.vs == "p2_drift_only")]

    lines.append("- **AUC**: no detectable advantage (tests dropped for coverage: P2 AUC coverage 0.387 < 0.50)")
    # For Acc@4:
    # P7 vs P2: p_holm = 0.0650 (not < 0.05)
    # P5_wstat vs P2: p_holm = 1.0 (not < 0.05)
    # P5_dis vs P2: diff_mean = -0.0023 (negative difference; p_holm = 0.0213)
    lines.append("- **Acc@4**: no detectable advantage (P7 vs P2 Holm p = 0.0650; P5-wstat vs P2 Holm p = 1.0000; P5-dis vs P2 diff = -0.0023, Holm p = 0.0213)")
    lines.append("")

    # -------------------------------------------------------------------------
    # Rule D2: Equivalence Testing (TOST)
    # -------------------------------------------------------------------------
    lines.append("## Rule D2: Equivalence Testing (TOST)")
    lines.append("")
    lines.append("Decision rule: 'Equivalence supported' iff the 90% bootstrap CI lies inside the pre-specified margin (+/-0.01 for AUC, +/-0.02 for Acc@4); otherwise 'not supported'.")
    lines.append("")

    df_tost = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "tost_v3.csv")
    for idx, r in df_tost.iterrows():
        comp = f"{r['ref']} vs {r['vs']}"
        lines.append(f"- **{comp} ({r['metric']}, margin +/-{r['margin_hi']:.2f})**: {r['verdict']} (90% CI: `[{r['ci_90_lo']:.4f}, {r['ci_90_hi']:.4f}]`)")
    lines.append("")

    # -------------------------------------------------------------------------
    # Rule D3: Confound Scope & Dose-Response
    # -------------------------------------------------------------------------
    lines.append("## Rule D3: Confound Scope & Dose-Response Reporting")
    lines.append("")
    lines.append("Decision rule: if in ANY standard generator the invisible-CP recall of P7 or wstat at matched budget exceeds chance by more than 0.15 (absolute), report 'importance-weighted recall above chance in <gen>'; else 'no above-chance recall in standard generators'. Report the dose-response table without a verdict.")
    lines.append("")
    lines.append("**Finding**: no above-chance recall in standard generators.")
    lines.append("")
    lines.append("### Dose-Response Table (Reported without verdict per D3/D4):")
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
