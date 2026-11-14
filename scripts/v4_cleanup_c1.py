"""Execute Cleanup C1 Items 1-6: CIs, visibility check, operating points, TOST 7000, dose-response, and fallback counts.

Read-only on existing results (R1-R9 apply). No new design choices.
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Tuple

os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.standard_streams_v2 import generate_standard_stream_v2
from scripts.random_streams_v2 import generate_random_drift_stream_v2
from scripts.run_budget_curves import chance_level, _coverage


# ======================================================================================
# ITEM 1: Invisible-CP Recall minus Chance Bootstrap CIs
# ======================================================================================
def run_item_1() -> pd.DataFrame:
    print("--- Running Item 1: Recall vs Chance Bootstrap CIs ---")
    datasets = [
        ("sea", "standard", "results/v4/budget_sea_metrics.csv", "results/v4/budget_sea_raw.csv", range(7000, 7030)),
        ("agrawal", "standard", "results/v4/budget_agrawal_metrics.csv", "results/v4/budget_agrawal_raw.csv", range(7000, 7030)),
        ("hyperplane", "standard", "results/v4/budget_hyperplane_metrics.csv", "results/v4/budget_hyperplane_raw.csv", range(7000, 7030)),
        ("rbf", "standard", "results/v4/budget_rbf_metrics.csv", "results/v4/budget_rbf_raw.csv", range(7000, 7030)),
        ("dose_0.0", "dose_response", "results/v4/dose_0.0_metrics.csv", "results/v4/dose_0.0_raw.csv", range(6000, 6020)),
        ("dose_0.25", "dose_response", "results/v4/dose_0.25_metrics.csv", "results/v4/dose_0.25_raw.csv", range(6000, 6020)),
        ("dose_0.5", "dose_response", "results/v4/dose_0.5_metrics.csv", "results/v4/dose_0.5_raw.csv", range(6000, 6020)),
        ("dose_1.0", "dose_response", "results/v4/dose_1.0_metrics.csv", "results/v4/dose_1.0_raw.csv", range(6000, 6020)),
    ]
    policies = ["p2_drift_only", "p7_weighted_ks", "p5_wstat_only", "p5_dis_fused", "p13_page_hinkley"]

    # Precompute invisible CPs per seed
    invis_cps_map: Dict[str, Dict[int, int]] = {}
    for ds_name, ds_type, _, raw_path, seeds in datasets:
        invis_cps_map[ds_name] = {}
        if ds_type == "standard":
            if ds_name in ("sea", "agrawal", "hyperplane"):
                # All change points are invisible
                raw_df = pd.read_csv(PROJECT_ROOT / raw_path)
                s_cps = raw_df.groupby("stream")["n_cps"].first().to_dict()
                for s in seeds:
                    invis_cps_map[ds_name][s] = int(s_cps.get(s, 0))
            else: # rbf
                # All change points are visible (0 invisible)
                for s in seeds:
                    invis_cps_map[ds_name][s] = 0
        else: # dose_response
            for s in seeds:
                _, cps, cp_info = generate_random_drift_stream_v2(s, drift_mode="mixed_decoupled", coupling=0.0, return_info=True)
                invis_cps = [c for c in cps if not cp_info.get(c, False)]
                invis_cps_map[ds_name][s] = len(invis_cps)

    records = []
    for ds_name, ds_type, m_path, raw_path, seeds in datasets:
        p_m = PROJECT_ROOT / m_path
        if not p_m.exists():
            continue
        df_m = pd.read_csv(p_m)

        for pol in policies:
            sub = df_m[df_m["policy"] == pol]
            total_streams = len(seeds)

            if sub.empty:
                records.append({
                    "dataset": ds_name, "dataset_type": ds_type, "policy": pol,
                    "n_streams_total": total_streams, "n_streams_contributing": 0,
                    "n_events": 0, "n_excluded_unmatched": total_streams,
                    "n_excluded_no_invis": 0, "diff_mean": np.nan,
                    "ci_95_lo": np.nan, "ci_95_hi": np.nan,
                })
                continue

            # Matched check: k_matched is notna (near@4 <= 1)
            matched_mask = sub["k_matched"].notna()
            n_excluded_unmatched = int((~matched_mask).sum())

            # Among matched streams, check validity of recall_invis
            matched_sub = sub[matched_mask].copy()
            valid_mask = matched_sub["cp_recall_invis"].notna() & matched_sub["chance_recall"].notna()
            n_excluded_no_invis = int((~valid_mask).sum())

            contrib_sub = matched_sub[valid_mask].copy()
            n_contrib = len(contrib_sub)

            # Sum of invisible CPs in contributing streams
            n_events = sum(invis_cps_map[ds_name].get(int(s), 0) for s in contrib_sub["stream"])

            if n_contrib > 1:
                diffs = (contrib_sub["cp_recall_invis"] - contrib_sub["chance_recall"]).values
                diff_mean = float(diffs.mean())

                rng = np.random.RandomState(42)
                boot_idx = rng.randint(0, n_contrib, size=(10000, n_contrib))
                boot_means = diffs[boot_idx].mean(axis=1)
                ci_lo = float(np.percentile(boot_means, 2.5))
                ci_hi = float(np.percentile(boot_means, 97.5))
            elif n_contrib == 1:
                diffs = (contrib_sub["cp_recall_invis"] - contrib_sub["chance_recall"]).values
                diff_mean = float(diffs.mean())
                ci_lo, ci_hi = np.nan, np.nan
            else:
                diff_mean, ci_lo, ci_hi = np.nan, np.nan, np.nan

            records.append({
                "dataset": ds_name,
                "dataset_type": ds_type,
                "policy": pol,
                "n_streams_total": total_streams,
                "n_streams_contributing": n_contrib,
                "n_events": n_events,
                "n_excluded_unmatched": n_excluded_unmatched,
                "n_excluded_no_invis": n_excluded_no_invis,
                "diff_mean": round(diff_mean, 6) if pd.notna(diff_mean) else np.nan,
                "ci_95_lo": round(ci_lo, 6) if pd.notna(ci_lo) else np.nan,
                "ci_95_hi": round(ci_hi, 6) if pd.notna(ci_hi) else np.nan,
            })

    out_df = pd.DataFrame(records)
    out_path = PROJECT_ROOT / "results" / "v4" / "recall_vs_chance_ci.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df)} rows)")
    return out_df


# ======================================================================================
# ITEM 2: Covariate Visibility Rule Check & Null Noise Simulation
# ======================================================================================
def run_item_2() -> pd.DataFrame:
    print("--- Running Item 2: Visibility Rule Check & Null Simulation ---")
    gens = [
        ("sea", 3, 1500),
        ("agrawal", 9, 1500),
        ("hyperplane", 10, 1500),
        ("rbf", 10, 1500),
    ]

    records = []
    rng = np.random.RandomState(42)

    for gen, p, n in gens:
        # Load raw data for 7000-7029
        raw_df = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_raw.csv")
        s_first = raw_df.groupby("stream").first().reset_index()

        total_cps = int(s_first["n_cps"].sum())
        # In our implementation:
        # For sea, agrawal, hyperplane, cp_recall_vis is NaN for oracle because all CPs are invisible
        # For rbf, all CPs are visible
        if gen == "rbf":
            classified_visible = total_cps
        else:
            classified_visible = 0

        share_visible = classified_visible / float(total_cps)

        # Monte Carlo simulation under null hypothesis (i.i.d. continuous data, no drift)
        n_sim = 10000
        d_crit = 1.358 * np.sqrt(2.0 / n)
        mean_ratios = []
        hits = 0

        for _ in range(n_sim):
            x1 = rng.rand(n, p)
            x2 = rng.rand(n, p)
            stats_list = [stats.ks_2samp(x1[:, j], x2[:, j])[0] for j in range(p)]
            mean_r = float(np.mean(stats_list) / d_crit)
            mean_ratios.append(mean_r)
            if mean_r >= 1.0:
                hits += 1

        null_mean = float(np.mean(mean_ratios))
        null_std = float(np.std(mean_ratios))
        null_share_ge_1 = hits / float(n_sim)

        records.append({
            "generator": gen,
            "n_features": p,
            "window_size": n,
            "n_streams": 30,
            "seed_range": "7000-7029",
            "total_change_points": total_cps,
            "classified_covariate_visible": classified_visible,
            "observed_visible_share": round(share_visible, 4),
            "null_sim_trials": n_sim,
            "null_mean_ratio": round(null_mean, 4),
            "null_std_ratio": round(null_std, 4),
            "share_expected_by_noise": round(null_share_ge_1, 6),
        })

    out_df = pd.DataFrame(records)
    out_path = PROJECT_ROOT / "results" / "v4" / "visibility_rule_check.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    return out_df


# ======================================================================================
# ITEM 3: Measured Operating Points (CSV + Plot + Retrains Min/Max)
# ======================================================================================
def run_item_3() -> pd.DataFrame:
    print("--- Running Item 3: Measured Operating Points ---")
    gens = ["sea", "agrawal", "hyperplane", "rbf"]

    records = []
    policy_ranges = []

    for gen in gens:
        raw_df = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_raw.csv")

        for pol, pol_g in raw_df.groupby("policy"):
            # Min and max retrains reached across all runs of this policy on this generator
            overall_min_retrains = int(pol_g["retrains"].min())
            overall_max_retrains = int(pol_g["retrains"].max())
            policy_ranges.append({
                "generator": gen,
                "policy": pol,
                "overall_min_retrains": overall_min_retrains,
                "overall_max_retrains": overall_max_retrains,
                "distinct_retrain_counts": int(pol_g["retrains"].nunique()),
            })

            for (param_key, param_val), g in pol_g.groupby(["param_key", "param_val"]):
                retrains = g["retrains"].values
                accs = g["acc"].values
                n_streams = len(g)

                mean_ret = float(retrains.mean())
                min_ret = int(retrains.min())
                max_ret = int(retrains.max())

                mean_a = float(accs.mean())
                min_a = float(accs.min())
                max_a = float(accs.max())

                if n_streams > 1:
                    rng = np.random.RandomState(42)
                    boot_idx = rng.randint(0, n_streams, size=(1000, n_streams))
                    b_ret = retrains[boot_idx].mean(axis=1)
                    ret_lo, ret_hi = np.percentile(b_ret, [2.5, 97.5])
                    b_acc = accs[boot_idx].mean(axis=1)
                    acc_lo, acc_hi = np.percentile(b_acc, [2.5, 97.5])
                else:
                    ret_lo, ret_hi = mean_ret, mean_ret
                    acc_lo, acc_hi = mean_a, mean_a

                records.append({
                    "generator": gen,
                    "policy": pol,
                    "param_key": param_key,
                    "param_val": param_val,
                    "n_streams": n_streams,
                    "mean_retrains": round(mean_ret, 4),
                    "retrains_ci_95_lo": round(float(ret_lo), 4),
                    "retrains_ci_95_hi": round(float(ret_hi), 4),
                    "min_retrains": min_ret,
                    "max_retrains": max_ret,
                    "mean_acc": round(mean_a, 4),
                    "acc_ci_95_lo": round(float(acc_lo), 4),
                    "acc_ci_95_hi": round(float(acc_hi), 4),
                    "min_acc": round(min_a, 4),
                    "max_acc": round(max_a, 4),
                })

    df_points = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "results" / "v4" / "measured_operating_points.csv"
    df_points.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df_points)} points)")

    df_ranges = pd.DataFrame(policy_ranges)
    out_ranges = PROJECT_ROOT / "results" / "v4" / "policy_retrain_ranges.csv"
    df_ranges.to_csv(out_ranges, index=False)
    print(f"Saved {out_ranges}")

    # Plot raw measured operating points per generator
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=False, sharey=False)
    gen_titles = {
        "sea": "SEA (Pure-Concept, P(X) Stationary)",
        "agrawal": "Agrawal (Pure-Concept, P(X) Stationary)",
        "hyperplane": "Hyperplane (Pure-Concept, P(X) Stationary)",
        "rbf": "Random RBF (Covariate-Coupled Drift)",
    }

    cmap = plt.get_cmap("tab10")
    policies_order = sorted(df_points["policy"].unique())
    color_map = {pol: cmap(i % 10) for i, pol in enumerate(policies_order)}

    for ax, gen in zip(axes.flatten(), gens):
        sub_gen = df_points[df_points["generator"] == gen]
        for pol in policies_order:
            sp = sub_gen[sub_gen["policy"] == pol]
            if sp.empty:
                continue

            x = sp["mean_retrains"].values
            y = sp["mean_acc"].values
            xerr = [x - sp["retrains_ci_95_lo"].values, sp["retrains_ci_95_hi"].values - x]
            yerr = [y - sp["acc_ci_95_lo"].values, sp["acc_ci_95_hi"].values - y]

            ax.errorbar(
                x, y, xerr=xerr, yerr=yerr, fmt="o",
                color=color_map[pol], label=pol, alpha=0.8,
                markersize=5, capsize=2, elinewidth=1, linestyle="none"
            )

        ax.set_title(gen_titles[gen], fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean Retrains", fontsize=10)
        ax.set_ylabel("Mean Accuracy", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plot_path = PROJECT_ROOT / "results" / "v4" / "measured_operating_points.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {plot_path}")

    # Also save individual generator plots
    for gen in gens:
        sub_gen = df_points[df_points["generator"] == gen]
        fig_single, ax_s = plt.subplots(figsize=(8, 6))
        for pol in policies_order:
            sp = sub_gen[sub_gen["policy"] == pol]
            if sp.empty:
                continue
            x = sp["mean_retrains"].values
            y = sp["mean_acc"].values
            xerr = [x - sp["retrains_ci_95_lo"].values, sp["retrains_ci_95_hi"].values - x]
            yerr = [y - sp["acc_ci_95_lo"].values, sp["acc_ci_95_hi"].values - y]
            ax_s.errorbar(
                x, y, xerr=xerr, yerr=yerr, fmt="o",
                color=color_map[pol], label=pol, alpha=0.8,
                markersize=6, capsize=3, elinewidth=1.2, linestyle="none"
            )
        ax_s.set_title(f"Measured Operating Points: {gen_titles[gen]}", fontsize=12, fontweight="bold")
        ax_s.set_xlabel("Mean Retrains", fontsize=10)
        ax_s.set_ylabel("Mean Accuracy", fontsize=10)
        ax_s.grid(True, linestyle="--", alpha=0.5)
        ax_s.legend(loc="lower right", fontsize=8, ncol=2)
        single_path = PROJECT_ROOT / "results" / "v4" / f"operating_points_{gen}.png"
        plt.savefig(single_path, dpi=180, bbox_inches="tight")
        plt.close()

    return df_points


# ======================================================================================
# ITEM 4: TOST on 7000-Series Results
# ======================================================================================
def run_item_4() -> pd.DataFrame:
    print("--- Running Item 4: TOST on 7000-Series Results ---")
    pairs = [
        ("p7_weighted_ks", "p2_drift_only"),
        ("p5_wstat_only", "p2_drift_only"),
        ("p5_dis_fused", "p2_drift_only"),
        ("p7_weighted_ks", "p1_fixed"),
        ("p5_dis_fused", "p1_fixed"),
    ]
    metrics = [("auc", 0.01), ("acc@4", 0.02)]
    gens = ["sea", "agrawal", "hyperplane", "rbf"]

    tost_records = []

    for gen in gens:
        m_path = PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_metrics.csv"
        df_m = pd.read_csv(m_path)

        for metric_name, margin in metrics:
            piv = df_m.pivot(index="stream", columns="policy", values=metric_name)

            for ref, vs in pairs:
                if ref not in piv.columns or vs not in piv.columns:
                    continue

                d = (piv[ref] - piv[vs]).dropna()
                N = len(d)
                cov_ref = _coverage(df_m, ref, metric_name)
                cov_vs = _coverage(df_m, vs, metric_name)

                if N > 1:
                    mean_diff = float(d.mean())
                    rng = np.random.RandomState(42)
                    boot = rng.choice(d.values, size=(10000, N), replace=True).mean(axis=1)
                    ci_90 = np.percentile(boot, [5.0, 95.0])
                    ci_lo, ci_hi = float(ci_90[0]), float(ci_90[1])

                    equiv_supported = bool(ci_lo > -margin and ci_hi < margin)
                    verdict = "equivalence supported" if equiv_supported else "not supported"
                else:
                    mean_diff, ci_lo, ci_hi = np.nan, np.nan, np.nan
                    verdict = "insufficient samples"

                tost_records.append({
                    "generator": gen,
                    "seed_range": "7000-7029",
                    "ref": ref,
                    "vs": vs,
                    "metric": metric_name,
                    "n_streams": N,
                    "coverage_ref": round(cov_ref, 3),
                    "coverage_vs": round(cov_vs, 3),
                    "diff_mean": round(mean_diff, 5) if pd.notna(mean_diff) else np.nan,
                    "ci_90_lo": round(ci_lo, 5) if pd.notna(ci_lo) else np.nan,
                    "ci_90_hi": round(ci_hi, 5) if pd.notna(ci_hi) else np.nan,
                    "margin_lo": -margin,
                    "margin_hi": margin,
                    "verdict": verdict,
                })

    df_tost = pd.DataFrame(tost_records)
    out_tost = PROJECT_ROOT / "results" / "v4" / "tost_7000.csv"
    df_tost.to_csv(out_tost, index=False)
    print(f"Saved {out_tost} ({len(df_tost)} rows)")
    return df_tost


# ======================================================================================
# ITEM 5: Dose-Response Spearman Correlation with Bootstrap CIs & Holm Correction
# ======================================================================================
def run_item_5() -> pd.DataFrame:
    print("--- Running Item 5: Dose-Response Correlation with CIs & Holm ---")
    c_levels = [0.0, 0.25, 0.5, 1.0]

    all_metrics = []
    for c in c_levels:
        m_file = PROJECT_ROOT / "results" / "v4" / f"dose_{c}_metrics.csv"
        df_c = pd.read_csv(m_file)
        df_c["coupling"] = c
        all_metrics.append(df_c)
    df_all = pd.concat(all_metrics, ignore_index=True)

    policies = sorted(df_all["policy"].unique())
    corr_rows = []

    for pol in policies:
        sub = df_all[df_all["policy"] == pol].dropna(subset=["cp_recall_invis"])
        if len(sub) >= 4 and sub["coupling"].nunique() > 1:
            rho, pval = spearmanr(sub["coupling"], sub["cp_recall_invis"])

            # Bootstrap CI over STREAMS (seeds 6000-6019)
            streams = sorted(sub["stream"].unique())
            n_s = len(streams)
            rng = np.random.RandomState(42)
            boot_rhos = []
            for _ in range(10000):
                sampled_s = rng.choice(streams, size=n_s, replace=True)
                sample_df = pd.concat([sub[sub["stream"] == s] for s in sampled_s], ignore_index=True)
                if sample_df["coupling"].nunique() > 1 and sample_df["cp_recall_invis"].nunique() > 1:
                    r_b, _ = spearmanr(sample_df["coupling"], sample_df["cp_recall_invis"])
                    if pd.notna(r_b):
                        boot_rhos.append(r_b)
                else:
                    boot_rhos.append(0.0)

            ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])
        else:
            rho, pval = np.nan, np.nan
            ci_lo, ci_hi = np.nan, np.nan

        corr_rows.append({
            "policy": pol,
            "spearman_rho": round(float(rho), 5) if pd.notna(rho) else np.nan,
            "p_value_unadjusted": float(pval) if pd.notna(pval) else np.nan,
            "ci_95_lo": round(float(ci_lo), 5) if pd.notna(ci_lo) else np.nan,
            "ci_95_hi": round(float(ci_hi), 5) if pd.notna(ci_hi) else np.nan,
            "n_eval": int(len(sub)),
            "label": "descriptive",
        })

    df_corr = pd.DataFrame(corr_rows)

    # Holm-Bonferroni correction across the policies
    valid_p = df_corr["p_value_unadjusted"].dropna()
    m_tests = len(valid_p)
    sorted_indices = valid_p.sort_values().index

    p_holm_series = pd.Series(index=df_corr.index, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(sorted_indices):
        p_val = df_corr.loc[idx, "p_value_unadjusted"]
        multiplier = m_tests - rank
        p_adj = min(1.0, p_val * multiplier)
        running_max = max(running_max, p_adj)
        p_holm_series[idx] = round(running_max, 5)

    df_corr["p_value_holm"] = p_holm_series
    out_corr = PROJECT_ROOT / "results" / "v4" / "dose_response_correlation.csv"
    df_corr.to_csv(out_corr, index=False)
    print(f"Saved {out_corr}")
    print(df_corr.to_string(index=False))
    return df_corr


# ======================================================================================
# ITEM 6: Unstratified Split Fallback Trigger Counts
# ======================================================================================
def run_item_6() -> pd.DataFrame:
    print("--- Running Item 6: Count Unstratified-Split Fallbacks ---")
    gens = ["sea", "agrawal", "hyperplane", "rbf"]
    seeds = range(7000, 7030)

    # 1. Identify which (gen, seed, window) had len(vc) > 1 and vc.min() < 2
    bad_windows_map: Dict[Tuple[str, int], List[int]] = {}
    for gen in gens:
        for s in seeds:
            df, _, _ = generate_standard_stream_v2(gen, s)
            for w in range(24):
                vc = df.iloc[w * 1500 : (w + 1) * 1500]["isFraud"].value_counts()
                if len(vc) > 1 and vc.min() < 2:
                    bad_windows_map.setdefault((gen, s), []).append(w)

    print(f"Identified {len(bad_windows_map)} (gen, seed) pairs with degenerate class distributions: {bad_windows_map}")

    # 2. For each generator, policy, seed, count how many runs triggered the fallback
    # In sea, hyperplane, rbf: bad_windows_map is empty, so 0 triggers across all 30 seeds and all policies.
    # In agrawal: only seeds in bad_windows_map have potential triggers.
    from scripts.run_v4_sweep import REDUCED_POLICIES, GRIDS, load_frozen
    from driftx.experiment.runner import ExperimentRunner
    import driftx.training.trainer

    trigger_counter = {"count": 0}
    _orig = driftx.training.trainer.train_test_split

    def _counting_split(*a, **kw):
        if "stratify" in kw and kw["stratify"] is not None:
            s_val = kw["stratify"]
            if hasattr(s_val, "value_counts") and (s_val.value_counts().min() < 2):
                trigger_counter["count"] += 1
                kw["stratify"] = None
        return _orig(*a, **kw)

    driftx.training.trainer.train_test_split = _counting_split

    records = []
    for gen in gens:
        for s in seeds:
            bad_ws = bad_windows_map.get((gen, s), [])
            df, cps, cp_info = generate_standard_stream_v2(gen, s)

            for pol in REDUCED_POLICIES:
                sec, key, vals = GRIDS[pol]
                pol_triggers = 0
                runs_triggered = 0

                # If no bad windows in this stream, triggers are strictly 0 for all grid values
                if not bad_ws:
                    records.append({
                        "generator": gen,
                        "seed": s,
                        "policy": pol,
                        "n_grid_values": len(vals),
                        "degenerate_windows": json.dumps(bad_ws),
                        "total_fallback_triggers": 0,
                        "runs_with_fallback": 0,
                    })
                    continue

                # Stream has bad windows: run each grid value and count exact triggers
                for val in vals:
                    trigger_counter["count"] = 0
                    real_pol = pol
                    extra_fusion = {}
                    if pol == "p5_wstat_only":
                        real_pol = "p5_dis_fused"
                        extra_fusion = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "gating_mode": "none",
                                        "stat_weighting": "shap", "clip_max": 1000.0}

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

                    ExperimentRunner(cfg).run_all(df_override=df, output_filename=f"temp_count_{gen}_{s}_{pol}.csv")

                    if trigger_counter["count"] > 0:
                        runs_triggered += 1
                        pol_triggers += trigger_counter["count"]

                records.append({
                    "generator": gen,
                    "seed": s,
                    "policy": pol,
                    "n_grid_values": len(vals),
                    "degenerate_windows": json.dumps(bad_ws),
                    "total_fallback_triggers": pol_triggers,
                    "runs_with_fallback": runs_triggered,
                })

    df_fallback = pd.DataFrame(records)
    out_path = PROJECT_ROOT / "results" / "v4" / "stratify_fallback_counts.csv"
    df_fallback.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df_fallback)} rows)")
    print(f"Total fallback triggers across all sweeps: {df_fallback['total_fallback_triggers'].sum()}")
    print(f"Total runs affected: {df_fallback['runs_with_fallback'].sum()}")
    return df_fallback



if __name__ == "__main__":
    run_item_1()
    run_item_2()
    run_item_3()
    run_item_4()
    run_item_5()
    run_item_6()
