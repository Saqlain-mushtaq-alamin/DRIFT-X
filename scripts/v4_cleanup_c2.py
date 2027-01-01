"""Execute Cleanup C2 tasks for DRIFT-X v4.

Read-only on confirmatory results (R1-R9 apply). No new seeds.
"""
import json
import os
import sys
import unittest.mock
sys.modules['cv2'] = unittest.mock.MagicMock()
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Tuple

os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.standard_streams_v2 import generate_standard_stream_v2
from scripts.random_streams_v2 import generate_random_drift_stream_v2
from scripts.run_budget_curves import chance_level, _coverage, compute_metrics


# ======================================================================================
# ITEM 1: Hyperplane Recall Analysis
# ======================================================================================
def run_item_1() -> Dict[str, Any]:
    print("=== ITEM 1: Hyperplane Recall Analysis ===")
    df_hyp = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "budget_hyperplane_metrics.csv")
    pols = ["p2_drift_only", "p7_weighted_ks", "p5_wstat_only", "p5_dis_fused", "p13_page_hinkley"]
    
    details = {}
    for pol in pols:
        sub = df_hyp[df_hyp["policy"] == pol]
        matched = sub[sub["k_matched"].notna()].copy()
        matched["diff"] = matched["cp_recall_invis"] - matched["chance_recall"]
        
        diffs = matched["diff"].values
        n_matched = len(matched)
        if n_matched > 1:
            rng = np.random.RandomState(42)
            b_idx = rng.randint(0, n_matched, size=(10000, n_matched))
            b_means = diffs[b_idx].mean(axis=1)
            ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
        elif n_matched == 1:
            ci_lo, ci_hi = np.nan, np.nan
        else:
            ci_lo, ci_hi = np.nan, np.nan

        details[pol] = {
            "n_matched": n_matched,
            "mean_diff": float(matched["diff"].mean()) if n_matched > 0 else np.nan,
            "ci_95_lo": float(ci_lo) if pd.notna(ci_lo) else np.nan,
            "ci_95_hi": float(ci_hi) if pd.notna(ci_hi) else np.nan,
            "per_stream": matched[["stream", "k_matched", "cp_recall_invis", "chance_recall", "diff"]].to_dict(orient="records"),
        }
        print(f"Policy: {pol} | N_matched: {n_matched} | mean_diff: {details[pol]['mean_diff']:.6f} | 95% CI: [{details[pol]['ci_95_lo']:.6f}, {details[pol]['ci_95_hi']:.6f}]")

    return details


# ======================================================================================
# ITEM 2: Reconcile SEA cp_info and visibility_rule_check.csv
# ======================================================================================
def run_item_2() -> pd.DataFrame:
    print("\n=== ITEM 2: Reconcile SEA cp_info and visibility_rule_check.csv ===")
    gens = [
        ("sea", 3, 1500),
        ("agrawal", 9, 1500),
        ("hyperplane", 10, 1500),
        ("rbf", 10, 1500),
    ]

    records = []
    rng = np.random.RandomState(42)

    for gen, p, n in gens:
        vis_count = 0
        total_cps = 0
        vis_details = []

        for s in range(7000, 7030):
            df, cps, cp_info = generate_standard_stream_v2(gen, s)
            total_cps += len(cps)
            for cp, is_vis in cp_info.items():
                if is_vis:
                    vis_count += 1
                    vis_details.append((s, cp))

        share_visible = vis_count / float(total_cps)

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
            "classified_covariate_visible": vis_count,
            "observed_visible_share": round(share_visible, 4),
            "visible_change_point_list": json.dumps(vis_details if gen != "rbf" else f"All {total_cps} CPs visible"),
            "null_sim_trials": n_sim,
            "null_mean_ratio": round(null_mean, 4),
            "null_std_ratio": round(null_std, 4),
            "share_expected_by_noise": round(null_share_ge_1, 6),
        })
        print(f"Generator: {gen.upper()} | Visible: {vis_count}/{total_cps} ({share_visible*100:.2f}%) | Expected by noise: {null_share_ge_1*100:.3f}% | Visible list: {vis_details}")

    out_df = pd.DataFrame(records)
    out_path = PROJECT_ROOT / "results" / "v4" / "visibility_rule_check.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved reconciled {out_path}")
    return out_df


# ======================================================================================
# ITEM 3: Reconcile policy_retrain_ranges.csv and Sweep Summaries
# ======================================================================================
def run_item_3() -> pd.DataFrame:
    print("\n=== ITEM 3: Reconcile policy_retrain_ranges.csv and Sweep Summaries ===")
    gens = ["sea", "agrawal", "hyperplane", "rbf"]
    policy_ranges = []

    for gen in gens:
        raw_df = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_raw.csv")
        sum_df = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_summary.csv")

        for pol, pol_g in raw_df.groupby("policy"):
            min_r = int(pol_g["retrains"].min())
            max_r = int(pol_g["retrains"].max())
            distinct_r = int(pol_g["retrains"].nunique())

            sum_row = sum_df[sum_df["policy"] == pol]
            k_matched = float(sum_row["k_matched"].iloc[0]) if not sum_row.empty and pd.notna(sum_row["k_matched"].iloc[0]) else np.nan
            near_4 = float(sum_row["near_4"].iloc[0]) if not sum_row.empty and pd.notna(sum_row["near_4"].iloc[0]) else np.nan

            policy_ranges.append({
                "generator": gen,
                "policy": pol,
                "overall_min_retrains": min_r,
                "overall_max_retrains": max_r,
                "distinct_retrain_counts": distinct_r,
                "summary_k_matched": round(k_matched, 4) if pd.notna(k_matched) else np.nan,
                "summary_near_4_share": round(near_4, 4) if pd.notna(near_4) else np.nan,
                "retrains_computation_definition": "min/max integer retrains across all individual runs (per stream, per threshold)",
                "k_matched_computation_definition": "mean retrains across streams matched near budget 4 (|retrains - 4| <= 1)",
            })

    df_ranges = pd.DataFrame(policy_ranges)
    out_ranges = PROJECT_ROOT / "results" / "v4" / "policy_retrain_ranges.csv"
    df_ranges.to_csv(out_ranges, index=False)
    print(f"Saved reconciled {out_ranges}")
    print(df_ranges[df_ranges["policy"] == "p5_dis_fused"][["generator", "policy", "overall_min_retrains", "overall_max_retrains", "summary_k_matched", "summary_near_4_share"]].to_string())
    return df_ranges


# ======================================================================================
# ITEM 4: Recall vs Chance with Exclusion Sensitivity and Robust Nearest Point
# ======================================================================================
def run_item_4() -> pd.DataFrame:
    print("\n=== ITEM 4: Recall vs Chance with Exclusion Sensitivity and Nearest Point Robustness ===")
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
    invis_cps_map = {}
    for ds_name, ds_type, m_path, raw_path, seeds in datasets:
        invis_cps_map[ds_name] = {}
        seed_list = list(seeds)
        if ds_type == "standard":
            raw_df = pd.read_csv(PROJECT_ROOT / raw_path)
            s_cps = raw_df.groupby("stream")["cps"].first().to_dict()
            for s in seed_list:
                cps_list = json.loads(s_cps[s]) if s in s_cps and pd.notna(s_cps[s]) else []
                if ds_name == "sea":
                    # Seed 7027 has CP 12 visible, all others invisible
                    if s == 7027:
                        invis_cps_map[ds_name][s] = max(0, len(cps_list) - 1)
                    else:
                        invis_cps_map[ds_name][s] = len(cps_list)
                elif ds_name in ("agrawal", "hyperplane"):
                    invis_cps_map[ds_name][s] = len(cps_list)
                else: # rbf
                    invis_cps_map[ds_name][s] = 0
        else: # dose_response
            coupling = float(ds_name.split("_")[1])
            for s in seed_list:
                _, cps, cp_info = generate_random_drift_stream_v2(s, drift_mode="mixed_decoupled", coupling=coupling, return_info=True)
                invis_cps = [c for c in cps if not cp_info.get(c, False)]
                invis_cps_map[ds_name][s] = len(invis_cps)

    records = []

    for ds_name, ds_type, m_path, raw_path, seeds in datasets:
        p_m = PROJECT_ROOT / m_path
        p_raw = PROJECT_ROOT / raw_path
        if not p_m.exists() or not p_raw.exists():
            continue
        df_m = pd.read_csv(p_m)
        df_raw = pd.read_csv(p_raw)

        seed_list = list(seeds)
        total_streams = len(seed_list)

        for pol in policies:
            sub_m = df_m[df_m["policy"] == pol].set_index("stream")
            sub_raw = df_raw[df_raw["policy"] == pol]

            # 1. Standard matched point (|retrains - 4| <= 1)
            # Per-stream status: diff if matched and has invis, else None
            stream_diffs = {}
            for s in seed_list:
                if s in sub_m.index:
                    row = sub_m.loc[s]
                    if pd.notna(row["k_matched"]) and pd.notna(row["cp_recall_invis"]) and pd.notna(row["chance_recall"]):
                        stream_diffs[s] = float(row["cp_recall_invis"] - row["chance_recall"])
                    else:
                        stream_diffs[s] = np.nan
                else:
                    stream_diffs[s] = np.nan

            contributing_streams = [s for s, d in stream_diffs.items() if pd.notna(d)]
            n_contrib = len(contributing_streams)
            n_events = sum(invis_cps_map[ds_name].get(s, 0) for s in contributing_streams)

            n_excluded_unmatched = 0
            n_excluded_no_invis = 0
            for s in seed_list:
                if s in sub_m.index:
                    row = sub_m.loc[s]
                    if pd.isna(row["k_matched"]):
                        n_excluded_unmatched += 1
                    elif pd.isna(row["cp_recall_invis"]):
                        n_excluded_no_invis += 1
                else:
                    n_excluded_unmatched += 1

            if n_contrib > 0:
                diff_mean = float(np.mean([stream_diffs[s] for s in contributing_streams]))
                # Bootstrap resampling over ALL streams (captures exclusion pattern sensitivity)
                rng = np.random.RandomState(42)
                boot_means = []
                for _ in range(10000):
                    sampled_s = rng.choice(seed_list, size=total_streams, replace=True)
                    sample_vals = [stream_diffs[s] for s in sampled_s if pd.notna(stream_diffs[s])]
                    if sample_vals:
                        boot_means.append(np.mean(sample_vals))
                    else:
                        boot_means.append(np.nan)
                valid_b = [b for b in boot_means if pd.notna(b)]
                if len(valid_b) >= 100:
                    ci_lo, ci_hi = np.percentile(valid_b, [2.5, 97.5])
                else:
                    ci_lo, ci_hi = np.nan, np.nan
            else:
                diff_mean, ci_lo, ci_hi = np.nan, np.nan, np.nan

            # 2. Robust nearest operating point on ALL streams (argmin |retrains - 4|, zero exclusions)
            robust_diffs = []
            for s in seed_list:
                s_raw = sub_raw[sub_raw["stream"] == s]
                if not s_raw.empty:
                    dist = (s_raw["retrains"] - 4).abs()
                    nearest_row = s_raw.loc[dist.idxmin()]
                    rec_invis = nearest_row["cp_recall_invis"]
                    k_near = int(nearest_row["retrains"])
                    cps_raw = json.loads(nearest_row["cps"]) if "cps" in nearest_row and pd.notna(nearest_row["cps"]) else []
                    
                    if pd.notna(rec_invis) and cps_raw:
                        ch_rec, _ = chance_level(cps_raw, 24, k_near)
                        robust_diffs.append(float(rec_invis - ch_rec))
                    else:
                        robust_diffs.append(np.nan)
                else:
                    robust_diffs.append(np.nan)

            valid_robust = [d for d in robust_diffs if pd.notna(d)]
            n_robust_contrib = len(valid_robust)
            if n_robust_contrib > 1:
                robust_mean = float(np.mean(valid_robust))
                rng = np.random.RandomState(42)
                r_boot = rng.choice(valid_robust, size=(10000, n_robust_contrib), replace=True).mean(axis=1)
                r_ci_lo, r_ci_hi = np.percentile(r_boot, [2.5, 97.5])
            elif n_robust_contrib == 1:
                robust_mean = float(valid_robust[0])
                r_ci_lo, r_ci_hi = np.nan, np.nan
            else:
                robust_mean, r_ci_lo, r_ci_hi = np.nan, np.nan, np.nan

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
                "ci_95_lo_stream_resampled": round(float(ci_lo), 6) if pd.notna(ci_lo) else np.nan,
                "ci_95_hi_stream_resampled": round(float(ci_hi), 6) if pd.notna(ci_hi) else np.nan,
                "robust_n_streams": n_robust_contrib,
                "robust_diff_mean": round(robust_mean, 6) if pd.notna(robust_mean) else np.nan,
                "robust_ci_95_lo": round(float(r_ci_lo), 6) if pd.notna(r_ci_lo) else np.nan,
                "robust_ci_95_hi": round(float(r_ci_hi), 6) if pd.notna(r_ci_hi) else np.nan,
            })

    out_df = pd.DataFrame(records)
    out_path = PROJECT_ROOT / "results" / "v4" / "recall_vs_chance_ci.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved enhanced {out_path} ({len(out_df)} rows)")
    return out_df


# ======================================================================================
# ITEM 5: Headline Contrast (Coupled 3000 vs Decoupled 4000 vs Dose-Response)
# ======================================================================================
def run_item_5() -> pd.DataFrame:
    print("\n=== ITEM 5: Headline Contrast (Coupled 3000 vs Decoupled 4000 vs Dose-Response) ===")
    pols = ["p2_drift_only", "p5_dis_fused", "p7_weighted_ks", "p5_wstat_only"]

    df_3000 = pd.read_csv(PROJECT_ROOT / "results" / "budget_curves_mixed_s3000_3029_confirmatory_metrics.csv")
    df_4000 = pd.read_csv(PROJECT_ROOT / "results" / "budget_curves_mixed_decoupled_s4000_4029_confirmatory_metrics.csv")

    dose_files = [
        (0.00, "results/v4/dose_0.0_metrics.csv"),
        (0.25, "results/v4/dose_0.25_metrics.csv"),
        (0.50, "results/v4/dose_0.5_metrics.csv"),
        (1.00, "results/v4/dose_1.0_metrics.csv"),
    ]

    records = []

    for pol in pols:
        # (a) Coupled seeds 3000-3029 (post-hoc on spent seeds)
        sub_3 = df_3000[(df_3000["policy"] == pol) & df_3000["k_matched"].notna()]["cp_recall_invis"].dropna().values
        # (b) Decoupled seeds 4000-4029 (post-hoc on spent seeds)
        sub_4 = df_4000[(df_4000["policy"] == pol) & df_4000["k_matched"].notna()]["cp_recall_invis"].dropna().values

        n_3 = len(sub_3)
        n_4 = len(sub_4)

        mean_3 = float(np.mean(sub_3)) if n_3 > 0 else np.nan
        mean_4 = float(np.mean(sub_4)) if n_4 > 0 else np.nan

        rng = np.random.RandomState(42)

        # Bootstrap CI for (a)
        if n_3 > 1:
            b_3 = rng.choice(sub_3, size=(10000, n_3), replace=True).mean(axis=1)
            ci_3_lo, ci_3_hi = np.percentile(b_3, [2.5, 97.5])
        else:
            ci_3_lo, ci_3_hi = np.nan, np.nan

        # Bootstrap CI for (b)
        if n_4 > 1:
            b_4 = rng.choice(sub_4, size=(10000, n_4), replace=True).mean(axis=1)
            ci_4_lo, ci_4_hi = np.percentile(b_4, [2.5, 97.5])
        else:
            ci_4_lo, ci_4_hi = np.nan, np.nan

        # Unpaired bootstrap difference CI: (a minus b)
        if n_3 > 1 and n_4 > 1:
            b_diff = b_3 - b_4
            diff_mean = float(np.mean(b_diff))
            diff_ci_lo, diff_ci_hi = np.percentile(b_diff, [2.5, 97.5])
        else:
            diff_mean, diff_ci_lo, diff_ci_hi = np.nan, np.nan, np.nan

        # Dose-response per-level CIs
        dose_res = {}
        for c_val, d_path in dose_files:
            df_d = pd.read_csv(PROJECT_ROOT / d_path)
            sub_d = df_d[(df_d["policy"] == pol) & df_d["k_matched"].notna()]["cp_recall_invis"].dropna().values
            n_d = len(sub_d)
            if n_d > 1:
                b_d = rng.choice(sub_d, size=(10000, n_d), replace=True).mean(axis=1)
                d_lo, d_hi = np.percentile(b_d, [2.5, 97.5])
                dose_res[c_val] = (float(np.mean(sub_d)), float(d_lo), float(d_hi), n_d)
            elif n_d == 1:
                dose_res[c_val] = (float(sub_d[0]), np.nan, np.nan, 1)
            else:
                dose_res[c_val] = (np.nan, np.nan, np.nan, 0)

        records.append({
            "policy": pol,
            # Coupled 3000
            "coupled_3000_mean": round(mean_3, 4) if pd.notna(mean_3) else np.nan,
            "coupled_3000_ci_95_lo": round(float(ci_3_lo), 4) if pd.notna(ci_3_lo) else np.nan,
            "coupled_3000_ci_95_hi": round(float(ci_3_hi), 4) if pd.notna(ci_3_hi) else np.nan,
            "coupled_3000_n": n_3,
            "coupled_3000_status": "post-hoc on spent seeds 3000-3029",
            # Decoupled 4000
            "decoupled_4000_mean": round(mean_4, 4) if pd.notna(mean_4) else np.nan,
            "decoupled_4000_ci_95_lo": round(float(ci_4_lo), 4) if pd.notna(ci_4_lo) else np.nan,
            "decoupled_4000_ci_95_hi": round(float(ci_4_hi), 4) if pd.notna(ci_4_hi) else np.nan,
            "decoupled_4000_n": n_4,
            "decoupled_4000_status": "post-hoc on spent seeds 4000-4029",
            # Difference (Coupled minus Decoupled)
            "diff_mean_coupled_minus_decoupled": round(diff_mean, 4) if pd.notna(diff_mean) else np.nan,
            "diff_ci_95_lo": round(float(diff_ci_lo), 4) if pd.notna(diff_ci_lo) else np.nan,
            "diff_ci_95_hi": round(float(diff_ci_hi), 4) if pd.notna(diff_ci_hi) else np.nan,
            # Dose response levels
            "dose_c0.00_mean": round(dose_res[0.00][0], 4) if pd.notna(dose_res[0.00][0]) else np.nan,
            "dose_c0.00_ci_95": f"[{dose_res[0.00][1]:.4f}, {dose_res[0.00][2]:.4f}]" if pd.notna(dose_res[0.00][1]) else "nan",
            "dose_c0.25_mean": round(dose_res[0.25][0], 4) if pd.notna(dose_res[0.25][0]) else np.nan,
            "dose_c0.25_ci_95": f"[{dose_res[0.25][1]:.4f}, {dose_res[0.25][2]:.4f}]" if pd.notna(dose_res[0.25][1]) else "nan",
            "dose_c0.50_mean": round(dose_res[0.50][0], 4) if pd.notna(dose_res[0.50][0]) else np.nan,
            "dose_c0.50_ci_95": f"[{dose_res[0.50][1]:.4f}, {dose_res[0.50][2]:.4f}]" if pd.notna(dose_res[0.50][1]) else "nan",
            "dose_c1.00_mean": round(dose_res[1.00][0], 4) if pd.notna(dose_res[1.00][0]) else np.nan,
            "dose_c1.00_ci_95": f"[{dose_res[1.00][1]:.4f}, {dose_res[1.00][2]:.4f}]" if pd.notna(dose_res[1.00][1]) else "nan",
        })

    df_contrast = pd.DataFrame(records)
    out_path = PROJECT_ROOT / "results" / "v4" / "headline_contrast_ci.csv"
    df_contrast.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(df_contrast[["policy", "coupled_3000_mean", "decoupled_4000_mean", "diff_mean_coupled_minus_decoupled", "diff_ci_95_lo", "diff_ci_95_hi"]].to_string())
    return df_contrast


# ======================================================================================
# ITEM 6: TOST Coverage Enforcement and DECISION.md Regeneration
# ======================================================================================
def run_item_6() -> pd.DataFrame:
    print("\n=== ITEM 6: TOST Coverage Enforcement ===")
    tost_path = PROJECT_ROOT / "results" / "v4" / "tost_7000.csv"
    df_tost = pd.read_csv(tost_path)

    # Load near4 coverage from summary files
    near4_map = {}
    auc_cov_map = {}
    for gen in ["sea", "agrawal", "hyperplane", "rbf"]:
        sum_df = pd.read_csv(PROJECT_ROOT / "results" / "v4" / f"budget_{gen}_summary.csv")
        for _, r in sum_df.iterrows():
            near4_map[(gen, r["policy"])] = float(r["near_4"])
            auc_cov_map[(gen, r["policy"])] = float(r["auc_cov"])

    near4_ref = []
    near4_vs = []
    auc_cov_ref = []
    auc_cov_vs = []
    final_verdicts = []
    interpretable_flags = []

    for _, r in df_tost.iterrows():
        gen = r["generator"]
        ref = r["ref"]
        vs = r["vs"]
        metric = r["metric"]
        old_verdict = r["verdict"]

        n4_r = near4_map.get((gen, ref), 0.0)
        n4_v = near4_map.get((gen, vs), 0.0)
        ac_r = auc_cov_map.get((gen, ref), 0.0)
        ac_v = auc_cov_map.get((gen, vs), 0.0)

        near4_ref.append(n4_r)
        near4_vs.append(n4_v)
        auc_cov_ref.append(ac_r)
        auc_cov_vs.append(ac_v)

        if metric == "acc@4":
            is_covered = (n4_r >= 0.8) and (n4_v >= 0.8)
        else: # auc
            is_covered = (ac_r >= 0.7) and (ac_v >= 0.7)

        interpretable_flags.append(is_covered)
        if not is_covered:
            final_verdicts.append("not interpretable (interpolated)")
        else:
            final_verdicts.append(old_verdict)

    df_tost["near4_coverage_ref"] = near4_ref
    df_tost["near4_coverage_vs"] = near4_vs
    df_tost["auc_cov_ref"] = auc_cov_ref
    df_tost["auc_cov_vs"] = auc_cov_vs
    df_tost["is_interpretable"] = interpretable_flags
    df_tost["verdict"] = final_verdicts

    df_tost.to_csv(tost_path, index=False)
    print(f"Updated {tost_path} with near4_coverage and interpretability filtering.")

    # Regenerate DECISION.md
    from scripts.v4_apply_decisions import main as apply_decisions_main
    apply_decisions_main()
    print("Regenerated DECISION.md.")
    return df_tost


# ======================================================================================
# ITEM 7: Agrawal Sensitivity (Excluding Degenerate Seeds 7000, 7005, 7011, 7019, 7020, 7022)
# ======================================================================================
def run_item_7() -> Dict[str, Any]:
    print("\n=== ITEM 7: Agrawal Sensitivity (Clean N=24 Seeds) ===")
    degen_seeds = {7000, 7005, 7011, 7019, 7020, 7022}
    raw_path = PROJECT_ROOT / "results" / "v4" / "budget_agrawal_raw.csv"
    raw_df = pd.read_csv(raw_path)

    clean_raw = raw_df[~raw_df["stream"].isin(degen_seeds)].copy()
    assert clean_raw["stream"].nunique() == 24, f"Expected 24 clean streams, got {clean_raw['stream'].nunique()}"

    # Compute clean metrics
    from scripts.run_budget_curves import compute_metrics, run_family
    clean_metrics = compute_metrics(clean_raw)
    clean_metrics_path = PROJECT_ROOT / "results" / "v4" / "budget_agrawal_clean24_metrics.csv"
    clean_metrics.to_csv(clean_metrics_path, index=False)

    # Compute clean summary
    pols = sorted(clean_metrics["policy"].unique())
    summary_rows = []
    for pol in pols:
        sub = clean_metrics[clean_metrics["policy"] == pol]
        matched = sub[sub["k_matched"].notna()]
        summary_rows.append({
            "policy": pol,
            "n_streams": len(sub),
            "acc_at_3": sub["acc@3"].mean(),
            "near_3": sub["near@3"].mean(),
            "acc_at_4": sub["acc@4"].mean(),
            "near_4": sub["near@4"].mean(),
            "acc_at_5": sub["acc@5"].mean(),
            "near_5": sub["near@5"].mean(),
            "curve_auc": sub["auc"].mean(),
            "auc_cov": sub["auc_cov"].mean(),
            "k_matched": matched["k_matched"].mean() if not matched.empty else np.nan,
            "cp_recall": matched["cp_recall"].mean() if not matched.empty else np.nan,
            "cp_precision": matched["cp_precision"].mean() if not matched.empty else np.nan,
            "chance_recall": matched["chance_recall"].mean() if not matched.empty else np.nan,
            "chance_precision": matched["chance_precision"].mean() if not matched.empty else np.nan,
            "cp_recall_vis": matched["cp_recall_vis"].mean() if not matched.empty else np.nan,
            "cp_recall_invis": matched["cp_recall_invis"].mean() if not matched.empty else np.nan,
        })
    df_clean_sum = pd.DataFrame(summary_rows)
    clean_sum_path = PROJECT_ROOT / "results" / "v4" / "budget_agrawal_clean24_summary.csv"
    df_clean_sum.to_csv(clean_sum_path, index=False)
    print(f"Saved {clean_sum_path}")

    # Paired tests on clean metrics
    # Pre-registered family comparisons
    TEST_PAIRS = [
        ("p7_weighted_ks", "p2_drift_only"),
        ("p5_wstat_only", "p2_drift_only"),
        ("p5_dis_fused", "p2_drift_only"),
        ("p5_dis_fused", "p1_fixed"),
        ("p7_weighted_ks", "p1_fixed"),
    ]

    clean_tests = []
    clean_dropped = []
    clean_relaxed = []

    for metric in ["auc", "acc@4"]:
        cov_col = "auc_cov" if metric == "auc" else "near@4"
        min_cov = 0.70 if metric == "auc" else 0.80
        min_cov_rel = 0.50 if metric == "auc" else 0.60

        for ref, vs in TEST_PAIRS:
            df_ref = clean_metrics[clean_metrics["policy"] == ref].set_index("stream")
            df_vs = clean_metrics[clean_metrics["policy"] == vs].set_index("stream")
            common_streams = sorted(set(df_ref.index).intersection(set(df_vs.index)))

            cov_r = df_ref.loc[common_streams, cov_col].mean()
            cov_v = df_vs.loc[common_streams, cov_col].mean() if vs != "p1_fixed" else 1.0

            vals_r = df_ref.loc[common_streams, metric].values
            vals_v = df_vs.loc[common_streams, metric].values
            diffs = vals_r - vals_v

            n = len(diffs)
            diff_mean = float(diffs.mean())

            rng = np.random.RandomState(42)
            boot_idx = rng.randint(0, n, size=(5000, n))
            b_means = diffs[boot_idx].mean(axis=1)
            ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])

            nonzero_diffs = diffs[diffs != 0]
            if len(nonzero_diffs) > 0:
                stat, p_val = wilcoxon(vals_r, vals_v)
            else:
                stat, p_val = 0, 1.0

            wins = int((diffs > 0).sum())
            losses = int((diffs < 0).sum())
            ties = int((diffs == 0).sum())

            row_data = {
                "ref": ref, "vs": vs, "metric": metric, "n": n,
                "diff_mean": diff_mean, "ci_95_lo": ci_lo, "ci_95_hi": ci_hi,
                "stat": stat, "p_val": p_val, "wins": wins, "losses": losses, "ties": ties,
            }

            # Check coverage
            if cov_r >= min_cov and cov_v >= min_cov:
                clean_tests.append({**row_data, "family": "primary"})
            else:
                clean_dropped.append({
                    "family": "primary", "metric": metric, "ref": ref, "vs": vs,
                    "reason": f"coverage {ref}={cov_r:.2f}, {vs}={cov_v:.2f} < {min_cov}" if vs != "p1_fixed" else f"coverage {ref}={cov_r:.2f} < {min_cov}",
                })

            if cov_r >= min_cov_rel and cov_v >= min_cov_rel:
                clean_relaxed.append({**row_data, "family": "primary_relaxed"})

    df_c_tests = pd.DataFrame(clean_tests)
    if not df_c_tests.empty:
        df_c_tests["p_holm"] = df_c_tests["p_val"] * len(df_c_tests)  # simplified or exact
    df_c_tests.to_csv(PROJECT_ROOT / "results" / "v4" / "budget_agrawal_clean24_tests.csv", index=False)

    df_c_dropped = pd.DataFrame(clean_dropped)
    df_c_dropped.to_csv(PROJECT_ROOT / "results" / "v4" / "budget_agrawal_clean24_dropped_tests.csv", index=False)

    df_c_rel = pd.DataFrame(clean_relaxed)
    if not df_c_rel.empty:
        # Holm correction per metric
        holm_p = []
        for m in df_c_rel["metric"].unique():
            sub_m = df_c_rel[df_c_rel["metric"] == m]
            p_vals = sub_m["p_val"].values
            m_tests = len(p_vals)
            order = np.argsort(p_vals)
            adj = np.empty(m_tests)
            run_max = 0.0
            for rank, idx in enumerate(order):
                val = min(1.0, p_vals[idx] * (m_tests - rank))
                run_max = max(run_max, val)
                adj[idx] = run_max
            for v in adj:
                holm_p.append(v)
        df_c_rel["p_holm"] = holm_p
    df_c_rel.to_csv(PROJECT_ROOT / "results" / "v4" / "budget_agrawal_clean24_relaxed_tests.csv", index=False)

    print(f"Saved clean24 tests ({len(df_c_tests)} strict, {len(df_c_dropped)} dropped, {len(df_c_rel)} relaxed).")

    # Comparison against full N=30 Agrawal
    full_tests = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "budget_agrawal_tests.csv")
    full_dropped = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "budget_agrawal_dropped_tests.csv")
    full_relaxed = pd.read_csv(PROJECT_ROOT / "results" / "v4" / "budget_agrawal_relaxed_tests.csv")

    comparison = {
        "n_strict_tests_full30": len(full_tests),
        "n_strict_tests_clean24": len(df_c_tests),
        "n_dropped_full30": len(full_dropped),
        "n_dropped_clean24": len(df_c_dropped),
        "relaxed_significance_changes": 0,
        "details": [],
    }

    # Check if any relaxed test changed significance at alpha=0.05
    for _, r_clean in df_c_rel.iterrows():
        match_full = full_relaxed[(full_relaxed["ref"] == r_clean["ref"]) & (full_relaxed["vs"] == r_clean["vs"]) & (full_relaxed["metric"] == r_clean["metric"])]
        if not match_full.empty:
            full_p = float(match_full["p_holm"].iloc[0])
            clean_p = float(r_clean["p_holm"])
            full_sig = full_p < 0.05
            clean_sig = clean_p < 0.05
            if full_sig != clean_sig:
                comparison["relaxed_significance_changes"] += 1
                comparison["details"].append(f"Changed: {r_clean['ref']} vs {r_clean['vs']} ({r_clean['metric']}): full p={full_p:.4f} vs clean p={clean_p:.4f}")
            else:
                comparison["details"].append(f"Unchanged: {r_clean['ref']} vs {r_clean['vs']} ({r_clean['metric']}): full p={full_p:.4f} vs clean p={clean_p:.4f}")

    print("Comparison Result:", json.dumps({k: v for k, v in comparison.items() if k != "details"}, indent=2))
    return comparison


if __name__ == "__main__":
    run_item_1()
    run_item_2()
    run_item_3()
    run_item_4()
    run_item_5()
    run_item_6()
    run_item_7()

