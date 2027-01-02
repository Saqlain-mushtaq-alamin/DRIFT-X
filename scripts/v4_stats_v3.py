"""Post-hoc statistics on existing v3 confirmatory data (seeds 4000-4029).

Generates:
1. results/v4/bayes_ceiling_v3.csv - Bayes ceiling per stream & comparison with oracle/P0/P1
2. results/v4/headroom_v3.csv - Normalized headroom per policy at acc@4
3. results/v4/power_v3.csv - Paired-difference SD, MDE, and N needed for target effects
4. results/v4/tost_v3.csv - Two One-Sided Tests (TOST) equivalence evaluation
"""
import os
import sys
import tempfile
from pathlib import Path
from typing import Tuple, List, Dict, Any

os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.optimize as opt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_budget_curves import compute_metrics, _coverage
from scripts.random_streams_v2 import generate_random_drift_stream_v2


def compute_bayes_ceiling(summary_path: Path, raw_path: Path) -> pd.DataFrame:
    """1. Bayes ceiling for seeds 4000-4029 regenerated with v2 generator (coupling=0)."""
    df_sum = pd.read_csv(summary_path).set_index("policy")
    df_raw = pd.read_csv(raw_path)
    
    p0_mean = float(df_raw[df_raw["policy"] == "p0_never"]["acc"].mean())
    p1_mean = float(df_sum.loc["p1_fixed", "acc_at_4"])
    oracle_mean = float(df_sum.loc["p14_oracle", "acc_at_4"])

    p1_auc = float(df_sum.loc["p1_fixed", "curve_auc"])
    oracle_auc = float(df_sum.loc["p14_oracle", "curve_auc"])

    records = []
    seeds = range(4000, 4030)
    bayes_list = []

    for s in seeds:
        df, _ = generate_random_drift_stream_v2(seed=s, drift_mode="mixed_decoupled", coupling=0.0)
        # mean(bayes_acc_by_window[1:])
        bayes_stream = float(np.mean(df.attrs["bayes_acc_by_window"][1:]))
        bayes_list.append(bayes_stream)
        records.append({
            "stream": s,
            "bayes_acc": bayes_stream,
            "oracle_acc4": float(df_sum.loc["p14_oracle", "acc_at_4"]),
            "p1_acc4": float(df_sum.loc["p1_fixed", "acc_at_4"]),
            "p0_acc": p0_mean,
            "label": "post-hoc on spent seeds",
        })

    # Summary row
    records.append({
        "stream": "OVERALL_MEAN",
        "bayes_acc": float(np.mean(bayes_list)),
        "oracle_acc4": oracle_mean,
        "p1_acc4": p1_mean,
        "p0_acc": p0_mean,
        "label": "post-hoc on spent seeds",
    })

    df_bayes = pd.DataFrame(records)
    out_path = Path("results/v4/bayes_ceiling_v3.csv")
    df_bayes.to_csv(out_path, index=False)
    print(f"Saved {out_path} (Mean Bayes ceiling: {np.mean(bayes_list):.4f}, Oracle: {oracle_mean:.4f}, P1: {p1_mean:.4f}, P0: {p0_mean:.4f})")
    return df_bayes


def compute_headroom(m: pd.DataFrame, df_raw: pd.DataFrame) -> pd.DataFrame:
    """2. Headroom: per policy at acc@4: (acc - acc_P0) / (acc_oracle - acc_P0)."""
    piv_acc4 = m.pivot(index="stream", columns="policy", values="acc@4")
    p0_map = df_raw[df_raw["policy"] == "p0_never"].set_index("stream")["acc"]
    oracle = piv_acc4["p14_oracle"]
    p0 = p0_map

    records = []
    for pol in piv_acc4.columns:
        if pol == "p0_never":
            continue
        hr = (piv_acc4[pol] - p0) / (oracle - p0)
        records.append({
            "policy": pol,
            "headroom_mean": float(hr.mean()),
            "headroom_std": float(hr.std(ddof=1)),
            "headroom_min": float(hr.min()),
            "headroom_max": float(hr.max()),
            "n_streams": len(hr.dropna()),
            "label": "post-hoc on spent seeds",
        })

    df_hr = pd.DataFrame(records).sort_values("headroom_mean", ascending=False)
    out_path = Path("results/v4/headroom_v3.csv")
    df_hr.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    return df_hr


def get_mde(sd: float, N: int = 30, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable effect for two-sided paired t-test using noncentral t."""
    df = N - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    def power_err(nc):
        pwr = 1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)
        return pwr - power
    nc_sol = opt.brentq(power_err, 0.0, 10.0)
    return float(nc_sol * sd / np.sqrt(N))


def get_n_needed(sd: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """N needed to achieve specified power at target effect size delta."""
    for N in range(2, 5000):
        df = N - 1
        tcrit = stats.t.ppf(1 - alpha / 2, df)
        nc = delta / (sd / np.sqrt(N))
        pwr = 1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)
        if pwr >= power:
            return N
    return 5000


def compute_power_and_tost(m: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """3. Power analysis and 4. TOST equivalence testing."""
    pairs = [
        ("p5_dis_fused", "p2_drift_only"),
        ("p7_weighted_ks", "p2_drift_only"),
        ("p5_wstat_only", "p2_drift_only"),
        ("p5_dis_fused", "p1_fixed"),
        ("p7_weighted_ks", "p1_fixed"),
    ]
    metrics = [("auc", 0.5, 0.01), ("acc@4", 0.6, 0.02)]

    power_records = []
    tost_records = []

    for metric_name, min_cov, delta_target in metrics:
        piv = m.pivot(index="stream", columns="policy", values=metric_name)

        for ref, vs in pairs:
            # Check coverage
            cov_ref = _coverage(m, ref, metric_name)
            cov_vs = _coverage(m, vs, metric_name)

            if cov_ref < min_cov or cov_vs < min_cov:
                # Pair dropped by coverage
                continue

            d = (piv[ref] - piv[vs]).dropna()
            N = len(d)
            sd = float(d.std(ddof=1))
            mean_diff = float(d.mean())

            # Power metrics
            mde = get_mde(sd, N=30, alpha=0.05, power=0.8)
            n_needed = get_n_needed(sd, delta=delta_target, alpha=0.05, power=0.8)

            power_records.append({
                "ref": ref,
                "vs": vs,
                "metric": metric_name,
                "n_observed": N,
                "diff_mean": round(mean_diff, 5),
                "paired_diff_sd": round(sd, 5),
                "mde_alpha05_power80_N30": round(mde, 5),
                "target_delta": delta_target,
                "n_needed_for_target": n_needed,
                "label": "post-hoc on spent seeds",
            })

            # TOST 90% bootstrap CI (5000 resamples, RandomState(42))
            rng = np.random.RandomState(42)
            boot = rng.choice(d.values, size=(5000, N), replace=True).mean(axis=1)
            ci_90 = np.percentile(boot, [5.0, 95.0])
            ci_lo, ci_hi = float(ci_90[0]), float(ci_90[1])

            margin = delta_target
            equiv_supported = bool(ci_lo > -margin and ci_hi < margin)
            verdict = "equivalence supported" if equiv_supported else "not supported"

            tost_records.append({
                "ref": ref,
                "vs": vs,
                "metric": metric_name,
                "n_observed": N,
                "diff_mean": round(mean_diff, 5),
                "ci_90_lo": round(ci_lo, 5),
                "ci_90_hi": round(ci_hi, 5),
                "margin_lo": -margin,
                "margin_hi": margin,
                "verdict": verdict,
                "label": "post-hoc on spent seeds",
            })

    df_power = pd.DataFrame(power_records)
    out_power = Path("results/v4/power_v3.csv")
    df_power.to_csv(out_power, index=False)
    print(f"Saved {out_power}")

    df_tost = pd.DataFrame(tost_records)
    out_tost = Path("results/v4/tost_v3.csv")
    df_tost.to_csv(out_tost, index=False)
    print(f"Saved {out_tost}")

    return df_power, df_tost


def main():
    os.makedirs("results/v4", exist_ok=True)
    summary_path = Path("results/budget_curves_mixed_decoupled_s4000_4029_confirmatory_summary.csv")
    raw_path = Path("results/budget_curves_mixed_decoupled_s4000_4029_confirmatory_raw.csv")

    print("Computing Bayes ceiling on seeds 4000-4029...")
    compute_bayes_ceiling(summary_path, raw_path)

    print("Computing metrics from cached raw sweeps...")
    df_raw = pd.read_csv(raw_path)
    m = compute_metrics(df_raw)

    print("Computing Headroom at acc@4...")
    compute_headroom(m, df_raw)

    print("Computing Power and TOST on relaxed coverage...")
    compute_power_and_tost(m)
    print("Phase 2 statistics completed.")


if __name__ == "__main__":
    main()
