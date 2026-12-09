"""Summary of the Meridian v3 follow-ups (exploratory additions after the v2 run; see DEVIATIONS.md).
Usage: python analyse_v3.py results/meridian_v3 results/meridian/meridian.csv"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
kw = dict(keep_default_na=False, na_values=[""])


def load(folder, mode):
    fs = sorted(glob.glob(str(Path(folder) / f"v3_{mode}_*.csv")))
    return pd.concat([pd.read_csv(f, **kw) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def diag(d):
    return dict(n=len(d), rhat_below_1_01=float((d.rhat_max < 1.01).mean()), rhat_below_1_1=float((d.rhat_max < 1.1).mean()),
                median_ess_bulk_min=float(d.ess_bulk_min.median()), fits_with_divergences=int((d.divergences > 0).sum()))


def boot_ratio(a, b, B=4000, seed=20261209):
    rng = np.random.default_rng(seed); n = len(a); out = []
    for _ in range(B):
        i = rng.integers(0, n, n); out.append(np.median(a[i]) / np.median(b[i]))
    return np.percentile(out, [2.5, 97.5])


def main(folder, v2path):
    v2 = pd.read_csv(v2path, **kw)
    c = load(folder, "converge")
    if len(c):
        print("=== 1. Observed default-knots fits rerun longer (4 chains x 1000 kept draws) ===")
        print("diagnostics (ROI parameters, rank-normalised split R-hat):", {k: round(v, 3) if isinstance(v, float) else v for k, v in diag(c).items()})
        old = v2[v2.method == "observed_default"].set_index("task")
        new = c.set_index("task")
        print(f"v1/v2 short runs: R-hat < 1.1 in {int((old.rhat_max < 1.1).sum())}/{len(old)}")
        for dev, g in new.groupby("tv_dev"):
            o = old.loc[g.index]
            print(f"tv_dev {dev}: median |TV err| long run {np.median(np.abs(g.tv_err_pct)):.1f}% (short run {np.median(np.abs(o.tv_err_pct)):.1f}%); "
                  f"90% CrI coverage {g.tv_cover90.mean():.2f}")
        conv = new[new.rhat_max < 1.1]
        print(f"converged subset (R-hat<1.1, n={len(conv)}): median |TV err| {np.median(np.abs(conv.tv_err_pct)):.1f}%")
    h = load(folder, "high")
    if len(h):
        ok = h[h.ok == 1]
        print("\n=== 2. High regional variation (tv_dev 0.80) in Meridian, matched arms, 20 datasets ===")
        print("default-knots refusal of imputed TV:", ok.groupby("task").imputed_default_knots.first().value_counts().to_dict())
        print("fits ok:", h.groupby("method").ok.mean().to_dict())
        t = ok.groupby("method").agg(median_abs_tv_err=("tv_err_pct", lambda x: np.median(np.abs(x))), tv_cover90=("tv_cover90", "mean"),
                                     tv_ci_width=("tv_ci_width_rel", "median"), search_abs_err=("search_err_pct", lambda x: np.median(np.abs(x))),
                                     rhat_ok=("rhat_max", lambda x: (x < 1.1).mean()), ess_bulk_min=("ess_bulk_min", "median"),
                                     fits_div=("divergences", lambda x: int((x > 0).sum())))
        print(t.round(2))
        P = ok.pivot_table(index="task", columns="method", values="tv_err_pct")
        for a, b in [("imputed_k26", "observed_k26"), ("imputed_k8", "observed_k8"), ("imputed_k26", "national_default")]:
            if a in P and b in P:
                x, y = np.abs(P[a].values), np.abs(P[b].values); lo, hi = boot_ratio(x, y)
                print(f"  {a} vs {b}: median |TV err| {np.median(x):.1f}% vs {np.median(y):.1f}%; ratio {np.median(x)/np.median(y):.2f} (95% CI {lo:.2f}-{hi:.2f})")
        ki = np.median(np.abs(P.imputed_k26 - P.imputed_k8)); ko = np.median(np.abs(P.observed_k26 - P.observed_k8))
        print(f"  knot sensitivity (26 vs 8 knots): imputed {ki:.1f} vs observed {ko:.1f} points of true ROI")
    r = load(folder, "realdata")
    if len(r):
        print("\n=== 3. Public-data fits rerun longer (sales-share proxy) ===")
        print(r[["hidden", "time", "channel", "response_per_unit", "ci_lo", "ci_hi", "rhat", "ess_bulk", "ess_tail", "divergences"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/meridian_v3", sys.argv[2] if len(sys.argv) > 2 else "results/meridian/meridian.csv")
