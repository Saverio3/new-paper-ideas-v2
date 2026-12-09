"""Paired panel bootstrap for the main study (no new model fits).
Whole simulated panels (replications) are resampled within each scenario, keeping every model
version of a replication together, so all comparisons are paired.  Reports 95% percentile intervals for
the difference and ratio of median |TV ROI error| and the mean difference in regret.
Usage: python bootstrap.py results/main/raw.csv > results/bootstrap.txt"""
import sys
import numpy as np, pandas as pd

B = 2000; SEED = 20261209


def main(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=[""])
    E = d.pivot_table(index=["scenario", "rep"], columns="method", values="tv_roi_abs_err_pct", aggfunc="first")
    R = d.pivot_table(index=["scenario", "rep"], columns="method", values="regret_pct", aggfunc="first")
    info = d.groupby(["scenario", "rep"])[["cond", "tv_dev"]].first()
    rng = np.random.default_rng(SEED)
    comps = [("imputed_k4", "observed_k4"), ("imputed_k4", "national_fourier"), ("imputed_fourier", "observed_fourier"),
             ("imputed_k13", "observed_k13")]
    groups = [("core", v) for v in (0.15, 0.4, 0.8)] + [("all stress", v) for v in (0.15, 0.4)]
    rows = []
    for scope, v in groups:
        sel = info[(info.cond == "core") & (info.tv_dev == v)] if scope == "core" else info[(info.cond != "core") & (info.tv_dev == v)]
        idx = sel.index; scen = idx.get_level_values(0).values
        by_s = [np.where(scen == s)[0] for s in np.unique(scen)]
        draws = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in by_s]) for _ in range(B)]
        for a, b in comps:
            ea, eb = E.loc[idx, a].values, E.loc[idx, b].values
            ra, rb = R.loc[idx, a].values, R.loc[idx, b].values
            ok = ~np.isnan(ea) & ~np.isnan(eb)
            def stats(ii):
                ii = ii[ok[ii]]
                ma, mb = np.median(ea[ii]), np.median(eb[ii])
                return ma - mb, ma / mb, np.nanmean(ra[ii] - rb[ii])
            point = stats(np.arange(len(idx)))
            bs = np.array([stats(ii) for ii in draws])
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            rows.append(dict(scope=scope, tv_dev=v, a=a, b=b, n=int(ok.sum()),
                             median_err_a=np.median(ea[ok]), median_err_b=np.median(eb[ok]),
                             diff_median=point[0], diff_lo=lo[0], diff_hi=hi[0],
                             ratio_median=point[1], ratio_lo=lo[1], ratio_hi=hi[1],
                             regret_diff=point[2], regret_lo=lo[2], regret_hi=hi[2],
                             p_ratio_below_1_5=float(np.mean(bs[:, 1] < 1.5))))
    out = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"Paired panel bootstrap, B={B}, seed={SEED}. Intervals are 95% percentile intervals.")
        print("diff = median|err| a - median|err| b (points); ratio = median a / median b; regret_diff = mean(regret a - regret b) (% of media response)\n")
        print(out.round(3).to_string(index=False))
    out.to_csv(path.replace("raw.csv", "bootstrap.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/main/raw.csv")
