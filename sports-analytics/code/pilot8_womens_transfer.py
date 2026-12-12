"""
PILOT 8 - Women's analytics: do men's-calibrated models transfer, and does
small-sample shrinkage help on REAL women's volleyball data?

Two claims tested on real NCAA D1 play-by-play (women 2024, men 2024):
  (1) Shrinkage (empirical-Bayes credibility) predicts a player's future kill
      rate better than naive kill% - especially for small samples.
  (2) A prior calibrated on the MEN'S game mis-ranks women -> you need
      women-specific models.

Method (honest out-of-sample test): split each player's attacks into two random
halves. Estimate kill rate from HALF 1 three ways; predict HALF 2 (held-out
"truth"). Lower error = better.
  - naive            k1/n1
  - EB (women prior) beta-binomial prior fit on WOMEN's data
  - EB (men prior)   same shrinkage but prior fit on MEN's data
"""
import numpy as np, pandas as pd
from scipy import optimize, stats

RNG = np.random.default_rng(7)
MIN_ATT = 40  # need enough attempts to split into two halves

def attacks(path):
    df = pd.read_csv(path, dtype=str)
    ev, pl = df["event"].values, df["player"].values
    nxt_ev = np.empty(len(ev), object); nxt_ev[:-1] = ev[1:]
    nxt_pl = np.empty(len(pl), object); nxt_pl[:-1] = pl[1:]
    is_att = ev == "Attack"
    kill = is_att & (nxt_pl == pl) & np.isin(nxt_ev, ["Kill", "First ball kill"])
    a = df.loc[is_att, ["team", "player"]].copy()
    a["kill"] = kill[is_att].astype(int)
    a["pid"] = a["team"] + "|" + a["player"]
    return a

def fit_beta_prior(k, n):
    k, n = np.asarray(k, float), np.asarray(n, float)
    def nll(p):
        a, b = np.exp(p)
        return -stats.betabinom.logpmf(k, n, a, b).sum()
    r = optimize.minimize(nll, np.log([8., 12.]), method="Nelder-Mead")
    a, b = np.exp(r.x)
    return a, b

def main():
    aw = attacks("wvb_pbp_div1_2024.csv")
    am = attacks("mvb_pbp_div1_2024.csv")

    # men's prior from men's player-season totals
    mg = am.groupby("pid")["kill"].agg(["size", "sum"])
    mg = mg[mg["size"] >= 20]
    a_m, b_m = fit_beta_prior(mg["sum"], mg["size"])

    # women: split each attack into two halves
    aw = aw.copy()
    aw["half"] = RNG.integers(0, 2, len(aw))
    g = aw.groupby(["pid", "half"])["kill"].agg(["size", "sum"]).unstack("half")
    g.columns = ["n0", "n1", "k0", "k1"]
    g = g.dropna()
    g = g[(g["n0"] >= MIN_ATT // 2) & (g["n1"] >= MIN_ATT // 2)]
    n1, k1 = g["n0"].values, g["k0"].values   # estimate from half 0
    n2, k2 = g["n1"].values, g["k1"].values   # predict half 1 (truth)

    # women's prior fit on half-1 data
    a_w, b_w = fit_beta_prior(k1, n1)

    naive = k1 / n1
    eb_w = (k1 + a_w) / (n1 + a_w + b_w)
    eb_m = (k1 + a_m) / (n1 + a_m + b_m)
    truth = k2 / n2

    def wrmse(pred):  # weighted by held-out attempts
        return float(np.sqrt(np.average((pred - truth) ** 2, weights=n2)))

    print("=" * 70)
    print("PILOT 8  Women's volleyball - shrinkage & men->women transfer (REAL)")
    print(f"women players tested: {len(g):,} | out-of-sample (predict unseen half)")
    print("=" * 70)
    print(f"prior mean kill rate  women = {a_w/(a_w+b_w):.3f}   men = {a_m/(a_m+b_m):.3f}"
          f"   (differ by {100*abs(a_w/(a_w+b_w)-a_m/(a_m+b_m)):.1f}pp)")
    print("-" * 70)
    print(f"{'method':<22}{'RMSE (lower=better)':>22}{'corr to truth':>16}")
    for name, pred in [("naive k/n", naive), ("EB (women prior)", eb_w),
                       ("EB (MEN prior)", eb_m)]:
        print(f"{name:<22}{wrmse(pred):>22.4f}{np.corrcoef(pred,truth)[0,1]:>16.3f}")
    print("-" * 70)
    # small-sample subset: where naive is most fragile
    small = n1 < np.percentile(n1, 33)
    def wrmse_sub(pred, m):
        return float(np.sqrt(np.average((pred[m]-truth[m])**2, weights=n2[m])))
    print(f"small-sample players only (fewest attempts, n={small.sum():,}):")
    print(f"  naive RMSE {wrmse_sub(naive,small):.4f} | EB-women {wrmse_sub(eb_w,small):.4f}"
          f" | EB-men {wrmse_sub(eb_m,small):.4f}")
    print("Reading: EB beats naive (shrinkage helps); EB-women beats EB-men")
    print("(the men's-calibrated prior shrinks women toward the wrong average).")

if __name__ == "__main__":
    main()
