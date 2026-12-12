"""
PILOT 3 - Olympic individual sport (e.g. swimming / track): ranking athletes
when they compete under uneven conditions and against uneven fields.

Thesis: a season-best time is a biased measure of ability. Fast pools, altitude,
wind, wetsuits, and which meets an athlete happened to enter all inflate or
depress raw marks. Athletes who raced in favourable conditions look better than
they are. A mixed-effects model (athlete ability as a random effect, conditions
as fixed effects) separates ability from circumstance; a Bradley-Terry model on
head-to-head race results does it non-parametrically. This matters most for
smaller nations / events with sparse, uneven competition schedules.

Ground-truth simulation: each athlete has a true ability; we see which method
recovers the true ranking from biased observed times.

Methods:
  1. Naive season-best   (rank by best observed mark)
  2. Naive mean mark     (rank by average observed mark)
  3. Mixed-effects       (athlete random effect + meet condition fixed effect)
  4. Bradley-Terry       (pairwise within-race wins -> latent strength)
"""
import numpy as np
import pandas as pd
from scipy import stats, optimize

RNG = np.random.default_rng(101)
N_ATH = 120
N_MEETS = 40

def simulate(rng):
    # true ability: lower "time" = better. centre 0, sd 1 (standardised).
    ability = rng.normal(0, 1.0, N_ATH)
    meet_cond = rng.normal(0, 0.8, N_MEETS)   # fast/slow meet (pool, altitude, wind)
    rows = []
    # each athlete enters a NON-random subset of meets: stronger athletes tend to
    # enter faster (favourable) meets -> confounding between ability and conditions
    for a in range(N_ATH):
        n_meets = rng.integers(3, 12)
        # bias: better athletes slightly more likely to pick fast meets
        probs = np.exp(-1.2 * ability[a] * meet_cond)   # neg ability -> likes neg cond (fast)
        probs = probs / probs.sum()
        chosen = rng.choice(N_MEETS, size=min(n_meets, N_MEETS), replace=False, p=probs)
        for mt in chosen:
            mark = ability[a] + meet_cond[mt] + rng.normal(0, 0.35)  # observed time (lower better)
            rows.append((a, mt, mark))
    df = pd.DataFrame(rows, columns=["ath", "meet", "mark"])
    return ability, df

def naive_best(df):
    return df.groupby("ath")["mark"].min()

def naive_mean(df):
    return df.groupby("ath")["mark"].mean()

def mixed_effects(df):
    import statsmodels.formula.api as smf
    # athlete random effect + meet fixed effect; estimate athlete BLUPs
    df = df.copy()
    df["meet"] = df["meet"].astype("category")
    md = smf.mixedlm("mark ~ C(meet)", df, groups=df["ath"])
    mf = md.fit(method="lbfgs", reml=True)
    re = mf.random_effects  # dict ath -> intercept deviation
    # athlete ability estimate = fixed intercept + random effect (meet-adjusted)
    fe_int = mf.fe_params["Intercept"]
    est = {a: fe_int + re[a].iloc[0] for a in re}
    return pd.Series(est)

def bradley_terry(df):
    """Within each meet, every pair of athletes 'raced': faster mark = win.
    Fit latent strengths by logistic MLE (lower mark = stronger)."""
    wins = {}  # (i,j) -> count i beat j
    for _, g in df.groupby("meet"):
        aths = g["ath"].values
        marks = g["mark"].values
        for x in range(len(aths)):
            for y in range(x + 1, len(aths)):
                i, j = aths[x], aths[y]
                if marks[x] < marks[y]:
                    wins[(i, j)] = wins.get((i, j), 0) + 1
                else:
                    wins[(j, i)] = wins.get((j, i), 0) + 1
    ids = sorted(df["ath"].unique())
    idx = {a: k for k, a in enumerate(ids)}
    n = len(ids)

    def negll(theta):
        ll = 0.0
        for (i, j), c in wins.items():
            d = theta[idx[i]] - theta[idx[j]]
            ll += c * (d - np.logaddexp(0, d))
        return -ll + 1e-3 * np.sum(theta ** 2)

    res = optimize.minimize(negll, np.zeros(n), method="L-BFGS-B")
    # higher strength = more wins = faster. Convert to a "mark-like" scale (negate).
    return pd.Series({a: -res.x[idx[a]] for a in ids})

def spearman_to_truth(est_series, ability):
    # ability: lower = better (like time). align index.
    e = est_series.reindex(range(N_ATH)).values
    return stats.spearmanr(e, ability).statistic

def topk(est_series, ability, k=15):
    # best = lowest ability; best estimates = lowest est marks
    true_top = set(np.argsort(ability)[:k])
    est_top = set(est_series.reindex(range(N_ATH)).sort_values().index[:k])
    return len(true_top & est_top) / k

def main():
    N = 15
    agg = {m: {"sp": [], "tk": []} for m in ["naive_best", "naive_mean", "mixed", "bt"]}
    for _ in range(N):
        ability, df = simulate(RNG)
        for name, fn in [("naive_best", naive_best), ("naive_mean", naive_mean),
                         ("mixed", mixed_effects), ("bt", bradley_terry)]:
            est = fn(df)
            agg[name]["sp"].append(abs(spearman_to_truth(est, ability)))
            agg[name]["tk"].append(topk(est, ability, 15))

    print("=" * 66)
    print("PILOT 3  Olympic individual sport - ability under uneven conditions")
    print(f"(ground truth known; {N} simulated seasons; {N_ATH} athletes, {N_MEETS} meets)")
    print("=" * 66)
    print(f"{'method':<14}{'|Spearman|':>12}{'top15 recall':>15}")
    for m in ["naive_best", "naive_mean", "mixed", "bt"]:
        print(f"{m:<14}{np.mean(agg[m]['sp']):>12.3f}{np.mean(agg[m]['tk']):>15.2f}")
    print("-" * 66)
    print("Naive marks reward athletes who raced in fast meets / weak fields.")
    print("Mixed-effects and Bradley-Terry adjust for conditions -> truer ranking.")

if __name__ == "__main__":
    main()
