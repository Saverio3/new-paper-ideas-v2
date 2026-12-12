"""
PILOT 1 - Women's volleyball: small-sample player evaluation.

Thesis: when players have very unequal numbers of attempts (stars hit 400x/season,
bench players 8x), ranking by naive kill% lets small-sample flukes top the list.
Econometric shrinkage (empirical-Bayes credibility, partial pooling by role)
recovers true ability far better. Data-scarce settings (women's leagues, lower
divisions, early season) are exactly where this matters most.

Ground-truth simulation: we KNOW each player's true kill rate, so we can measure
which estimator ranks players correctly.

Methods compared:
  1. Naive          kills / attempts
  2. Laplace        (kills + 1) / (attempts + 2)
  3. EB credibility beta-binomial empirical Bayes (shrink to league mean)
  4. Partial pool   shrink to the player's ROLE-group mean (hierarchical idea)
"""
import numpy as np
from scipy import optimize, stats

RNG = np.random.default_rng(20261212)

# ---- Roles: (label, n_players, attempts lo/hi, true-rate mean, true-rate sd) ----
ROLES = [
    ("outside_hitter",  60, 180, 480, 0.42, 0.045),
    ("opposite",        30, 150, 420, 0.44, 0.050),
    ("middle_blocker",  50,  60, 220, 0.48, 0.050),  # fewer attempts, higher %
    ("bench",           90,   4,  45, 0.38, 0.060),  # tiny samples = the problem
]

def simulate_season(rng):
    rows = []
    for label, n, alo, ahi, mu, sd in ROLES:
        for _ in range(n):
            true_rate = float(np.clip(rng.normal(mu, sd), 0.12, 0.75))
            attempts = int(rng.integers(alo, ahi + 1))
            kills = int(rng.binomial(attempts, true_rate))
            rows.append((label, true_rate, attempts, kills))
    labels = np.array([r[0] for r in rows])
    true = np.array([r[1] for r in rows])
    att = np.array([r[2] for r in rows], float)
    kills = np.array([r[3] for r in rows], float)
    return labels, true, att, kills

def eb_beta_binomial(kills, att):
    """Empirical-Bayes: fit a single Beta(a,b) prior to the whole league by
    marginal maximum likelihood, then posterior-mean shrink each player."""
    def negll(params):
        a, b = np.exp(params)  # keep positive
        # beta-binomial marginal log-likelihood
        ll = (stats.betabinom.logpmf(kills, att, a, b)).sum()
        return -ll
    res = optimize.minimize(negll, x0=np.log([8.0, 10.0]), method="Nelder-Mead")
    a, b = np.exp(res.x)
    post = (kills + a) / (att + a + b)
    return post, (a, b)

def partial_pool_by_role(kills, att, labels):
    """Shrink each player toward their own role-group's pooled rate, with weight
    growing in attempts (credibility: w = n / (n + k))."""
    out = np.zeros_like(kills, float)
    for lab in np.unique(labels):
        m = labels == lab
        pooled = kills[m].sum() / att[m].sum()          # role mean
        # k = prior strength = typical attempts in the role (method-of-moments-ish)
        k = np.median(att[m])
        w = att[m] / (att[m] + k)
        out[m] = w * (kills[m] / att[m]) + (1 - w) * pooled
    return out

def spearman(a, b):
    return stats.spearmanr(a, b).statistic

def topk_recall(est, true, k=20):
    true_top = set(np.argsort(-true)[:k])
    est_top = set(np.argsort(-est)[:k])
    return len(true_top & est_top) / k

def flukes_in_topk(est, true, att, k=20):
    """Of the estimator's top-k, how many are genuinely below-median ability
    (i.e. ranked high only by luck in a small sample)?"""
    med = np.median(true)
    est_top = np.argsort(-est)[:k]
    return int(np.sum(true[est_top] < med))

def run_once(rng):
    labels, true, att, kills = simulate_season(rng)
    naive = kills / att
    laplace = (kills + 1) / (att + 2)
    eb, _ = eb_beta_binomial(kills, att)
    pool = partial_pool_by_role(kills, att, labels)
    ests = {"naive": naive, "laplace": laplace, "eb_credibility": eb, "partial_pool": pool}
    res = {}
    for name, e in ests.items():
        res[name] = dict(
            spearman=spearman(e, true),
            top20_recall=topk_recall(e, true, 20),
            rmse=float(np.sqrt(np.mean((e - true) ** 2))),
            flukes_top20=flukes_in_topk(e, true, att, 20),
        )
    return res

def main():
    N = 300  # resimulate seasons for stable estimates
    agg = {m: {"spearman": [], "top20_recall": [], "rmse": [], "flukes_top20": []}
           for m in ["naive", "laplace", "eb_credibility", "partial_pool"]}
    for _ in range(N):
        r = run_once(RNG)
        for m, d in r.items():
            for k, v in d.items():
                agg[m][k].append(v)

    print("=" * 74)
    print("PILOT 1  Women's volleyball - small-sample player ranking")
    print(f"(ground truth known; {N} simulated seasons; 230 players, bench 4-45 attempts)")
    print("=" * 74)
    print(f"{'method':<16}{'Spearman':>10}{'top20 recall':>14}{'RMSE(rate)':>12}{'flukes/20':>11}")
    for m in ["naive", "laplace", "eb_credibility", "partial_pool"]:
        s = np.mean(agg[m]["spearman"])
        tr = np.mean(agg[m]["top20_recall"])
        rm = np.mean(agg[m]["rmse"])
        fl = np.mean(agg[m]["flukes_top20"])
        print(f"{m:<16}{s:>10.3f}{tr:>14.2f}{rm:>12.4f}{fl:>11.2f}")
    print("-" * 74)
    print("Spearman: rank correlation to TRUE ability (higher better)")
    print("top20 recall: share of the true top-20 hitters the method finds")
    print("flukes/20: how many of the method's top-20 are actually below-median")
    print("           players who got lucky in a small sample (lower better)")

if __name__ == "__main__":
    main()
