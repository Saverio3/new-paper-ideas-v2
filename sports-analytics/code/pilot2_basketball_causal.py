"""
PILOT 2 - Basketball: causal effect of a strategy under confounding.

Thesis: teams don't adopt a tactic at random. Good teams adopt the "aggressive
late-clock" strategy more, so a naive comparison of outcomes between possessions
that used it vs not CONFLATES the tactic's effect with the fact that better teams
use it. Econometric causal methods recover the true effect; naive comparison does
not. This is the single most common analytical error in amateur sports analytics.

Ground-truth simulation: we SET the true causal effect, so we can see which
estimator recovers it.

Setting: possessions. Confounder Q = team offensive quality (standardised).
  P(use strategy) rises with Q  -> confounding.
  Outcome Y = points on possession.
  TRUE effect of strategy = +0.06 points/possession (small but real).

Methods:
  1. Naive diff-in-means  (biased)
  2. OLS adjusting for Q
  3. IPW (propensity weighting, logistic PS)
  4. AIPW doubly-robust
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression

RNG = np.random.default_rng(7)
TRUE_EFFECT = 0.06

def simulate(rng, n=6000):
    Q = rng.normal(0, 1, n)                      # team quality (confounder)
    # treatment assignment depends on Q  -> confounding
    logit = -0.3 + 1.1 * Q
    p = 1 / (1 + np.exp(-logit))
    T = (rng.uniform(size=n) < p).astype(float)
    # outcome: baseline + true effect*T + strong quality effect + noise
    base = 1.00
    Y = base + TRUE_EFFECT * T + 0.45 * Q + rng.normal(0, 1.0, n)
    return Y, T, Q.reshape(-1, 1)

def naive(Y, T):
    return Y[T == 1].mean() - Y[T == 0].mean()

def ols_adjust(Y, T, X):
    D = np.column_stack([T, X])
    m = LinearRegression().fit(D, Y)
    return m.coef_[0]

def ipw(Y, T, X):
    ps = LogisticRegression().fit(X, T).predict_proba(X)[:, 1]
    ps = np.clip(ps, 0.02, 0.98)
    w1 = T / ps
    w0 = (1 - T) / (1 - ps)
    return np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0)

def aipw(Y, T, X):
    ps = LogisticRegression().fit(X, T).predict_proba(X)[:, 1]
    ps = np.clip(ps, 0.02, 0.98)
    m1 = LinearRegression().fit(X[T == 1], Y[T == 1]).predict(X)
    m0 = LinearRegression().fit(X[T == 0], Y[T == 0]).predict(X)
    psi1 = m1 + T * (Y - m1) / ps
    psi0 = m0 + (1 - T) * (Y - m0) / (1 - ps)
    return np.mean(psi1 - psi0)

def main():
    N = 400
    methods = {"naive": naive, "ols_adjust": None, "ipw": None, "aipw": None}
    store = {k: [] for k in methods}
    for _ in range(N):
        Y, T, X = simulate(RNG)
        store["naive"].append(naive(Y, T))
        store["ols_adjust"].append(ols_adjust(Y, T, X))
        store["ipw"].append(ipw(Y, T, X))
        store["aipw"].append(aipw(Y, T, X))

    print("=" * 70)
    print("PILOT 2  Basketball - causal effect of a strategy under confounding")
    print(f"(TRUE effect = +{TRUE_EFFECT:.3f} pts/possession; {N} simulated seasons)")
    print("=" * 70)
    print(f"{'method':<14}{'est effect':>12}{'bias':>10}{'std':>9}{'|bias|/true':>13}")
    for m in ["naive", "ols_adjust", "ipw", "aipw"]:
        arr = np.array(store[m])
        est = arr.mean()
        bias = est - TRUE_EFFECT
        print(f"{m:<14}{est:>12.4f}{bias:>10.4f}{arr.std():>9.4f}{abs(bias)/TRUE_EFFECT:>12.1f}x")
    print("-" * 70)
    print("Naive overstates because better teams use the strategy more.")
    print("OLS / IPW / AIPW adjust for team quality and recover the true effect.")

if __name__ == "__main__":
    main()
