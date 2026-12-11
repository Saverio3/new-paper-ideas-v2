"""
Pilot B (#3) — Why naive A/B tests break on interacting agent fleets.

Setup: K clusters of m agents sharing a resource (a marketplace, compute pool...).
Each agent's outcome depends on (a) its OWN policy T (direct effect tau) and
(b) how many of its neighbours are also on the new policy (spillover delta —
negative = congestion: when everyone switches, the gains compete away).

The quantity a founder actually cares about is the GLOBAL effect: roll the new
policy out to EVERYONE vs no one  =>  true effect = tau + delta.

We show: naive diff-in-means (the standard A/B test) silently estimates only
the direct effect tau and MISSES the spillover — so it can tell you to ship a
change that actually makes the whole fleet worse. Cluster-randomisation and an
exposure-adjusted regression recover the truth.
"""
import numpy as np
import statsmodels.formula.api as smf
import pandas as pd

rng = np.random.default_rng(0)
K, M = 40, 25            # 40 clusters x 25 agents = 1000 agents
B, SIGMA = 0.50, 0.15    # baseline success, noise
TAU, DELTA = 0.10, -0.08 # direct +10pp ; spillover -8pp when neighbourhood fully treated
TRUE_GLOBAL = TAU + DELTA  # = +0.02  (rolling out to everyone barely helps)
R = 600

def sim_outcomes(T, cluster):
    """T: per-agent 0/1; cluster: per-agent cluster id."""
    df = pd.DataFrame({"T": T, "cluster": cluster})
    cmean = df.groupby("cluster")["T"].transform("mean")   # neighbourhood treatment
    y = B + TAU*T + DELTA*cmean + rng.normal(0, SIGMA, len(T))
    return y, cmean.values

cluster = np.repeat(np.arange(K), M)

naive, clust, expo = [], [], []
for _ in range(R):
    # --- completely randomised assignment (standard A/B): each agent 50/50 ---
    T = rng.integers(0, 2, K*M)
    y, cmean = sim_outcomes(T, cluster)
    naive.append(y[T == 1].mean() - y[T == 0].mean())                      # (1) naive diff-in-means
    d = pd.DataFrame({"y": y, "T": T, "cmean": cmean})
    m = smf.ols("y ~ T + cmean", d).fit()
    expo.append(m.params["T"] + m.params["cmean"])                          # (3) exposure-adjusted global

    # --- cluster-randomised assignment: whole clusters all-on / all-off ---
    ct = rng.integers(0, 2, K); Tc = ct[cluster]
    yc, _ = sim_outcomes(Tc, cluster)
    gc = pd.DataFrame({"yc": yc, "cl": cluster, "ct": Tc}).groupby("cl").agg(ym=("yc","mean"), t=("ct","first"))
    clust.append(gc.loc[gc.t == 1, "ym"].mean() - gc.loc[gc.t == 0, "ym"].mean())  # (2) cluster-rand

def rep(name, est):
    est = np.array(est)
    bias = est.mean() - TRUE_GLOBAL
    print(f"{name:<34} {est.mean():+.3f}   bias {bias:+.3f}   (sd {est.std():.3f})")

print(f"TRUE global effect (all vs none) = {TRUE_GLOBAL:+.3f}  "
      f"[direct tau={TAU:+.2f}, spillover delta={DELTA:+.2f}]\n")
print(f"{'method':<34} {'estimate':>8}")
rep("1. Naive A/B (diff-in-means)", naive)
rep("2. Cluster-randomised", clust)
rep("3. Exposure-adjusted regression", expo)
print(f"\nReading: the naive A/B test reports ~{np.mean(naive):+.2f} — it looks like a clear win,")
print(f"but the true effect of shipping to the whole fleet is only {TRUE_GLOBAL:+.2f}. A founder")
print("trusting the naive test over-ships by ~5x. Cluster-rand & exposure-adjustment recover the truth.")
