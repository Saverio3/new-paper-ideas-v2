"""Summarise the multiverse into the pre-registered quantities -> results/summary.txt"""
import glob, json
import numpy as np
import pandas as pd
from analyse import INDICES, DIMS, grid

S = pd.read_parquet("results/specs.parquet")
S = S[S["est"].notna()].copy()
S["OR"] = np.exp(S["est"])
S["sig_pos"] = (S["p"] < 0.05) & (S["est"] > 0)
S["sig_neg"] = (S["p"] < 0.05) & (S["est"] < 0)
L = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


P(f"Specifications estimated: {len(S):,} of {len(grid()):,}")
tab = S.groupby("E").agg(n=("OR", "size"), median_OR=("OR", "median"),
                         q25=("OR", lambda x: x.quantile(.25)), q75=("OR", lambda x: x.quantile(.75)),
                         share_OR_gt1=("est", lambda x: (x > 0).mean()), share_sig_pos=("sig_pos", "mean"),
                         share_sig_neg=("sig_neg", "mean")).reindex(INDICES)
tab.loc["ALL"] = [len(S), S.OR.median(), S.OR.quantile(.25), S.OR.quantile(.75), (S.est > 0).mean(),
                  S.sig_pos.mean(), S.sig_neg.mean()]
tab.round(3).to_csv("results/table_by_index.csv")
P("\n== By index (higher exposure = less healthy diet; published direction = OR > 1) ==")
P(tab.round(3).to_string())

# by coding (per SD vs Q4) separately for readability
P("\n== By index and coding ==")
P(S.groupby(["E", "F"]).agg(median_OR=("OR", "median"), share_sig_pos=("sig_pos", "mean")).round(3).unstack().to_string())

# H1 reproduction
R = pd.read_csv("results/reproduction.csv")
R["OR"] = np.exp(R["est"])
R["lo"] = np.exp(R["est"] - 1.96 * R["se"])
R["hi"] = np.exp(R["est"] + 1.96 * R["se"])
P("\n== H1: closest-to-published specifications ==")
P(R[["E", "F", "A", "C", "K", "OR", "lo", "hi", "p", "n", "events"]].round(3).to_string(index=False))
h1 = int(((R.p < .05) & (R.est > 0)).sum())
P(f"H1: {h1}/7 reproduce OR>1 & p<.05 (pre-registered pass: >=4) -> {'PASS' if h1 >= 4 else 'FAIL'}")

# H2 fragility
h2n = int((tab.loc[INDICES, "share_sig_pos"] < 0.5).sum())
P(f"\nH2: {h2n}/7 indices have <50% of specs significant in published direction (pass: >=5) -> {'PASS' if h2n >= 5 else 'FAIL'}")

# H3 BMI
key = [k for k in DIMS if k != "K"]
k4 = S[S.K == "K4"].set_index(key)["est"].abs()
k5 = S[S.K == "K5"].set_index(key)["est"].abs()
j = pd.concat([k4.rename("k4"), k5.rename("k5")], axis=1).dropna()
shrink = 1 - j.k5.median() / j.k4.median()
by_e = j.groupby(level="E").median()
by_e["shrink"] = 1 - by_e.k5 / by_e.k4
P(f"\nH3: median |logOR| K4 {j.k4.median():.3f} -> K5 {j.k5.median():.3f}; shrink {shrink:.1%} (pass: >=30%) -> {'PASS' if shrink >= .3 else 'FAIL'}")
P(by_e.round(3).to_string())
sh = S.groupby(["K"]).agg(median_OR=("OR", "median"), share_sig_pos=("sig_pos", "mean"))
P(sh.round(3).to_string())

# H4 random-index benchmark
C = pd.read_csv("results/canonical.csv")
Rn = pd.read_csv("results/random_index.csv").dropna(subset=["z"])
az = np.abs(Rn.z)
P(f"\n== H4: canonical spec vs {len(Rn)} random nutrient indices ==")
P(f"random |z|: median {az.median():.2f}, 95th pct {az.quantile(.95):.2f}; share |z|>1.96 {np.mean(az > 1.96):.1%}")
C["pct_of_random"] = [np.mean(az < abs(z)) for z in C.z]
C["OR"] = np.exp(C.est)
P(C[["E", "OR", "z", "p", "pct_of_random"]].round(3).to_string(index=False))
inside = int((C.pct_of_random < .95).sum())
P(f"H4: {inside}/7 indices inside the central 95% of random-index |z|")

# E-values (common outcome: RR ~ sqrt(OR))
def evalue(orr):
    rr = np.sqrt(orr) if orr >= 1 else 1 / np.sqrt(orr)
    return rr + np.sqrt(rr * (rr - 1))
C["E_value"] = [evalue(o) for o in C.OR]
P("E-values (canonical):", dict(zip(C.E, C.E_value.round(2))))

# H5 permutation
parts = sorted(glob.glob("results/perm_*.parquet"))
if parts:
    pm = pd.concat([pd.read_parquet(p) for p in parts])
    obs = json.load(open("results/perm_observed.json"))
    P(f"\n== H5: permutation test ({len(pm)} permutations, 1,000-spec subset) ==")
    for k in ["median_z", "share_sig_pos", "share_sig_any"]:
        pval = (1 + np.sum(pm[k] >= obs[k])) / (1 + len(pm))
        P(f"{k}: observed {obs[k]:.3f}; null mean {pm[k].mean():.3f}, 95th {pm[k].quantile(.95):.3f}; p = {pval:.4f}")
else:
    P("\nH5: permutation results not yet available")

# H6 variance decomposition
P("\n== H6: share of variance in log OR explained by each choice (main effects) ==")
tot = S.est.var()
dec = {}
for d in DIMS:
    m = S.groupby(d)["est"].transform("mean")
    dec[d] = m.var() / tot
P(pd.Series(dec).sort_values(ascending=False).round(3).to_string())

# negative control
A = pd.read_csv("results/asthma.csv").dropna(subset=["est"])
G = grid()
inf = S.reset_index(drop=True)
A["sig_pos"] = (A.p < .05) & (A.est > 0)
P(f"\n== Negative-control outcome (asthma), {len(A)} random specs ==")
P(f"asthma: median OR {np.exp(A.est).median():.3f}; share sig in 'harmful' direction {A.sig_pos.mean():.1%}; share sig either way {(A.p < .05).mean():.1%}")
P(A.groupby("E").agg(median_OR=("est", lambda x: np.exp(x).median()), share_sig_pos=("sig_pos", "mean")).round(3).to_string())

# sample sizes
P(f"\nSample sizes across specs: n {S.n.min()}-{S.n.max()}, events {S.events.min()}-{S.events.max()}")
open("results/summary.txt", "w").write("\n".join(L))
