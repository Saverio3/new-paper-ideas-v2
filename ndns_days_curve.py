"""
NDNS second-day study - days curve: how many recorded days until the first priority settles?
Needs ndns_second_day.py and ndns_second_day_v2.py in the same folder.
Runs LOCALLY on the NDNS TAB files. Writes ONLY aggregate results to ./ndns_results_days/.

    python ndns_days_curve.py "C:\\path\\to\\UKDA-6533-tab"  [--quick]

Part A (real data): days 1..3 against a held-out single day. Every rotation of the reference
          day is used (each of the 4 days serves as reference once), so every approach is judged
          against the same noisy one-day reference.
Part B (simulation, usual intake known), for k = 1,2,3,4,5,7,10,14 days:
   truth T1 'empirical': usual intake = person's shrunken 4-day mean (as in the paper)
   truth T2 'parametric': usual intake drawn fresh from the between-person distribution
                          (mean and covariance estimated from NDNS), so truth is not built from
                          the same people's own days.
   New days = usual intake + a real within-person deviation vector (all 10 flags together,
   so correlations between nutrients are kept) taken from another participant.
   Approaches: raw mean of k days; shrinkage (mean pulled toward the population by
   lambda_k = sb2/(sb2+sw2/k)); population default (most common true priority).
   Outcomes: agreement with the true priority; 'goal is a real problem' (chosen flag is past
   its limit in usual intake); top-3 hit (chosen flag among the person's true top 3).
Two scoring rules: primary (equal, rel, 5) and recommended (evidence, std, 5).
"""
import os, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1
import ndns_second_day_v2 as V2

OUT = "ndns_results_days"
os.makedirs(OUT, exist_ok=True)
QUICK = V1.QUICK
SEED = 20261218
REPS = 4 if QUICK else 20
KS = [1, 2, 3, 4, 5, 7, 10, 14]
SPECS = [V2.PRIMARY, V2.RECOMMENDED]
wavg = V1.wavg
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def near_psd(S):
    v, Q = np.linalg.eigh((S + S.T) / 2)
    return (Q * np.clip(v, 1e-9, None)) @ Q.T


def eval_choice(t, TU, rankU, onU, w):
    K = rankU.shape[1]
    hit = wavg(t == TU, w)
    real = (t >= 0) & onU[np.arange(len(t)), np.clip(t, 0, None)]
    prob = wavg(np.where(t >= 0, real, TU < 0), w)  # 'none' counts as fine only if truly no flag
    top3 = np.where(t >= 0, rankU[np.arange(len(t)), np.clip(t, 0, None)] < 3, TU < 0)
    return hit, prob, wavg(top3, w)


def simulate(B, sc, rng, truth):
    mu, sb2, sw2 = B.comps(np.ones(B.n, bool))
    w = B.w
    if truth == "empirical":
        U = mu + sb2 / (sb2 + sw2 / 4) * (B.mean_i - mu)
    else:
        Sw = np.cov(B.dev.reshape(-1, B.L.shape[2]).T)
        Sb = near_psd(np.cov(B.mean_i.T) - Sw / 4)
        U = mu + rng.multivariate_normal(np.zeros(len(mu)), Sb, B.n)
    SU = sc.sev(np.expm1(U))
    TU = sc.top(np.expm1(U))
    rankU = (-SU).argsort(1).argsort(1)
    onU = SU > 0
    vals, cnt = np.unique(TU, return_counts=True)
    pop = vals[np.argmax([w[TU == v].sum() for v in vals])]
    res = {"truth": truth, "pop_priority": V2.BASE[pop][0] if pop >= 0 else "none",
           "pop_default": dict(zip(["agree", "real_problem", "top3"], eval_choice(np.full(B.n, pop), TU, rankU, onU, w)))}
    for k in KS:
        acc = {"raw": [], "shrink": []}
        lam = sb2 / (sb2 + sw2 / k)
        for _ in range(REPS):
            D = U[:, None, :] + B.pool[rng.integers(0, len(B.pool), (B.n, k))] * rng.choice([-1.0, 1.0], (B.n, k, 1))
            Lbar = D.mean(1)
            acc["raw"].append(eval_choice(sc.top(np.expm1(Lbar)), TU, rankU, onU, w))
            acc["shrink"].append(eval_choice(sc.top(np.expm1(mu + lam * (Lbar - mu))), TU, rankU, onU, w))
        for a, v in acc.items():
            v = np.array(v)
            res[f"{a}_{k}"] = {"agree": v[:, 0].mean(), "agree_mcse": v[:, 0].std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0,
                               "real_problem": v[:, 1].mean(), "top3": v[:, 2].mean()}
    return res


def real_rotation(B, sc):
    """days 1..3 vs a held-out single day, every day used as reference once."""
    w = B.w
    out = {}
    tops = [sc.top(B.V[r]) for r in range(4)]
    for k in (1, 2, 3):
        a = []
        for r in range(4):
            others = [d for d in range(4) if d != r][:k]
            Vk = V1.derive(B.Arr[:, others].mean(1), B.bw)
            a.append(wavg(sc.top(Vk) == tops[r], w))
        out[f"days_{k}"] = float(np.mean(a))
    # population default against the same one-day references
    pa = []
    for r in range(4):
        R = tops[r]
        vals = np.unique(R)
        pop = vals[np.argmax([w[R == v].sum() for v in vals])]
        pa.append(wavg(R == pop, w))
    out["pop_default"] = float(np.mean(pa))
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    log(f"NDNS days curve | TAB: {V1.TAB} | quick={QUICK} | reps={REPS}")
    allres, rows = {}, []
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        I, Arr, DOW, flow = V1.load_block(BL)
        B = V2.Block(I, Arr, DOW, BL["name"])
        log(f"  n = {B.n}")
        for spec in SPECS:
            sc = B.scorer(spec)
            tag = f"{B.name}|{'_'.join(map(str, spec))}"
            r = {"real_rotation": real_rotation(B, sc)}
            log(f"  {spec} real (vs one held-out day): " + ", ".join(f"{k} {v:.3f}" for k, v in r["real_rotation"].items()))
            for truth in ("empirical", "parametric"):
                s = simulate(B, sc, rng, truth)
                r[truth] = s
                log(f"  {spec} sim[{truth}] default({s['pop_priority']}) {s['pop_default']['agree']:.3f} | "
                    + " ".join(f"k{k}: {s[f'raw_{k}']['agree']:.3f}/{s[f'shrink_{k}']['agree']:.3f}" for k in KS))
                for k in KS:
                    for a in ("raw", "shrink"):
                        rows.append({"data": B.name, "rule": "_".join(map(str, spec)), "truth": truth, "days": k,
                                     "approach": a, **s[f"{a}_{k}"]})
                rows.append({"data": B.name, "rule": "_".join(map(str, spec)), "truth": truth, "days": 0,
                             "approach": "pop_default", **s["pop_default"]})
            allres[tag] = r
    df = pd.DataFrame(rows).round(4)
    df.to_csv(f"{OUT}/days_curve.csv", index=False)
    json.dump(allres, open(f"{OUT}/days_curve.json", "w"), indent=1, default=float)
    log("\n=== agreement with true priority (raw days), primary rule")
    p = df[(df.rule == "_".join(map(str, V2.PRIMARY))) & (df.approach == "raw")]
    log(p.pivot_table(index="days", columns=["data", "truth"], values="agree").round(3).to_string())
    log(f"\nDone in {time.time() - t0:.0f}s. Send back the folder {OUT} (aggregate only).")
    open(f"{OUT}/run_log.txt", "w").write("\n".join(LOG))


if __name__ == "__main__":
    main()
