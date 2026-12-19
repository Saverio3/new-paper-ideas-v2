"""
NDNS second-day study - final checks before submission (DESIGN in docstring, written before running).
Needs ndns_second_day.py, ndns_second_day_v2.py and ndns_v5_benchmarks.py in the same folder.
Runs LOCALLY. Writes ONLY aggregate results to ./ndns_results_final/.

    python ndns_final_checks.py .  [--quick]

Check 1  Observed third-day gain with paired CIs.
         Fixed reference = day 4. Same people, same reference: D1 = day 1, D2 = days 1-2, D3 = days 1-3.
         Differences D2-D1, D3-D2, D3-D1 and each against the population default (learned in training
         years) with paired PSU cluster-bootstrap 95% CIs (500 reps). Reported for all years and test years.
         Sensitivity: rotate the held-out day (each of the 4 days once, the k days used are the first k of
         the other 3 in date order), average agreement within person across rotations, then bootstrap.
Check 2  Simulation projection, made fully specified:
         (a) population default learned from training-year people only;
         (b) 'donor-block' sensitivity for k = 2,3,4: all k simulated days take their deviations from the
             SAME donor's consecutive real days (keeps between-day dependence and weekday/weekend pattern),
             compared with the main method (independent deviations from random person-days).
Check 3  Targeting rule vs a simpler rule at the same share asked (30%, cutoffs set in training years):
         CONF = posterior probability of the day-1 top flag (as in the paper);
         GAP  = distance between the two highest day-1 severity scores (smaller = less clear, ask);
         RANDOM expectation analytic. Paired bootstrap CI for CONF - GAP in test years.
Scoring rules: primary (equal, rel, 5) and recommended (evidence, std, 5).
"""
import os, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1
import ndns_second_day_v2 as V2
import ndns_v5_benchmarks as V5

OUT = "ndns_results_final"
os.makedirs(OUT, exist_ok=True)
QUICK = V1.QUICK
SEED = 20261219
B_REPS = 60 if QUICK else 500
SIM_REPS = 4 if QUICK else 20
DRAWS = 60 if QUICK else 200
SPECS = [V2.PRIMARY, V2.RECOMMENDED]
wavg = V1.wavg
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def mode_w(x, w):
    v = np.unique(x)
    return v[np.argmax([w[x == u].sum() for u in v])]


def boot(fn, B, idx, rng):
    """paired PSU bootstrap restricted to rows idx; returns point, lo, hi arrays"""
    psu = B.I.psu.values[idx]
    groups = pd.Series(np.arange(len(idx))).groupby(psu).apply(lambda s: s.values).to_dict()
    keys = list(groups)
    pt = np.array(fn(idx))
    vals = []
    for _ in range(B_REPS):
        ch = rng.integers(0, len(keys), len(keys))
        vals.append(fn(idx[np.concatenate([groups[keys[c]] for c in ch])]))
    vals = np.array(vals)
    return pt, np.percentile(vals, 2.5, 0), np.percentile(vals, 97.5, 0)


# ------------------------------------------------------------------ check 1
def check1(B, sc, rng):
    w, tr = B.w, B.tr
    der = lambda days: V1.derive(B.Arr[:, days].mean(1), B.bw)
    R = sc.top(B.V[3])
    D = {1: sc.top(der([0])), 2: sc.top(der([0, 1])), 3: sc.top(der([0, 1, 2]))}
    pop = mode_w(R[tr], w[tr])
    hit = {k: (v == R).astype(float) for k, v in D.items()}
    hit["POP"] = (R == pop).astype(float)
    # rotation: per-person average over the 4 reference days
    rot = {k: np.zeros(B.n) for k in (1, 2, 3, "POP")}
    for r in range(4):
        Rr = sc.top(B.V[r])
        others = [d for d in range(4) if d != r]
        for k in (1, 2, 3):
            rot[k] += (sc.top(der(others[:k])) == Rr) / 4
        rot["POP"] += (Rr == mode_w(Rr[tr], w[tr])) / 4
    labels = ["D1", "D2", "D3", "POP", "D2-D1", "D3-D2", "D3-D1", "D3-POP", "D2-POP", "D1-POP"]

    def make(H):
        def f(i):
            a = [wavg(H[k][i], w[i]) for k in (1, 2, 3, "POP")]
            return a + [a[1] - a[0], a[2] - a[1], a[2] - a[0], a[2] - a[3], a[1] - a[3], a[0] - a[3]]
        return f
    res = {}
    for ref, H in [("fixed_day4", hit), ("rotated", rot)]:
        for part, idx in [("all", np.arange(B.n)), ("test", np.where(B.te)[0])]:
            pt, lo, hi = boot(make(H), B, idx, rng)
            res[f"{ref}|{part}"] = {l: [round(100 * p, 1), round(100 * a, 1), round(100 * b, 1)] for l, p, a, b in zip(labels, pt, lo, hi)}
    return res


# ------------------------------------------------------------------ check 2
def check2(B, sc, rng):
    mu, sb2, sw2 = B.comps(np.ones(B.n, bool))
    w, tr = B.w, B.tr
    U = mu + sb2 / (sb2 + sw2 / 4) * (B.mean_i - mu)
    TU = sc.top(np.expm1(U))
    pop_tr = mode_w(TU[tr], w[tr])
    out = {"pop_default_train_years": wavg(TU == pop_tr, w), "pop_default_all_years": wavg(TU == mode_w(TU, w), w)}
    dev = B.L - U[:, None, :]  # each real day minus that person's usual intake (keeps day order, weekday mix and dependence)
    for k in (1, 2, 3, 4):
        ind, blk = [], []
        for _ in range(SIM_REPS):
            Di = U[:, None, :] + B.pool[rng.integers(0, len(B.pool), (B.n, k))] * rng.choice([-1.0, 1.0], (B.n, k, 1))
            ind.append(wavg(sc.top(np.expm1(Di.mean(1))) == TU, w))
            donor = rng.integers(0, B.n, B.n)
            start = rng.integers(0, 4 - k + 1, B.n)
            sgn = rng.choice([-1.0, 1.0], (B.n, 1, 1))
            Db = U[:, None, :] + sgn * np.stack([dev[donor, start + j] for j in range(k)], 1)
            blk.append(wavg(sc.top(np.expm1(Db.mean(1))) == TU, w))
        out[f"k{k}"] = {"independent": float(np.mean(ind)), "donor_block": float(np.mean(blk))}
    return out


# ------------------------------------------------------------------ check 3
def check3(B, sc, rng):
    w, tr, te = B.w, B.tr, B.te
    K = len(V2.BASE)
    R = sc.top(B.V34)
    T1, T12 = sc.top(B.V[0]), sc.top(B.V12)
    P1 = V5.post_probs(B, sc, B.L[:, 0], 1, rng, DRAWS)
    conf = P1[np.arange(B.n), np.where(T1 < 0, K, T1)] + rng.uniform(0, 1e-9, B.n)
    S = np.sort(sc.sev(B.V[0]), 1)
    gap = (S[:, -1] - S[:, -2]) + rng.uniform(0, 1e-9, B.n)
    askC = conf < np.quantile(conf[tr], 0.3)
    askG = gap < np.quantile(gap[tr], 0.3)
    hC = (np.where(askC, T12, T1) == R).astype(float)
    hG = (np.where(askG, T12, T1) == R).astype(float)
    h1, h12 = (T1 == R).astype(float), (T12 == R).astype(float)
    idx = np.where(te)[0]

    def f(i):
        a1, a12, c, g = wavg(h1[i], w[i]), wavg(h12[i], w[i]), wavg(hC[i], w[i]), wavg(hG[i], w[i])
        shC, shG = wavg(askC[i], w[i]), wavg(askG[i], w[i])
        rC, rG = a1 + shC * (a12 - a1), a1 + shG * (a12 - a1)  # analytic random at same share
        return [c, g, c - g, c - rC, g - rG, shC, shG]
    pt, lo, hi = boot(f, B, idx, rng)
    lab = ["CONF", "GAP", "CONF-GAP", "CONF-random", "GAP-random", "share_CONF", "share_GAP"]
    return {l: [round(100 * p, 1), round(100 * a, 1), round(100 * b, 1)] for l, p, a, b in zip(lab, pt, lo, hi)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    log(f"NDNS final checks | TAB: {V1.TAB} | quick={QUICK} | boot={B_REPS}")
    allres = {}
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        I, Arr, DOW, flow = V1.load_block(BL)
        B = V2.Block(I, Arr, DOW, BL["name"])
        log(f"  n = {B.n} (train {B.tr.sum()}, test {B.te.sum()})")
        for spec in SPECS:
            sc = B.scorer(spec)
            tag = f"{B.name}|{'_'.join(map(str, spec))}"
            r = {"check1": check1(B, sc, rng), "check2": check2(B, sc, rng), "check3": check3(B, sc, rng)}
            allres[tag] = r
            log(f"\n  -- {spec}")
            for key, d in r["check1"].items():
                log(f"  C1 {key}: " + "; ".join(f"{l} {v[0]} ({v[1]} to {v[2]})" for l, v in d.items()))
            c2 = r["check2"]
            log(f"  C2 default train-years {c2['pop_default_train_years']:.3f} (all-years {c2['pop_default_all_years']:.3f}); "
                + "; ".join(f"k{k} indep {c2[f'k{k}']['independent']:.3f} / donor-block {c2[f'k{k}']['donor_block']:.3f}" for k in (1, 2, 3, 4)))
            log("  C3 test years: " + "; ".join(f"{l} {v[0]} ({v[1]} to {v[2]})" for l, v in r["check3"].items()))
    json.dump(allres, open(f"{OUT}/final_checks.json", "w"), indent=1, default=float)
    log(f"\nDone in {time.time() - t0:.0f}s. Send back run_log.txt and final_checks.json from {OUT} (aggregate only).")
    open(f"{OUT}/run_log.txt", "w").write("\n".join(LOG))


if __name__ == "__main__":
    main()
