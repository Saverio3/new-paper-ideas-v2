"""
NDNS second-day study - v5: benchmarks, fairer metrics, shrinkage priorities, paired CIs.
Plan: DESIGN_NDNS_v5.md (written before this was run).

  * Defaults that use NO intake data: POP (most common priority) and DEMO (by sex x age band)
  * Raw day(s): D1, D12;  shrinkage priorities: S1, S12;  'default unless confident': H1
  * Targeted second day: RULE (raw) and SRULE (shrinkage)
  * Metrics: accuracy, kappa, balanced accuracy, accuracy when the priority is NOT the common one,
    acceptable goal, severity captured, per-flag sensitivity/PPV
  * Paired cluster-bootstrap CIs for every comparison; 24-rule multiverse re-run
Needs ndns_second_day.py and ndns_second_day_v2.py in the same folder.
Aggregate output only -> ./ndns_results_v5/

    python ndns_v5_benchmarks.py "C:\\path\\to\\UKDA-6533-tab"  [--quick]
"""
import os, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1
import ndns_second_day_v2 as V2

OUT = "ndns_results_v5"
os.makedirs(OUT, exist_ok=True)
QUICK = V1.QUICK
SEED = 20261212
B_REPS = 60 if QUICK else 500
DRAWS_MAIN = 60 if QUICK else 200
DRAWS_MV = 30 if QUICK else 80
MINCLASS = 30
LOG = []
wavg, kappa = V1.wavg, V1.kappa


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ------------------------------------------------------------------ building blocks
def post_probs(B, sc, Lbar, ndays, rng, draws):
    """P[i, k] = probability that flag k (K = none) is person i's usual-intake top flag,
    given the mean of `ndays` days (log scale), using training-year variance components."""
    mu, sb2, sw2 = B.comps(B.tr)
    s2 = sw2 / ndays
    lam = sb2 / (sb2 + s2)
    psd = np.sqrt(sb2 * s2 / (sb2 + s2))
    pm = mu + lam * (Lbar - mu)
    K = len(V2.BASE)
    P = np.zeros((len(Lbar), K + 1))
    for _ in range(draws):
        t = sc.top(np.expm1(pm + rng.normal(size=pm.shape) * psd))
        P[np.arange(len(t)), np.where(t < 0, K, t)] += 1
    return P / draws


def from_P(P):
    K = P.shape[1] - 1
    a = P.argmax(1)
    return np.where(a == K, -1, a)


def age_band(age):
    return np.where(age < 40, 0, np.where(age < 65, 1, 2))


def mode_w(x, w):
    vals = np.unique(x)
    return vals[np.argmax([w[x == v].sum() for v in vals])]


def bal_acc(pred, R, w, idx):
    p, r, ww = pred[idx], R[idx], w[idx]
    rec = [wavg(p[r == c] == c, ww[r == c]) for c in np.unique(r) if (r == c).sum() >= MINCLASS]
    return float(np.mean(rec)) if rec else np.nan


class Eval:
    """everything needed to score a set of predictions against the reference"""

    def __init__(self, B, sc, R, dominant):
        self.B, self.w, self.R, self.dom = B, B.w, R, dominant
        self.SR = sc.sev(B.V34)
        self.best = self.SR.max(1)
        self.has = self.best > 0
        self.n = B.n

    def chosen_sev(self, pred):
        return np.where(pred >= 0, self.SR[np.arange(self.n), np.clip(pred, 0, None)], 0.0)

    def metrics(self, pred, idx):
        w, R = self.w[idx], self.R[idx]
        p = pred[idx]
        cs = self.chosen_sev(pred)[idx]
        h = self.has[idx]
        nd = R != self.dom
        acceptable = np.where(R == -1, p == -1, cs > 0)
        return {"accuracy": wavg(p == R, w),
                "kappa": kappa(p, R, w),
                "balanced_accuracy": bal_acc(pred, self.R, self.w, idx),
                "accuracy_if_priority_not_common": wavg((p == R)[nd], w[nd]) if nd.any() else np.nan,
                "acceptable_goal": wavg(acceptable, w),
                "severity_captured": wavg((cs / np.where(h, self.best[idx], 1))[h], w[h]) if h.any() else np.nan}


# ------------------------------------------------------------------ one scoring rule, full detail
def full(B, spec, rng):
    sc = B.scorer(spec)
    w, tr, te = B.w, B.tr, B.te
    K = len(V2.BASE)
    names = sc.names + ["none"]
    R = sc.top(B.V34)
    T1, T12 = sc.top(B.V[0]), sc.top(B.V12)

    # defaults learned on training years
    pop = mode_w(R[tr], w[tr])
    ab, sx = age_band(B.age), B.male.astype(int)
    DEMO = np.full(B.n, pop)
    demo_map = {}
    for a in range(3):
        for s in range(2):
            m = (ab == a) & (sx == s)
            if (m & tr).sum() >= MINCLASS:
                demo_map[f"{'men' if s else 'women'}_ageband{a}"] = names[int(mode_w(R[m & tr], w[m & tr]))]
                DEMO[m] = mode_w(R[m & tr], w[m & tr])
    POP = np.full(B.n, pop)

    # shrinkage priorities
    P1 = post_probs(B, sc, B.L[:, 0], 1, rng, DRAWS_MAIN)
    P12 = post_probs(B, sc, B.L[:, :2].mean(1), 2, rng, DRAWS_MAIN)
    S1, S12 = from_P(P1), from_P(P12)

    # default unless confident (tau tuned on training years)
    pT1 = P1[np.arange(B.n), np.where(T1 < 0, K, T1)]
    taus = np.round(np.arange(0, 1.0001, 0.02), 2)
    acc_tr = [wavg((np.where(pT1 >= t, T1, pop) == R)[tr], w[tr]) for t in taus]
    tau = float(taus[int(np.argmax(acc_tr))])
    H1 = np.where(pT1 >= tau, T1, pop)

    # targeted second day
    conf = pT1 + rng.uniform(0, 1e-6, B.n)
    ask = conf < np.quantile(conf[tr], 0.3)
    RULE = np.where(ask, T12, T1)
    sconf = P1.max(1) + rng.uniform(0, 1e-6, B.n)
    sask = sconf < np.quantile(sconf[tr], 0.3)
    SRULE = np.where(sask, S12, S1)

    M = {"POP": POP, "DEMO": DEMO, "D1": T1, "D12": T12, "S1": S1, "S12": S12, "H1": H1, "RULE": RULE, "SRULE": SRULE}
    E = Eval(B, sc, R, pop)
    sets = {"test": np.where(te)[0], "all": np.arange(B.n)}
    table = []
    for sname, idx in sets.items():
        for k, p in M.items():
            row = {"set": sname, "method": k, "n": int(len(idx))}
            row.update(E.metrics(p, idx))
            table.append(row)
    TB = pd.DataFrame(table)

    # per-flag sensitivity / PPV (test years and all years)
    pf = []
    for sname, idx in sets.items():
        ww, r = w[idx], R[idx]
        for c in np.unique(r):
            nc = int((r == c).sum())
            if nc < MINCLASS:
                continue
            row = {"set": sname, "flag": names[int(c)] if c >= 0 else "none", "n_reference": nc,
                   "share_reference": wavg(r == c, ww)}
            for k in ("POP", "D1", "D12", "S1", "S12"):
                p = M[k][idx]
                row[f"sens_{k}"] = wavg(p[r == c] == c, ww[r == c])
                row[f"ppv_{k}"] = wavg(r[p == c] == c, ww[p == c]) if (p == c).sum() >= 10 else np.nan
                row[f"share_chosen_{k}"] = wavg(p == c, ww)
            pf.append(row)
    PF = pd.DataFrame(pf)

    # paired bootstrap (test years = primary; all years = secondary)
    diffs = [("D1", "POP"), ("D12", "POP"), ("S1", "POP"), ("S12", "POP"), ("H1", "POP"), ("DEMO", "POP"),
             ("D12", "D1"), ("S12", "S1"), ("S1", "D1"), ("S12", "D12"), ("RULE", "D12"), ("RULE", "D1"),
             ("SRULE", "S12"), ("SRULE", "POP")]
    mets = ["accuracy", "kappa", "balanced_accuracy", "accuracy_if_priority_not_common", "acceptable_goal", "severity_captured"]
    psu = B.I.psu.values
    boot_rows = []
    for sname, idx0 in sets.items():
        mask = np.zeros(B.n, bool)
        mask[idx0] = True

        def stat(i):
            i = i[mask[i]]
            vals = {k: E.metrics(p, i) for k, p in M.items()}
            out = [vals[a][m] - vals[b][m] for a, b in diffs for m in mets]
            sh = wavg(ask[i], w[i])
            exp_rand = (1 - sh) * vals["D1"]["accuracy"] + sh * vals["D12"]["accuracy"]
            out.append(vals["RULE"]["accuracy"] - exp_rand)
            ssh = wavg(sask[i], w[i])
            exp_srand = (1 - ssh) * vals["S1"]["accuracy"] + ssh * vals["S12"]["accuracy"]
            out.append(vals["SRULE"]["accuracy"] - exp_srand)
            return out

        est = stat(np.arange(B.n))
        lo, hi = V1.cluster_boot(stat, psu, rng, B_REPS)
        labels = [f"{a}-{b}|{m}" for a, b in diffs for m in mets] + ["RULE-random(same share)|accuracy",
                                                                     "SRULE-random(same share)|accuracy"]
        for lab, e, l, h in zip(labels, est, lo, hi):
            comp, met = lab.split("|")
            boot_rows.append({"set": sname, "comparison": comp, "metric": met, "estimate": e, "ci_low": l, "ci_high": h})
    BT = pd.DataFrame(boot_rows)

    info = {"dominant_priority_train": names[int(pop)], "demo_defaults": demo_map, "tau_default_unless_confident": tau,
            "share_H1_uses_record_test": wavg((pT1 >= tau)[te], w[te]),
            "rule_share_asked_test": wavg(ask[te], w[te]), "srule_share_asked_test": wavg(sask[te], w[te]),
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "reference_distribution_all": {names[int(c)] if c >= 0 else "none": wavg(R == c, w) for c in np.unique(R)}}
    return TB, PF, BT, info


# ------------------------------------------------------------------ multiverse (no bootstrap)
def light(B, spec, rng):
    sc = B.scorer(spec)
    w, tr, te = B.w, B.tr, B.te
    R = sc.top(B.V34)
    pop = mode_w(R[tr], w[tr])
    P1 = post_probs(B, sc, B.L[:, 0], 1, rng, DRAWS_MV)
    P12 = post_probs(B, sc, B.L[:, :2].mean(1), 2, rng, DRAWS_MV)
    M = {"POP": np.full(B.n, pop), "D1": sc.top(B.V[0]), "D12": sc.top(B.V12), "S1": from_P(P1), "S12": from_P(P12)}
    E = Eval(B, sc, R, pop)
    row = {"weights": spec[0], "scale": spec[1], "free_sugar_limit": spec[2], "dominant": (sc.names + ["none"])[int(pop)]}
    for sname, idx in {"test": np.where(te)[0], "all": np.arange(B.n)}.items():
        for k, p in M.items():
            m = E.metrics(p, idx)
            row[f"{sname}_{k}_acc"] = m["accuracy"]
            row[f"{sname}_{k}_bacc"] = m["balanced_accuracy"]
            row[f"{sname}_{k}_kappa"] = m["kappa"]
    return row


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    log(f"NDNS v5 benchmarks | TAB: {V1.TAB} | quick={QUICK} | boot={B_REPS} draws={DRAWS_MAIN}")
    grid = [(wt, s, fs) for wt in V2.WEIGHTS for s in V2.SCALES for fs in V2.FSLIM]
    summary, mv = {}, []
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        I, Arr, DOW, flow = V1.load_block(BL)
        B = V2.Block(I, Arr, DOW, BL["name"])
        log(f"  n = {B.n} (train {B.tr.sum()}, test {B.te.sum()})")
        for spec in (V2.PRIMARY, V2.RECOMMENDED):
            tag = f"{B.name}_{'_'.join(map(str, spec))}"
            t1 = time.time()
            TB, PF, BT, info = full(B, spec, rng)
            TB.round(4).to_csv(f"{OUT}/{tag}_methods.csv", index=False)
            PF.round(4).to_csv(f"{OUT}/{tag}_per_flag.csv", index=False)
            BT.round(4).to_csv(f"{OUT}/{tag}_paired_differences.csv", index=False)
            summary[tag] = {"info": info,
                            "methods_test": TB[TB.set == "test"].drop(columns="set").round(4).to_dict(orient="records"),
                            "methods_all": TB[TB.set == "all"].drop(columns="set").round(4).to_dict(orient="records")}
            log(f"\n  --- {spec}  ({time.time() - t1:.0f}s)  dominant = {info['dominant_priority_train']}, tau = {info['tau_default_unless_confident']}")
            log(TB[TB.set == "test"].drop(columns="set").round(3).to_string(index=False))
            key = BT[(BT.set == "test") & BT.metric.isin(["accuracy", "balanced_accuracy"])]
            log("  paired differences (test years):")
            log(key.round(3).to_string(index=False))
        for k, spec in enumerate(grid):
            r = light(B, spec, rng)
            r["data"] = B.name
            mv.append(r)
            if (k + 1) % 6 == 0:
                log(f"  multiverse {k + 1}/{len(grid)}")
    MV = pd.DataFrame(mv)
    MV.round(4).to_csv(f"{OUT}/MULTIVERSE_v5.csv", index=False)
    rows = []
    for (d,), g in MV.groupby(["data"]):
        for s in ("test", "all"):
            r = {"data": d, "set": s}
            for k in ("D1", "D12", "S1", "S12"):
                r[f"{k}_acc>=POP"] = f"{(g[f'{s}_{k}_acc'] >= g[f'{s}_POP_acc']).sum()}/{len(g)}"
                r[f"{k}_acc-POP_median"] = round(float((g[f'{s}_{k}_acc'] - g[f'{s}_POP_acc']).median()), 3)
            r["D12>D1_bacc"] = f"{(g[f'{s}_D12_bacc'] > g[f'{s}_D1_bacc']).sum()}/{len(g)}"
            r["S1>D1_bacc"] = f"{(g[f'{s}_S1_bacc'] > g[f'{s}_D1_bacc']).sum()}/{len(g)}"
            r["S12>D12_acc"] = f"{(g[f'{s}_S12_acc'] > g[f'{s}_D12_acc']).sum()}/{len(g)}"
            rows.append(r)
    MS = pd.DataFrame(rows)
    MS.to_csv(f"{OUT}/MULTIVERSE_v5_SUMMARY.csv", index=False)
    summary["multiverse_summary"] = MS.to_dict(orient="records")
    json.dump(summary, open(f"{OUT}/v5_summary.json", "w"), indent=1, default=float)
    log("\n================ MULTIVERSE SUMMARY ================")
    log(MS.T.to_string())
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {os.path.abspath(OUT)} (aggregate only, safe to share)")
    open(f"{OUT}/run_log.txt", "w", encoding="utf-8").write("\n".join(LOG))


if __name__ == "__main__":
    main()
