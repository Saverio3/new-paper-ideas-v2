"""
NDNS second-day study - v2 robustness & extensions (DESIGN_NDNS_v2.md).
Needs ndns_second_day.py in the same folder. Runs LOCALLY; writes ONLY aggregate results to ./ndns_results_v2/.

    python ndns_second_day_v2.py "C:\\path\\to\\UKDA-6533-tab"            # full (~15-40 min)
    python ndns_second_day_v2.py "C:\\path\\to\\UKDA-6533-tab" --quick    # check (~2-4 min)

What it adds:
 1. Scoring multiverse: 3 weightings x 4 severity scales x 2 free-sugar limits = 24 scoring rules
 2. Clinical-impact metrics: is the day-1 goal a real problem? how much less important is it?
 3. Adaptive goal sets: give each patient as many goals as needed to be 80% / 90% sure
 4. Learned "ask for a second day" rule (trained on early years, tested on later years)
 5. Under-reporter sensitivity (Goldberg EI:BMR), second-day timing (weekday vs weekend)
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1

OUT = "ndns_results_v2"
os.makedirs(OUT, exist_ok=True)
QUICK = V1.QUICK
SEED = 20261211
LOG = []
DER, ATOMS, derive, wavg, cluster_boot = V1.DER, V1.ATOMS, V1.derive, V1.wavg, V1.cluster_boot
DRAWS = 30 if QUICK else 80
B_REPS = 50 if QUICK else 400


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ------------------------------------------------------------------ flags and scoring rules
BASE = [("fibre_low", "fibre_g", "low", 30), ("fruitveg_low", "fv_portions", "low", 5),
        ("redmeat_high", "redmeat_g", "high", 70), ("freesug_high", "freesug_pct", "high", "FS"),
        ("satfat_high", "satfat_pct", "high", 10), ("sodium_high", "sodium_mg", "high", 2400),
        ("protein_low", "protein_gkg", "low", 0.75), ("calcium_low", "calcium_mg", "low", "UKCA"),
        ("iron_low", "iron_mg", "low", "UKFE"), ("alcohol_high", "alcohol_g", "high", 16)]
WEIGHTS = {  # see DESIGN_NDNS_v2.md for sources
    "equal": dict.fromkeys([b[0] for b in BASE], 1),
    "evidence": {"fibre_low": 2, "fruitveg_low": 3, "redmeat_high": 2, "freesug_high": 2, "satfat_high": 2,
                 "sodium_high": 3, "protein_low": 1, "calcium_low": 1, "iron_low": 1, "alcohol_high": 2},
    "gbd": {"fibre_low": 3, "fruitveg_low": 3, "redmeat_high": 2, "freesug_high": 1, "satfat_high": 1,
            "sodium_high": 3, "protein_low": 1, "calcium_low": 1, "iron_low": 1, "alcohol_high": 2}}
SCALES = ["rel", "relcap", "std", "pct"]
FSLIM = [5, 10]
PRIMARY = ("equal", "rel", 5)          # = v1 primary (continuity)
RECOMMENDED = ("evidence", "std", 5)   # pre-specified in DESIGN_NDNS_v2.md before running


class Scorer:
    def __init__(self, weights, scale, fs, age, male, refV):
        self.names = [b[0] for b in BASE]
        self.idx = np.array([DER.index(b[1]) for b in BASE])
        self.low = np.array([b[2] == "low" for b in BASE])
        self.T = np.column_stack([V1.thr(fs if b[3] == "FS" else b[3], age, male) for b in BASE])
        self.w = np.array([WEIGHTS[weights][n] for n in self.names], float)
        self.scale = scale
        R = refV[:, self.idx]
        self.sd = R.std(0) + 1e-9
        self.sorted = [np.sort(R[:, j]) for j in range(len(BASE))]

    def sev(self, V):
        X = V[:, self.idx]
        gap = np.where(self.low, self.T - X, X - self.T)
        on = gap > 0
        if self.scale == "rel":
            s = gap / self.T
        elif self.scale == "relcap":
            s = np.minimum(gap / self.T, 1.0)
        elif self.scale == "std":
            s = gap / self.sd
        else:  # pct: how unusual the value is in the UK population (only if past the limit)
            s = np.column_stack([np.searchsorted(self.sorted[j], X[:, j]) / len(self.sorted[j]) for j in range(X.shape[1])])
            s = np.where(self.low, 1 - s, s) + 1e-6
        return np.where(on, s, 0.0) * self.w

    def top(self, V):
        S = self.sev(V)
        t = S.argmax(1)
        t[S.max(1) <= 0] = -1
        return t


def schofield_bmr_mj(age, male, bw):
    m = np.where(age < 30, 0.063 * bw + 2.896, np.where(age < 60, 0.048 * bw + 3.653, 0.049 * bw + 2.459))
    f = np.where(age < 30, 0.062 * bw + 2.036, np.where(age < 60, 0.034 * bw + 3.538, 0.038 * bw + 2.755))
    return np.where(male, m, f)


def logit_fit(X, y, w, l2=1e-3, it=50):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b))
        g = X.T @ (w * (y - p)) - l2 * b
        H = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def logit_pred(b, X):
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X)), X]) @ b)))


# ------------------------------------------------------------------ core
class Block:
    def __init__(self, I, Arr, DOW, name):
        self.I, self.Arr, self.DOW, self.name = I, Arr, DOW, name
        self.n = len(I)
        self.age, self.male, self.w, self.bw = I.age.values, I.male.values, I.w.values, I.bw.values
        self.V = [derive(Arr[:, k], self.bw) for k in range(4)]
        self.V12 = derive(Arr[:, :2].mean(1), self.bw)
        self.V34 = derive(Arr[:, 2:].mean(1), self.bw)
        self.V4 = derive(Arr.mean(1), self.bw)
        self.L = np.log1p(np.clip(np.stack(self.V, 1), 0, None))
        self.mean_i = self.L.mean(1)
        self.dev = (self.L - self.mean_i[:, None, :]) * np.sqrt(4 / 3)
        self.pool = self.dev.reshape(-1, self.L.shape[2])
        self.tr = I.train.values.astype(bool)
        self.te = ~self.tr

    def comps(self, m):
        sw2 = (self.dev[m] ** 2).reshape(-1, self.L.shape[2]).mean(0)
        mu = self.mean_i[m].mean(0)
        sb2 = np.maximum(self.mean_i[m].var(0) - sw2 / 4, 1e-9)
        return mu, sb2, sw2

    def scorer(self, spec):
        return Scorer(spec[0], spec[1], spec[2], self.age, self.male, self.V4)


def posterior_draws_top(B, sc, L1, rng, draws):
    """for each person: draws of the 'usual intake' top flag, from day-1 only (train-set shrinkage)"""
    mu, sb2, sw2 = B.comps(B.tr)
    lam = sb2 / (sb2 + sw2)
    psd = np.sqrt(sb2 * sw2 / (sb2 + sw2))
    pm = mu + lam * (L1 - mu)
    K = len(BASE)
    P = np.zeros((len(L1), K + 1))
    for _ in range(draws):
        t = sc.top(np.expm1(pm + rng.normal(size=pm.shape) * psd))
        P[np.arange(len(t)), np.where(t < 0, K, t)] += 1
    return P / draws


def metrics(B, spec, rng, sim_reps=4, deep=False):
    sc = B.scorer(spec)
    w, te, tr = B.w, B.te, B.tr
    T1, T2 = sc.top(B.V[0]), sc.top(B.V[1])
    T12, R = sc.top(B.V12), sc.top(B.V34)
    SR = sc.sev(B.V34)
    S1 = sc.sev(B.V[0])
    K = len(BASE)
    out = {"weights": spec[0], "scale": spec[1], "free_sugar_limit": spec[2]}
    out["day1_vs_ref34"] = wavg(T1 == R, w)
    out["days12_vs_ref34"] = wavg(T12 == R, w)
    out["gain"] = out["days12_vs_ref34"] - out["day1_vs_ref34"]
    out["day1_vs_day2"] = wavg(T1 == T2, w)
    dist = np.array([wavg(R == j, w) for j in range(K)] + [wavg(R == -1, w)])
    out["most_common_top"] = (sc.names + ["none"])[int(dist.argmax())]
    out["most_common_top_share"] = float(dist.max())
    t3 = np.argsort(-S1, 1)[:, :3]
    pos = np.take_along_axis(S1, t3, 1) > 0
    out["top3_coverage"] = wavg(((t3 == R[:, None]) & pos).any(1) | ((R == -1) & (T1 == -1)), w)

    # clinical impact of a wrong day-1 choice (judged against days 3+4)
    best = SR.max(1)
    chosen = np.where(T1 >= 0, SR[np.arange(B.n), np.clip(T1, 0, None)], 0.0)
    chosen12 = np.where(T12 >= 0, SR[np.arange(B.n), np.clip(T12, 0, None)], 0.0)
    has = best > 0
    rk = (-SR).argsort(1).argsort(1)   # rank of each flag in the reference (0 = top)
    in3 = np.where(T1 >= 0, rk[np.arange(B.n), np.clip(T1, 0, None)] < 3, False) & (chosen > 0)
    in3_12 = np.where(T12 >= 0, rk[np.arange(B.n), np.clip(T12, 0, None)] < 3, False) & (chosen12 > 0)
    out["day1_goal_not_a_problem_in_ref"] = wavg((chosen <= 0)[has], w[has])
    out["days12_goal_not_a_problem_in_ref"] = wavg((chosen12 <= 0)[has], w[has])
    out["day1_goal_in_ref_top3"] = wavg(in3[has], w[has])
    out["days12_goal_in_ref_top3"] = wavg(in3_12[has], w[has])
    out["day1_goal_importance_vs_best_(median_ratio)"] = float(np.median((chosen / np.where(has, best, 1))[has]))
    out["days12_goal_importance_vs_best_(median_ratio)"] = float(np.median((chosen12 / np.where(has, best, 1))[has]))
    # confidence rule (30 %) on real holdout, test years
    P1 = posterior_draws_top(B, sc, B.L[:, 0], rng, DRAWS)
    conf = P1[np.arange(B.n), np.where(T1 < 0, K, T1)] + rng.uniform(0, 1e-6, B.n)
    ask = conf < np.quantile(conf[tr], 0.3)
    sh = wavg(ask[te], w[te])
    nob, evr = wavg((T1 == R)[te], w[te]), wavg((T12 == R)[te], w[te])
    rule = wavg((np.where(ask, T12, T1) == R)[te], w[te])
    rnd = np.mean([wavg((np.where(rng.random(B.n) < sh, T12, T1) == R)[te], w[te]) for _ in range(100)])
    out.update({"rule_share_asked": sh, "rule_nobody": nob, "rule_everyone": evr, "rule_conf": rule, "rule_random": rnd,
                "rule_share_of_gain": (rule - nob) / (evr - nob) if evr > nob else np.nan})
    # simulation (truth known)
    mu, sb2, sw2 = B.comps(np.ones(B.n, bool))
    U = mu + sb2 / (sb2 + sw2 / 4) * (B.mean_i - mu)
    TU = sc.top(np.expm1(U))
    c1, c2 = [], []
    for _ in range(sim_reps):
        d = [U + rng.choice([-1.0, 1.0], B.n)[:, None] * B.pool[rng.integers(0, len(B.pool), B.n)] for _ in range(2)]
        c1.append(wavg(sc.top(np.expm1(d[0])) == TU, w)); c2.append(wavg(sc.top(np.expm1((d[0] + d[1]) / 2)) == TU, w))
    out["sim_1day"], out["sim_2days"] = float(np.mean(c1)), float(np.mean(c2))
    if not deep:
        return out

    # ---------------- deep extras (primary + recommended only)
    ex = {}
    # bootstrap CIs on the main numbers
    def bf(i):
        a = wavg((T1 == R)[i], w[i]); b = wavg((T12 == R)[i], w[i])
        h = has[i]
        return [a, b, b - a, wavg((chosen <= 0)[i][h], w[i][h])]
    lo, hi = cluster_boot(bf, B.I.psu.values, rng, B_REPS)
    ex["CI95_[day1,days12,gain,day1_goal_not_a_problem]"] = [[round(a, 4), round(b, 4)] for a, b in zip(lo, hi)]
    # adaptive goal sets (calibrated on train, judged on test against days 3+4)
    order = np.argsort(-P1, 1)
    cum = np.cumsum(np.take_along_axis(P1, order, 1), 1)
    Rc = np.where(R < 0, K, R)
    rank_true = (order == Rc[:, None]).argmax(1)

    def set_for(tau):
        size = (cum < tau).sum(1) + 1
        return np.minimum(size, K + 1)
    rows = []
    for target in [0.7, 0.8, 0.9]:
        best_tau = None
        for tau in np.linspace(0.05, 0.999, 120):
            if wavg((rank_true < set_for(tau))[tr], w[tr]) >= target:
                best_tau = tau
                break
        if best_tau is None:
            best_tau = 0.999
        size = set_for(best_tau)
        rows.append({"target_coverage": target, "tau": round(best_tau, 3), "test_coverage": wavg((rank_true < size)[te], w[te]),
                     "mean_goals": wavg(size[te], w[te]), "share_needing_1_goal": wavg((size == 1)[te], w[te]),
                     "share_needing_4plus": wavg((size >= 4)[te], w[te])})
    for k in (1, 2, 3, 4):
        tk = np.argsort(-S1, 1)[:, :k]
        rows.append({"target_coverage": f"fixed top-{k}", "test_coverage": wavg(((tk == R[:, None]).any(1) | (R == -1))[te], w[te]),
                     "mean_goals": k})
    AG = pd.DataFrame(rows)
    AG.to_csv(f"{OUT}/{B.name}_{'_'.join(map(str, spec))}_adaptive_goal_sets.csv", index=False)
    ex["adaptive_goal_sets"] = AG.round(3).to_dict(orient="records")
    # learned ask-rule: predict "day-1 top matches days 3+4" from day-1 features (train years -> test years)
    srt = np.sort(S1, 1)
    kz = (B.Arr[:, 0, 0] - np.average(B.Arr[:, 0, 0], weights=w)) / B.Arr[:, 0, 0].std()
    wkend = np.isin(B.DOW[:, 0], ["friday", "saturday", "sunday"]).astype(float)
    X = np.column_stack([conf, srt[:, -1] - srt[:, -2], (S1 > 0).sum(1), kz, np.abs(kz), B.age / 100, B.male, wkend,
                         P1.max(1), -(P1 * np.log(P1 + 1e-12)).sum(1)])
    Xm, Xs = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - Xm) / Xs
    b = logit_fit(Z[tr], (T1 == R)[tr].astype(float), w[tr])
    p = logit_pred(b, Z)
    rows = []
    for q in [0.2, 0.3, 0.4, 0.5]:
        a_l = p < np.quantile(p[tr], q)
        a_c = conf < np.quantile(conf[tr], q)
        rows.append({"target_share": q, "asked_learned": wavg(a_l[te], w[te]), "acc_learned": wavg((np.where(a_l, T12, T1) == R)[te], w[te]),
                     "asked_conf": wavg(a_c[te], w[te]), "acc_conf": wavg((np.where(a_c, T12, T1) == R)[te], w[te]),
                     "nobody": nob, "everyone": evr})
    LR = pd.DataFrame(rows)
    LR.to_csv(f"{OUT}/{B.name}_{'_'.join(map(str, spec))}_learned_rule.csv", index=False)
    ex["learned_rule"] = LR.round(4).to_dict(orient="records")
    # AUC of predicted correctness on test
    def auc(score, y, ww):
        o = np.argsort(score); s, yy, wq = score[o], y[o], ww[o]
        pos, neg = wq * yy, wq * (1 - yy)
        cneg = np.cumsum(neg)
        return float((pos * (cneg - neg / 2)).sum() / (pos.sum() * neg.sum()))
    yt = (T1 == R)[te].astype(float)
    ex["AUC_test_learned"] = auc(p[te], yt, w[te])
    ex["AUC_test_confidence"] = auc(conf[te], yt, w[te])
    # under-reporting sensitivity (Goldberg, EI:BMR over 4 days < 1.10 excluded)
    ratio = B.Arr[:, :, 0].mean(1) * 0.004184 / schofield_bmr_mj(B.age, B.male, B.bw)
    ok = ratio >= 1.10
    ex["underreporters_excluded_share"] = wavg(~ok, w)
    ex["plausible_reporters"] = {"n": int(ok.sum()), "day1_vs_ref34": wavg((T1 == R)[ok], w[ok]),
                                 "days12_vs_ref34": wavg((T12 == R)[ok], w[ok]), "day1_vs_day2": wavg((T1 == T2)[ok], w[ok])}
    # second-day timing: is a weekend second day more useful?
    wk2 = np.isin(B.DOW[:, 1], ["friday", "saturday", "sunday"])
    wk1 = np.isin(B.DOW[:, 0], ["friday", "saturday", "sunday"])
    tim = []
    for g, m in {"day1 weekday, day2 weekday": ~wk1 & ~wk2, "day1 weekday, day2 Fri-Sun": ~wk1 & wk2,
                 "day1 Fri-Sun, day2 weekday": wk1 & ~wk2, "day1 Fri-Sun, day2 Fri-Sun": wk1 & wk2}.items():
        if m.sum() >= 30:
            tim.append({"pattern": g, "n": int(m.sum()), "day1_vs_ref34": wavg((T1 == R)[m], w[m]),
                        "days12_vs_ref34": wavg((T12 == R)[m], w[m])})
    ex["second_day_timing"] = pd.DataFrame(tim).round(3).to_dict(orient="records")
    out["deep"] = ex
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    log(f"NDNS second-day v2 | TAB: {V1.TAB} | quick={QUICK}")
    grid = [(wt, sc, fs) for wt in WEIGHTS for sc in SCALES for fs in FSLIM]
    rows, deep = [], {}
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        try:
            I, Arr, DOW, flow = V1.load_block(BL)
        except Exception as e:
            log(f"  FAILED: {type(e).__name__}: {e}")
            continue
        B = Block(I, Arr, DOW, BL["name"])
        log(f"  n = {B.n}  (train {B.tr.sum()}, test {B.te.sum()})")
        for k, spec in enumerate(grid):
            isdeep = spec in (PRIMARY, RECOMMENDED)
            m = metrics(B, spec, rng, sim_reps=2 if QUICK else 4, deep=isdeep)
            m["data"] = B.name
            if isdeep:
                deep[f"{B.name}|{'_'.join(map(str, spec))}"] = m.pop("deep")
            rows.append(m)
            log(f"  [{k + 1:2d}/{len(grid)}] {spec}: day1 {m['day1_vs_ref34']:.3f} -> days1+2 {m['days12_vs_ref34']:.3f} "
                f"(gain {m['gain']:+.3f}); top goal '{m['most_common_top']}' {m['most_common_top_share']:.0%}; "
                f"rule gets {m['rule_share_of_gain']:.0%} of gain asking {m['rule_share_asked']:.0%}")
    G = pd.DataFrame(rows)
    cols = ["data", "weights", "scale", "free_sugar_limit"] + [c for c in G.columns if c not in
                                                               ("data", "weights", "scale", "free_sugar_limit")]
    G = G[cols]
    G.round(4).to_csv(f"{OUT}/MULTIVERSE_24_scoring_rules.csv", index=False)
    json.dump(deep, open(f"{OUT}/DEEP_primary_and_recommended.json", "w"), indent=1, default=float)
    # summary across the multiverse
    S = []
    for d, g in G.groupby("data"):
        S.append({"data": d, "n_rules": len(g),
                  "gain>0 in": f"{(g.gain > 0).sum()}/{len(g)}",
                  "gain_median[min,max]": f"{g.gain.median():.3f} [{g.gain.min():.3f}, {g.gain.max():.3f}]",
                  "day1_median[min,max]": f"{g.day1_vs_ref34.median():.3f} [{g.day1_vs_ref34.min():.3f}, {g.day1_vs_ref34.max():.3f}]",
                  "sim_gain_median": f"{(g.sim_2days - g.sim_1day).median():.3f}",
                  "rule>=50%_of_gain in": f"{(g.rule_share_of_gain >= 0.5).sum()}/{len(g)}",
                  "rule_beats_random in": f"{(g.rule_conf > g.rule_random).sum()}/{len(g)}",
                  "max_dominance_share_median": f"{g.most_common_top_share.median():.2f}",
                  "day1_goal_not_a_problem_median": f"{g.day1_goal_not_a_problem_in_ref.median():.3f}",
                  "day1_goal_in_ref_top3_median": f"{g.day1_goal_in_ref_top3.median():.3f}"})
    SD = pd.DataFrame(S)
    SD.to_csv(f"{OUT}/MULTIVERSE_SUMMARY.csv", index=False)
    log("\n================ MULTIVERSE SUMMARY ================")
    log(SD.T.to_string())
    log("\n================ PRIMARY / RECOMMENDED (deep) ================")
    for k, v in deep.items():
        log(f"\n{k}")
        log(f"  CI: {v['CI95_[day1,days12,gain,day1_goal_not_a_problem]']}")
        for r in v["adaptive_goal_sets"]:
            log(f"  goal sets: {r}")
        log(f"  AUC learned {v['AUC_test_learned']:.3f} vs confidence {v['AUC_test_confidence']:.3f}")
        log(f"  under-reporters excluded {v['underreporters_excluded_share']:.1%}: {v['plausible_reporters']}")
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {os.path.abspath(OUT)} (aggregate only, safe to share)")
    open(f"{OUT}/run_log.txt", "w", encoding="utf-8").write("\n".join(LOG))


if __name__ == "__main__":
    main()
