"""Second-recall pilot v2 (DESIGN_v2.md): simulation truth, confidence rule, top-3, subgroups.
python analyse_v2.py -> results/v2_summary.json, results/v2_days_curve.csv, results/v2_subgroups.csv"""
import json
import numpy as np
import pandas as pd
import analyse as A

SEED = 20261210
REPS = 20
DRAWS = 200


WCOL = "weight"


def sev(Vv, flags, age, male):
    S = np.zeros((len(Vv), len(flags)))
    for j, (_, f) in enumerate(flags.iterrows()):
        v = Vv[f.variable].values
        thr = A.ear(f.variable, age, male) if str(f.threshold_women) == "EAR" else \
            np.where(male, float(f.threshold_men), float(f.threshold_women))
        s = (thr - v) / thr if f.direction == "low" else (v - thr) / thr
        S[:, j] = np.clip(s, 0, None) * float(f[WCOL])
    return S


def top_idx(S):
    t = S.argmax(1)
    t[S.max(1) <= 0] = -1
    return t


def main():
    rng = np.random.default_rng(SEED)
    flags = pd.read_csv("flags.csv")
    df = A.load().reset_index(drop=True)
    age, male, w = df.RIDAGEYR.values, df.male.values, df.w.values

    def V(k):
        cols = [c for c in df.columns if c.endswith(f"_{k}")]
        x = df[cols].copy(); x.columns = [c[:-2] for c in cols]
        return A.derive(x)
    V1, V2 = V(1), V(2)
    var = list(V1.columns)
    L1, L2 = np.log1p(V1[var].clip(lower=0).values), np.log1p(V2[var].clip(lower=0).values)
    ok = np.isfinite(L1).all(1) & np.isfinite(L2).all(1)
    df, L1, L2, age, male, w = df[ok].reset_index(drop=True), L1[ok], L2[ok], age[ok], male[ok], w[ok]
    V1, V2 = V1[ok].reset_index(drop=True), V2[ok].reset_index(drop=True)
    n, p = L1.shape
    mean2 = (L1 + L2) / 2
    dev = (L1 - L2) / np.sqrt(2)                       # within-person deviation vectors (log scale)
    sw2 = np.var(dev, axis=0)
    mu = mean2.mean(0)
    sb2 = np.maximum(mean2.var(0) - sw2 / 2, 1e-9)
    lam2 = sb2 / (sb2 + sw2 / 2)
    U = mu + lam2 * (mean2 - mu)                        # usual intake (log scale), "truth" in simulation
    to_df = lambda M: pd.DataFrame(np.expm1(M), columns=var)
    T_true = top_idx(sev(to_df(U), flags, age, male))
    S_true = sev(to_df(U), flags, age, male)
    out = {"n": int(n), "variance_ratio_within_between": dict(zip(var, np.round(sw2 / sb2, 2)))}
    # ---- 1) simulated days: agreement with truth for 1..4 days
    curve = {k: [] for k in (1, 2, 3, 4)}
    top3cov = []
    for r in range(REPS):
        days = []
        for k in range(4):
            donor = rng.integers(0, n, n)
            sign = rng.choice([-1.0, 1.0], n)[:, None]
            days.append(U + sign * dev[donor])
        for k in (1, 2, 3, 4):
            M = np.mean(days[:k], axis=0)
            Tk = top_idx(sev(to_df(M), flags, age, male))
            curve[k].append(np.average(Tk == T_true, weights=w))
            if k == 1:
                S1 = sev(to_df(M), flags, age, male)
                top3 = np.argsort(-S1, axis=1)[:, :3]
                top3cov.append(np.average((top3 == T_true[:, None]).any(1), weights=w))
    out["sim_agreement_with_truth"] = {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                       for k, v in curve.items()}
    out["sim_top3_coverage_1day"] = float(np.mean(top3cov))
    pd.DataFrame({k: v for k, v in curve.items()}).to_csv("results/v2_days_curve.csv", index=False)
    # ---- 2) rules, evaluated in simulation (days drawn around the known usual intake);
    #         thresholds tuned on 2013-16 people, performance on 2017-18 people
    lam1 = sb2 / (sb2 + sw2)
    post_sd = np.sqrt(sb2 * sw2 / (sb2 + sw2))
    train = df.cycle.isin(["H", "I"]).values
    test = ~train
    def agree(dec, m):
        return float(np.average((dec == T_true)[m], weights=w[m]))
    res = {k: [] for k in ["day1_only", "everyone_2_days", "confidence_rule", "margin_rule", "random_same_share",
                           "share_asked_confidence", "share_asked_margin"]}
    for r in range(5):
        d1 = U + rng.choice([-1.0, 1.0], n)[:, None] * dev[rng.integers(0, n, n)]
        d2 = U + rng.choice([-1.0, 1.0], n)[:, None] * dev[rng.integers(0, n, n)]
        S1s = sev(to_df(d1), flags, age, male)
        T1 = top_idx(S1s)
        TM = top_idx(sev(to_df((d1 + d2) / 2), flags, age, male))
        post_mean = mu + lam1 * (d1 - mu)
        conf = np.zeros(n)
        for _ in range(DRAWS // 2):
            conf += top_idx(sev(to_df(post_mean + rng.normal(size=(n, p)) * post_sd), flags, age, male)) == T1
        conf /= DRAWS // 2
        srt = np.sort(S1s, axis=1)
        margin = srt[:, -1] - srt[:, -2]
        ask_c = conf < np.quantile(conf[train], 0.30)
        ask_m = margin < np.quantile(margin[train], 0.30)
        share = float(np.average(ask_c[test], weights=w[test]))
        res["day1_only"].append(agree(T1, test)); res["everyone_2_days"].append(agree(TM, test))
        res["confidence_rule"].append(agree(np.where(ask_c, TM, T1), test))
        res["margin_rule"].append(agree(np.where(ask_m, TM, T1), test))
        res["random_same_share"].append(np.mean([agree(np.where(rng.random(n) < share, TM, T1), test) for _ in range(50)]))
        res["share_asked_confidence"].append(share)
        res["share_asked_margin"].append(float(np.average(ask_m[test], weights=w[test])))
    out["rules_test_2017_18"] = {k: float(np.mean(v)) for k, v in res.items()}
    # calibration of confidence: within deciles, share correct vs mean confidence
    q = pd.qcut(conf, 5, labels=False, duplicates="drop")
    cal = pd.DataFrame({"conf": conf, "correct": (T1 == T_true).astype(float), "q": q, "w": w}).groupby("q").apply(
        lambda g: pd.Series({"mean_conf": np.average(g.conf, weights=g.w), "share_correct": np.average(g.correct, weights=g.w)}))
    cal.to_csv("results/v2_confidence_calibration.csv")
    out["confidence_calibration"] = cal.round(3).to_dict(orient="index")
    # ---- 3) real-data metrics without the cap (v1 comparisons, uncapped)
    T1 = top_idx(sev(V1, flags, age, male))
    TM = top_idx(sev(to_df((L1 + L2) / 2), flags, age, male))
    T2 = top_idx(sev(V2, flags, age, male))
    out["real_day1_vs_day2_uncapped"] = float(np.average(T1 == T2, weights=w))
    out["real_day1_vs_2daymean_uncapped"] = float(np.average(T1 == TM, weights=w))
    out["real_day1_vs_usual(BLUP)"] = float(np.average(T1 == T_true, weights=w))
    # ---- 4) subgroups (real day 1 vs usual; simulated 1-day and 2-day agreement)
    dow1 = df["dow_1"].values
    groups = {"all": np.ones(n, bool), "women 18-44": (~male) & (age <= 44), "adults 65+": age >= 65,
              "day 1 weekend (Fri-Sun)": np.isin(dow1, [1, 6, 7]), "day 1 weekday": ~np.isin(dow1, [1, 6, 7]),
              "women": ~male, "men": male}
    rows = []
    for g, m in groups.items():
        rows.append({"group": g, "n": int(m.sum()), "day1_vs_day2": float(np.average((T1 == T2)[m], weights=w[m])),
                     "day1_vs_usual": float(np.average((T1 == T_true)[m], weights=w[m])),
                     "two_days_vs_usual": float(np.average((TM == T_true)[m], weights=w[m]))})
    SG = pd.DataFrame(rows)
    SG.to_csv("results/v2_subgroups.csv", index=False)
    out["subgroups"] = SG.round(3).to_dict(orient="records")
    # true top-priority distribution
    names = list(flags.flag) + ["none"]
    out["true_top_distribution"] = {names[i]: round(float(np.average(T_true == (i if i < len(flags) else -1), weights=w)), 3)
                                    for i in range(len(flags) + 1)}
    # hypotheses
    a = out["sim_agreement_with_truth"]
    rr = out["rules_test_2017_18"]
    out["H5"] = a[1][0] < 0.60 and (a[2][0] - a[1][0]) >= 0.15
    gain_all = rr["everyone_2_days"] - rr["day1_only"]
    out["H6"] = (rr["confidence_rule"] - rr["day1_only"] >= gain_all / 2) and (rr["confidence_rule"] - rr["random_same_share"] >= 0.03)
    out["H7"] = out["sim_top3_coverage_1day"] >= 0.80
    json.dump(out, open(f"results/v2_summary{'' if WCOL == 'weight' else '_' + WCOL}.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        WCOL = sys.argv[1]
    main()
