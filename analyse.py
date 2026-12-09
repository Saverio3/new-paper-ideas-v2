"""Second-recall pilot (DESIGN.md). python analyse.py -> results/summary.json, results/*.csv"""
import json
import numpy as np
import pandas as pd

D = "data/nhanes/"
CYC = ["H", "I", "J"]
SEED = 20261210


def rd(comp, c):
    return pd.read_parquet(f"{D}{comp}_{c}.parquet")


def ear(var, age, male):
    if var == "calcium_mg":
        return np.where(male, np.where(age > 70, 1000, 800), np.where(age > 50, 1000, 800))
    if var == "iron_mg":
        return np.where(male, 6.0, np.where(age > 50, 5.0, 8.1))
    raise ValueError(var)


def day_vars(c, k, wt):
    t = rd(f"DR{k}TOT", c)
    f = rd(f"FPED_DR{k}TOT", c)
    p = f"DR{k}T"
    x = pd.DataFrame({"SEQN": t["SEQN"], "ok": t[f"DR{k}DRSTZ"] == 1, "dow": t.get(f"DR{k}DAY"),
                      "kcal": t[f"{p}KCAL"], "fibre": t[f"{p}FIBE"], "sfat": t[f"{p}SFAT"], "sodium_mg": t[f"{p}SODI"],
                      "protein": t[f"{p}PROT"], "calcium_mg": t[f"{p}CALC"], "iron_mg": t[f"{p}IRON"],
                      "alcohol_g": t[f"{p}ALCO"]})
    x = x.merge(pd.DataFrame({"SEQN": f["SEQN"], "fv": f[f"{p}_F_TOTAL"] + f[f"{p}_V_TOTAL"] + f[f"{p}_V_LEGUMES"],
                              "wg": f[f"{p}_G_WHOLE"], "addsug": f[f"{p}_ADD_SUGARS"]}), on="SEQN", how="left")
    x = x.merge(wt, on="SEQN", how="left")
    num = x.columns.drop(["SEQN", "ok", "dow"])
    x[num] = x[num].where(x[num].abs() > 1e-9, 0.0)
    return x


def derive(x):
    k = x["kcal"].clip(lower=1)
    return pd.DataFrame({"fibre_per1000": x["fibre"] / (k / 1000), "fruitveg_cup": x["fv"], "wholegrain_oz": x["wg"],
                         "addsugar_pct": 100 * x["addsug"] * 16 / k, "satfat_pct": 100 * x["sfat"] * 9 / k,
                         "sodium_mg": x["sodium_mg"], "protein_gkg": x["protein"] / x["BMXWT"],
                         "calcium_mg": x["calcium_mg"], "iron_mg": x["iron_mg"], "alcohol_g": x["alcohol_g"]},
                        index=x.index)


def load():
    rows = []
    for c in CYC:
        demo = rd("DEMO", c)[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDEXPRG", "SDMVPSU", "SDMVSTRA"]]
        w2 = rd("DR2TOT", c)[["SEQN", "WTDR2D"]]
        bmx = rd("BMX", c)[["SEQN", "BMXWT"]]
        d1, d2 = day_vars(c, 1, bmx), day_vars(c, 2, bmx)
        m = demo.merge(w2, on="SEQN").merge(d1.add_suffix("_1").rename(columns={"SEQN_1": "SEQN"}), on="SEQN")
        m = m.merge(d2.add_suffix("_2").rename(columns={"SEQN_2": "SEQN"}), on="SEQN")
        m = m[(m.RIDAGEYR >= 20) & m.ok_1 & m.ok_2 & ~(m.RIDEXPRG == 1) & (m.WTDR2D > 0) & m.BMXWT_1.notna()]
        m["cycle"] = c
        rows.append(m)
    df = pd.concat(rows, ignore_index=True)
    df["w"] = df["WTDR2D"] / len(CYC)
    df["male"] = df.RIAGENDR == 1
    return df


def severity(V, flags, age, male):
    S = pd.DataFrame(index=V.index)
    for _, f in flags.iterrows():
        v = V[f.variable].values
        if str(f.threshold_women) == "EAR":
            thr = ear(f.variable, age, male)
        else:
            thr = np.where(male, float(f.threshold_men), float(f.threshold_women))
        if f.direction == "low":
            s = np.clip((thr - v) / thr, 0, 1)
        else:
            s = np.clip((v - thr) / thr, 0, 1)
        S[f.flag] = s * float(f.weight)
    return S


def top(S):
    t = S.idxmax(axis=1)
    t[S.max(axis=1) <= 0] = "none"
    return t


def top3(S):
    return S.apply(lambda r: frozenset(r[r > 0].sort_values(ascending=False).index[:3]), axis=1)


def wmean(x, w):
    return float(np.average(np.asarray(x, float), weights=w))


def shrink(df, var_fn):
    """BLUP of usual intake per derived variable from two days (pooled within/between variances)"""
    V1, V2 = var_fn(1), var_fn(2)
    out = pd.DataFrame(index=df.index)
    for col in V1.columns:
        a, b = V1[col].astype(float), V2[col].astype(float)
        mean2 = (a + b) / 2
        sw2 = np.nanmean((a - b) ** 2) / 2
        sb2 = max(np.nanvar(mean2) - sw2 / 2, 1e-9)
        lam = sb2 / (sb2 + sw2 / 2)
        mu = np.nanmean(mean2)
        out[col] = mu + lam * (mean2 - mu)
    return out


def main():
    rng = np.random.default_rng(SEED)
    flags = pd.read_csv("flags.csv")
    df = load()
    age, male = df.RIDAGEYR.values, df.male.values

    def V(k):
        cols = [c for c in df.columns if c.endswith(f"_{k}")]
        x = df[cols].copy(); x.columns = [c[:-2] for c in cols]
        return derive(x)

    def Vmean():
        cols = [c[:-2] for c in df.columns if c.endswith("_1")]
        x = pd.DataFrame({c: (df[f"{c}_1"] + df[f"{c}_2"]) / 2 if pd.api.types.is_numeric_dtype(df[f"{c}_1"]) else df[f"{c}_1"]
                          for c in cols})
        return derive(x)
    S1, S2, SM = severity(V(1), flags, age, male), severity(V(2), flags, age, male), severity(Vmean(), flags, age, male)
    SB = severity(shrink(df, V), flags, age, male)
    T1, T2, TM, TB = top(S1), top(S2), top(SM), top(SB)
    w = df.w.values
    out = {"n": len(df), "by_cycle": df.cycle.value_counts().to_dict()}
    out["A_day1_vs_day2"] = wmean(T1 == T2, w)
    out["B_day1_vs_mean"] = wmean(T1 == TM, w)
    out["C_day1_vs_corrected"] = wmean(T1 == TB, w)
    out["C_mean_vs_corrected"] = wmean(TM == TB, w)
    j = [len(a & b) / max(len(a | b), 1) for a, b in zip(top3(S1), top3(S2))]
    out["top3_jaccard_day1_day2"] = wmean(j, w)
    # Cohen's kappa day1 vs day2
    cats = sorted(set(T1) | set(T2))
    po = out["A_day1_vs_day2"]
    pe = sum(wmean(T1 == c, w) * wmean(T2 == c, w) for c in cats)
    out["kappa_day1_day2"] = (po - pe) / (1 - pe)
    # bootstrap CIs (person-level)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(df), len(df))
        bs.append([wmean((T1 == T2).values[i], w[i]), wmean((T1 == TM).values[i], w[i]), wmean((T1 == TB).values[i], w[i])])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    out["CI_A_B_C"] = [[float(lo[k]), float(hi[k])] for k in range(3)]
    # distribution of top priorities
    dist = pd.DataFrame({"day1": pd.Series(w, index=df.index).groupby(T1).sum() / w.sum(),
                         "day2": pd.Series(w, index=df.index).groupby(T2).sum() / w.sum(),
                         "corrected": pd.Series(w, index=df.index).groupby(TB).sum() / w.sum()}).fillna(0)
    dist.round(3).to_csv("results/top_priority_distribution.csv")
    # per-flag: flagged day1 vs day2 agreement; flip rate of top priority by day-1 top flag
    pf = []
    for f in flags.flag:
        a, b = S1[f] > 0, S2[f] > 0
        pf.append({"flag": f, "prev_day1": wmean(a, w), "prev_day2": wmean(b, w), "agree": wmean(a == b, w),
                   "top_flip_rate_if_day1_top": (wmean((T1 != TB)[T1 == f], w[(T1 == f).values]) if (T1 == f).sum() > 30 else np.nan),
                   "n_day1_top": int((T1 == f).sum())})
    PF = pd.DataFrame(pf)
    PF.to_csv("results/per_flag.csv", index=False)
    # systematic differences day 1 vs day 2
    out["mean_kcal_day1_day2"] = [wmean(df.kcal_1, w), wmean(df.kcal_2, w)]
    # decision rule: margin between top-1 and top-2 day-1 severities
    srt = np.sort(S1.values, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    train = df.cycle.isin(["H", "I"]).values
    test = ~train
    tau = float(np.quantile(margin[train], 0.30))
    ask = margin < tau
    final = np.where(ask, TM.values, T1.values)
    out["rule_tau"] = tau
    out["rule_test_share_asked"] = wmean(ask[test], w[test])
    out["rule_test_agree_day1_only"] = wmean((T1 == TB).values[test], w[test])
    out["rule_test_agree_with_rule"] = wmean((final == TB.values)[test], w[test])
    out["rule_test_agree_everyone_2days"] = wmean((TM == TB).values[test], w[test])
    # random-30% comparison (is the margin rule better than asking a random 30 %?)
    rnd = []
    for _ in range(200):
        a2 = rng.random(len(df)) < out["rule_test_share_asked"]
        f2 = np.where(a2, TM.values, T1.values)
        rnd.append(wmean((f2 == TB.values)[test], w[test]))
    out["rule_test_agree_random_same_share"] = float(np.mean(rnd))
    # hypotheses
    episodic = ["alcohol_high", "wholegrain_low", "fruitveg_low"]
    spread = ["sodium_high", "satfat_high"]
    ag = PF.set_index("flag")["agree"]
    out["H1"] = out["B_day1_vs_mean"] < 0.70
    out["H2"] = out["A_day1_vs_day2"] < 0.60
    out["H3_gain_points"] = 100 * (out["rule_test_agree_with_rule"] - out["rule_test_agree_day1_only"])
    out["H3"] = out["H3_gain_points"] >= 10
    out["H4_episodic_agree"] = float(ag[episodic].mean())
    out["H4_spread_agree"] = float(ag[spread].mean())
    out["H4"] = out["H4_episodic_agree"] < out["H4_spread_agree"]
    if (out["H1"] or out["H2"]) and out["H3"]:
        v = "GO"
    elif out["B_day1_vs_mean"] >= 0.80:
        v = "INFORMATIVE (one day is enough)"
    elif out["H1"] or out["H2"]:
        v = "PARTIAL (second day matters, rule gains < 10 points)"
    else:
        v = "WEAK"
    out["verdict"] = v
    json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    print(dist.round(3))
    print(PF.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
