"""
NDNS second-day study - v3 "last gaps" run:
  1. chance-corrected agreement (Cohen's kappa) of day-1 and days-1+2 priorities vs days 3+4, with CIs
  2. clinic-like subgroups: BMI >= 30 / 25-30 / < 25, diabetes, diabetes medication, BP medication,
     lipid-lowering medication (raw NDNS codes reported; 1 = yes in NatCen coding - checked in output)
  3. "per 100 patients" numbers for the abstract
Needs ndns_second_day.py and ndns_second_day_v2.py in the same folder. Aggregate output only -> ./ndns_results_v3/

    python ndns_v3_gaps.py "C:\\path\\to\\UKDA-6533-tab"  [--quick]
"""
import os, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1
import ndns_second_day_v2 as V2

OUT = "ndns_results_v3"
os.makedirs(OUT, exist_ok=True)
B_REPS = 50 if V1.QUICK else 400
EXTRA = ["bmival", "bmival2", "bmival_r", "BMI_Combined_r", "Diabetes", "DiabetesY11", "AntiDiabM2",
         "bpmedd2", "bpmedd", "lipid2", "lipid"]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def extra_vars(BL, ids):
    rows = []
    for P in BL["parts"]:
        d = V1.rd(P["indiv"], ["seriali"] + EXTRA)
        d["id"] = V1.sid(d["seriali"])
        rows.append(d.drop(columns=["seriali"]))
    X = pd.concat(rows, ignore_index=True).drop_duplicates("id").set_index("id")
    X = X.reindex(ids)
    num = lambda c: pd.to_numeric(X[c], errors="coerce") if c in X.columns else pd.Series(np.nan, index=X.index)
    bmi = pd.Series(np.nan, index=X.index)
    for c in ["bmival", "bmival2", "bmival_r", "BMI_Combined_r"]:
        bmi = bmi.fillna(num(c).where(lambda v: (v >= 12) & (v <= 80)))
    pick = lambda cs: next((num(c) for c in cs if c in X.columns and num(c).notna().any()), pd.Series(np.nan, index=X.index))
    out = pd.DataFrame({"bmi": bmi.values,
                        "diab": pick(["DiabetesY11", "Diabetes"]).where(lambda v: v > 0).values,
                        "diabmed": pick(["AntiDiabM2"]).where(lambda v: v >= 0).values,
                        "bpmed": pick(["bpmedd2", "bpmedd"]).where(lambda v: v >= 0).values,
                        "lipid": pick(["lipid2", "lipid"]).where(lambda v: v >= 0).values})
    codes = {c: out[c].value_counts(dropna=False).sort_index().to_dict() for c in ["diab", "diabmed", "bpmed", "lipid"]}
    return out, codes


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261213)
    log(f"NDNS v3 gaps | TAB: {V1.TAB} | quick={V1.QUICK}")
    res = {}
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        try:
            I, Arr, DOW, flow = V1.load_block(BL)
        except Exception as e:
            log(f"  FAILED: {type(e).__name__}: {e}")
            continue
        B = V2.Block(I, Arr, DOW, BL["name"])
        X, codes = extra_vars(BL, I.id.values)
        log(f"  n={B.n}; BMI available {X.bmi.notna().mean():.0%}; raw code counts: {codes}")
        w = B.w
        r = {"n": B.n, "raw_code_counts_(1=yes,2=no in NatCen coding)": {k: {str(a): int(b) for a, b in v.items()}
                                                                       for k, v in codes.items()}}
        for spec in [V2.PRIMARY, V2.RECOMMENDED]:
            sc = B.scorer(spec)
            T1, T12, R = sc.top(B.V[0]), sc.top(B.V12), sc.top(B.V34)
            SR = sc.sev(B.V34)
            best = SR.max(1)
            has = best > 0
            ch1 = np.where(T1 >= 0, SR[np.arange(B.n), np.clip(T1, 0, None)], 0) <= 0
            ch12 = np.where(T12 >= 0, SR[np.arange(B.n), np.clip(T12, 0, None)], 0) <= 0
            key = "_".join(map(str, spec))

            def stats(m):
                m = m & np.isfinite(w)
                if m.sum() < 30:
                    return None
                hm = m & has
                return {"n": int(m.sum()), "day1_vs_ref34": V1.wavg((T1 == R)[m], w[m]),
                        "days12_vs_ref34": V1.wavg((T12 == R)[m], w[m]),
                        "gain_points": 100 * (V1.wavg((T12 == R)[m], w[m]) - V1.wavg((T1 == R)[m], w[m])),
                        "kappa_day1": V1.kappa(T1[m], R[m], w[m]), "kappa_days12": V1.kappa(T12[m], R[m], w[m]),
                        "day1_goal_not_a_problem": V1.wavg(ch1[hm], w[hm]),
                        "days12_goal_not_a_problem": V1.wavg(ch12[hm], w[hm])}
            allm = np.ones(B.n, bool)
            S = {"all": stats(allm)}

            def bf(i):
                a = V1.wavg((T1 == R)[i], w[i]); b = V1.wavg((T12 == R)[i], w[i])
                return [V1.kappa(T1[i], R[i], w[i]), V1.kappa(T12[i], R[i], w[i]),
                        V1.kappa(T12[i], R[i], w[i]) - V1.kappa(T1[i], R[i], w[i]), b - a]
            lo, hi = V1.cluster_boot(bf, I.psu.values, rng, B_REPS)
            S["all"]["CI95_[kappa_day1,kappa_days12,kappa_gain,acc_gain]"] = [[round(x, 4), round(y, 4)] for x, y in zip(lo, hi)]
            bmi = X.bmi.values
            groups = {"BMI >= 30 (obesity)": bmi >= 30, "BMI 25-29.9": (bmi >= 25) & (bmi < 30), "BMI < 25": bmi < 25,
                      "BMI missing": np.isnan(bmi)}
            for col, lab in [("diab", "diabetes"), ("diabmed", "diabetes medication"), ("bpmed", "BP medication"),
                             ("lipid", "lipid-lowering medication")]:
                v = X[col].values
                for code in [1, 2]:
                    groups[f"{lab} code {code}"] = v == code
            groups["any cardiometabolic flag (BMI>=30 or any code-1 condition/med)"] = (bmi >= 30) | np.isin(X.diab.values, [1]) | \
                np.isin(X.diabmed.values, [1]) | np.isin(X.bpmed.values, [1]) | np.isin(X.lipid.values, [1])
            for g, m in groups.items():
                s = stats(np.asarray(m, bool))
                if s:
                    S[g] = s
            a = S["all"]
            # per-100-patients numbers with the 30 % confidence rule (test years)
            P1 = V2.posterior_draws_top(B, sc, B.L[:, 0], rng, V2.DRAWS)
            K = len(V2.BASE)
            conf = P1[np.arange(B.n), np.where(T1 < 0, K, T1)] + rng.uniform(0, 1e-6, B.n)
            ask = conf < np.quantile(conf[B.tr], 0.3)
            te = B.te
            nob, evr = V1.wavg((T1 == R)[te], w[te]), V1.wavg((T12 == R)[te], w[te])
            rul = V1.wavg((np.where(ask, T12, T1) == R)[te], w[te])
            shr = V1.wavg(ask[te], w[te])
            S["per_100_patients"] = {
                "extra_right_priority_if_everyone_gets_day2": round(100 * (a["days12_vs_ref34"] - a["day1_vs_ref34"]), 1),
                "fewer_working_on_a_non_problem_if_everyone_gets_day2": round(100 * (a["day1_goal_not_a_problem"] - a["days12_goal_not_a_problem"]), 1),
                "test_years_extra_right_everyone": round(100 * (evr - nob), 1),
                "test_years_extra_right_rule": round(100 * (rul - nob), 1),
                "test_years_patients_asked_rule": round(100 * shr, 1),
                "second_days_needed_per_extra_right_priority_everyone": round(1 / max(evr - nob, 1e-9), 1),
                "second_days_needed_per_extra_right_priority_rule": round(shr / max(rul - nob, 1e-9), 1)}
            r[key] = S
            log(f"  {key}: kappa day1 {a['kappa_day1']:.3f} -> days1+2 {a['kappa_days12']:.3f} | per 100: {S['per_100_patients']}")
            for g in S:
                if g not in ("all", "per_100_patients"):
                    s = S[g]
                    log(f"     {g:60s} n={s['n']:5d} day1 {s['day1_vs_ref34']:.3f} -> {s['days12_vs_ref34']:.3f} "
                        f"(+{s['gain_points']:.1f}) kappa {s['kappa_day1']:.2f}->{s['kappa_days12']:.2f}")
        res[BL["name"]] = r
    json.dump(res, open(f"{OUT}/v3_gaps_summary.json", "w"), indent=1, default=float)
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {os.path.abspath(OUT)} (aggregate only)")
    open(f"{OUT}/run_log.txt", "w", encoding="utf-8").write("\n".join(LOG))


if __name__ == "__main__":
    main()
