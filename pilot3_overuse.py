"""
Pilot 3: Are women of reproductive age, and women with a history of infertility, taking too much
from supplements? Total usual intake (food + supplements) against Tolerable Upper Intake Levels
(ULs) and Estimated Average Requirements (EARs). NHANES 2013-2018 (cycles H, I, J), public data.

Methods compared (to show how much the answer depends on the method):
  M1  day-1 total intake (what many papers do)
  M2  mean of 2 days
  M3  'shrink then add': food intake usual distribution by a measurement-error model
      (log scale, within/between variance from 2 days, day-2 mean shift, person-level
      posterior draws), then each person's mean supplement intake is added
      (the approach recommended for supplement users: Bailey 2010, Garriguet 2010).
Design-based SEs: Taylor linearisation over strata/PSUs. Group comparisons: survey-weighted
logistic regression with cluster-robust SEs by PSU-within-stratum.
Outputs: results/pilot3_*.csv/json (aggregate only).
"""
import json, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
D = "data/nhanes/"
CYC = "HIJ"
RNG = np.random.default_rng(20261212)
NDRAW = 200

# nutrient: (food col stem or None, supplement stem, UL, EAR or None, UL applies to)
NUT = {
    "folic_acid_ug": ("TFA", "TFA", 1000, None, "food+supp (synthetic folic acid only)"),
    "folate_dfe_ug": ("TFDFE", "TFDFE", None, 320, ""),
    "vitamin_d_ug": ("TVD", "TVD", 100, 10, "total"),
    "vitamin_c_mg": ("TVC", "TVC", 2000, 60, "total"),
    "vitamin_b6_mg": ("TVB6", "TVB6", 100, 1.1, "total"),
    "vitamin_b12_ug": ("TVB12", "TVB12", None, 2.0, ""),
    "niacin_mg": (None, "TNIAC", 35, None, "supplements only"),
    "iron_mg": ("TIRON", "TIRON", 45, 8.1, "total"),
    "zinc_mg": ("TZINC", "TZINC", 40, 6.8, "total"),
    "selenium_ug": ("TSELE", "TSELE", 400, 45, "total"),
    "copper_mg": ("TCOPP", "TCOPP", 10, 0.7, "total"),
    "calcium_mg": ("TCALC", "TCALC", 2500, 800, "total"),
    "magnesium_mg": (None, "TMAGN", 350, None, "supplements only"),
    "magnesium_total_mg": ("TMAGN", "TMAGN", None, 260, ""),
    "iodine_supp_ug": (None, "TIODI", 1100, None, "supplements only (food iodine not in NHANES): lower bound"),
}


def load():
    rows = []
    for c in CYC:
        demo = pd.read_parquet(D + f"DEMO_{c}.parquet")
        rhq = pd.read_parquet(D + f"RHQ_{c}.parquet")[["SEQN", "RHQ074", "RHQ076"]]
        bmx = pd.read_parquet(D + f"BMX_{c}.parquet")[["SEQN", "BMXBMI"]]
        dr1 = pd.read_parquet(D + f"DR1TOT_{c}.parquet")
        dr2 = pd.read_parquet(D + f"DR2TOT_{c}.parquet")
        ds1 = pd.read_parquet(D + f"DS1TOT_{c}.parquet")
        ds2 = pd.read_parquet(D + f"DS2TOT_{c}.parquet")
        d = demo[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDEXPRG", "INDFMPIR", "DMDEDUC2", "RIDRETH3", "SDMVPSU", "SDMVSTRA"]]
        d = d.merge(rhq, on="SEQN", how="left").merge(bmx, on="SEQN", how="left")
        keep1 = ["SEQN", "WTDRD1", "WTDR2D", "DR1DRSTZ"] + [f"DR1{v[0]}" for v in NUT.values() if v[0]]
        keep2 = ["SEQN", "DR2DRSTZ"] + [f"DR2{v[0]}" for v in NUT.values() if v[0]]
        d = d.merge(dr1[[k for k in dict.fromkeys(keep1)]], on="SEQN", how="left")
        d = d.merge(dr2[[k for k in dict.fromkeys(keep2)]], on="SEQN", how="left")
        s1 = ["SEQN", "DS1DSCNT"] + [f"DS1{v[1]}" for v in NUT.values()]
        s2 = ["SEQN", "DS2DSCNT"] + [f"DS2{v[1]}" for v in NUT.values()]
        d = d.merge(ds1[list(dict.fromkeys(s1))], on="SEQN", how="left").merge(ds2[list(dict.fromkeys(s2))], on="SEQN", how="left")
        d["cycle"] = c
        rows.append(d)
    a = pd.concat(rows, ignore_index=True)
    a = a[(a.RIAGENDR == 2) & a.RIDAGEYR.between(20, 44) & (a.RIDEXPRG != 1) & (a.DR1DRSTZ == 1)].copy()
    a["w1"] = a.WTDRD1 / len(CYC)
    a["w2"] = a.WTDR2D / len(CYC)
    a["two_days"] = (a.DR2DRSTZ == 1)
    a["infert"] = np.where(a.RHQ074 == 1, 1, np.where(a.RHQ074 == 2, 0, np.nan))
    a["infert_doc"] = np.where(a.RHQ076 == 1, 1, np.where(a.RHQ076 == 2, 0, np.nan))
    a["strat"] = a.cycle + "_" + a.SDMVSTRA.astype(int).astype(str)
    a["psu"] = a.strat + "_" + a.SDMVPSU.astype(int).astype(str)
    for k in ("DS1DSCNT", "DS2DSCNT"):
        a[k] = a[k].fillna(0).round()
    a["n_products"] = a.DS1DSCNT
    a["supp_user"] = (a.DS1DSCNT > 0) | (a.DS2DSCNT > 0)
    return a


def svy_mean(y, w, strat, psu):
    """weighted mean with Taylor-linearised SE (with-replacement PSUs within strata)."""
    m = ~np.isnan(y)
    y, w, strat, psu = y[m], w[m], strat[m], psu[m]
    W = w.sum(); est = (w * y).sum() / W
    z = w * (y - est) / W
    df = pd.DataFrame({"z": z, "s": strat, "p": psu}).groupby(["s", "p"]).z.sum().reset_index()
    var = 0.0
    for s, g in df.groupby("s"):
        n = len(g)
        if n > 1:
            var += n / (n - 1) * ((g.z - g.z.mean()) ** 2).sum()
    return est, np.sqrt(var), int(m.sum())


def usual_food(a, col):
    """'shrink then add' food part: returns NDRAW x n matrix of usual food intake draws."""
    y1 = a[f"DR1{col}"].values.astype(float)
    y2 = np.where(a.two_days, a[f"DR2{col}"].values.astype(float), np.nan)
    pos = np.nanmean(np.r_[y1[y1 > 0], y2[~np.isnan(y2) & (y2 > 0)]])
    off = 0.01 * pos  # small offset for zeros
    l1, l2 = np.log(y1 + off), np.log(y2 + off)
    both = ~np.isnan(l2)
    shift = np.average(l2[both] - l1[both], weights=a.w2.values[both])  # day-2 sequence effect
    l2 = l2 - shift
    d = (l1 - l2)[both]
    sw2 = np.average(d ** 2, weights=a.w2.values[both]) / 2
    mean_i = np.where(both, (l1 + l2) / 2, l1)
    mu = np.average(mean_i, weights=a.w1.values)
    tot = np.average((mean_i - mu) ** 2, weights=a.w1.values)
    k = np.where(both, 2, 1)
    sb2 = max(tot - np.average(sw2 / k, weights=a.w1.values), 1e-6)
    lam = sb2 / (sb2 + sw2 / k)
    pm = mu + lam * (mean_i - mu)
    psd = np.sqrt(sb2 * (sw2 / k) / (sb2 + sw2 / k))
    draws = np.exp(pm[None, :] + RNG.normal(size=(NDRAW, len(pm))) * psd[None, :]) - off
    return np.clip(draws, 0, None), {"lambda_1day": float(sb2 / (sb2 + sw2)), "sw2": float(sw2), "sb2": float(sb2)}


def main():
    a = load()
    strat, psu = a.strat.values, a.psu.values
    out = {"n_women": int(len(a)), "n_two_days": int(a.two_days.sum()),
           "n_infertility_yes": int((a.infert == 1).sum()), "n_infertility_known": int(a.infert.notna().sum())}
    groups = {"all": np.ones(len(a), bool), "infertility_history": (a.infert == 1).values,
              "no_infertility_history": (a.infert == 0).values, "supplement_users": a.supp_user.values,
              "infertility_and_supp_user": ((a.infert == 1) & a.supp_user).values}
    # --- supplement use
    use = []
    for g, m in groups.items():
        for name, y in [("any_supplement_day1", (a.DS1DSCNT > 0).astype(float)),
                        ("two_plus_products_day1", (a.DS1DSCNT >= 2).astype(float)),
                        ("three_plus_products_day1", (a.DS1DSCNT >= 3).astype(float))]:
            e, se, n = svy_mean(np.where(m, y, np.nan), a.w1.values, strat, psu)
            use.append({"group": g, "measure": name, "pct": 100 * e, "se": 100 * se, "n": n})
    pd.DataFrame(use).round(2).to_csv("results/pilot3_supplement_use.csv", index=False)

    # --- intake vs UL / EAR, 3 methods
    res, comps, exceed_any = [], {}, np.zeros((NDRAW, len(a)))
    exceed_core = np.zeros((NDRAW, len(a)))
    for nut, (fcol, scol, ul, ear, note) in NUT.items():
        s1 = a[f"DS1{scol}"].fillna(0).values
        s2 = np.where(a.two_days, a[f"DS2{scol}"].fillna(0).values, np.nan)
        smean = np.where(a.two_days, (s1 + s2) / 2, s1)
        if fcol:
            f1 = a[f"DR1{fcol}"].values.astype(float)
            f2 = np.where(a.two_days, a[f"DR2{fcol}"].values.astype(float), np.nan)
            draws, comp = usual_food(a, fcol)
            comps[nut] = comp
        else:
            f1 = np.zeros(len(a)); f2 = np.where(a.two_days, 0.0, np.nan)
            draws = np.zeros((NDRAW, len(a)))
        t1 = f1 + s1
        t2m = np.where(a.two_days, (f1 + f2) / 2 + smean, np.nan)
        tu = draws + smean[None, :]
        for lim_name, lim, above in [("UL", ul, True), ("EAR", ear, False)]:
            if lim is None:
                continue
            p1 = (t1 > lim) if above else (t1 < lim)
            p2 = (t2m > lim) if above else (t2m < lim)
            pu = ((tu > lim) if above else (tu < lim)).mean(0)
            if above:
                exceed_any = np.maximum(exceed_any, (tu > lim).astype(float))
                if 'supplements only' not in note:
                    exceed_core = np.maximum(exceed_core, (tu > lim).astype(float))
            for g, m in groups.items():
                for meth, y, w in [("M1_day1", p1.astype(float), a.w1.values),
                                   ("M2_two_day_mean", np.where(a.two_days, p2, np.nan).astype(float), a.w2.values),
                                   ("M3_shrink_then_add", pu, a.w1.values)]:
                    e, se, n = svy_mean(np.where(m, y, np.nan), w, strat, psu)
                    res.append({"nutrient": nut, "limit": lim_name, "value": lim, "applies_to": note, "group": g,
                                "method": meth, "pct": 100 * e, "se": 100 * se, "n": n})
    R = pd.DataFrame(res)
    R.round(2).to_csv("results/pilot3_limits.csv", index=False)

    # any UL exceeded (M3): per-person probability
    a["p_any_ul"] = exceed_any.mean(0)
    a["p_core_ul"] = exceed_core.mean(0)
    any_rows = []
    for g, m in groups.items():
        e, se, n = svy_mean(np.where(m, a.p_any_ul.values, np.nan), a.w1.values, strat, psu)
        e2, se2, _ = svy_mean(np.where(m, a.p_core_ul.values, np.nan), a.w1.values, strat, psu)
        any_rows.append({"group": g, "pct_exceeding_any_UL": 100 * e, "se": 100 * se, "pct_exceeding_UL_excl_niacin_magnesium": 100 * e2, "se2": 100 * se2, "n": n})
    pd.DataFrame(any_rows).round(2).to_csv("results/pilot3_any_ul.csv", index=False)

    # --- regression: infertility history vs supplement use and vs exceeding any UL
    reg = []
    b = a[a.infert.notna()].copy()
    b["age_c"] = (b.RIDAGEYR - 32) / 10
    b["pir"] = b.INDFMPIR.fillna(b.INDFMPIR.median())
    b["college"] = (b.DMDEDUC2 >= 4).astype(float)
    b["bmi"] = b.BMXBMI.fillna(b.BMXBMI.median()) / 10
    for r in (1, 2, 3, 4, 6, 7):
        b[f"race{r}"] = (b.RIDRETH3 == r).astype(float)
    for c in "IJ":
        b[f"cyc{c}"] = (b.cycle == c).astype(float)
    covs = ["age_c", "pir", "college", "bmi", "race1", "race2", "race4", "race6", "race7", "cycI", "cycJ"]
    for outcome, y in [("any_supplement", (b.DS1DSCNT > 0).astype(float)),
                       ("two_plus_products", (b.DS1DSCNT >= 2).astype(float)),
                       ("exceeds_any_UL_p>0.5", (b.p_any_ul > 0.5).astype(float)),
                       ("folic_acid_over_UL_M3", None)]:
        if y is None:
            continue
        for adj in ("crude", "adjusted"):
            X = sm.add_constant(b[["infert"] + (covs if adj == "adjusted" else [])])
            m = sm.GLM(y.values, X, family=sm.families.Binomial(), var_weights=b.w1.values / b.w1.mean())
            f = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(b.psu)[0]})
            or_, lo, hi = np.exp(f.params["infert"]), *np.exp(f.conf_int().loc["infert"])
            reg.append({"outcome": outcome, "model": adj, "OR_infertility_history": or_, "lo": lo, "hi": hi,
                        "p": f.pvalues["infert"], "n": int(len(b))})
    pd.DataFrame(reg).round(3).to_csv("results/pilot3_regression.csv", index=False)

    out["variance_components"] = comps
    json.dump(out, open("results/pilot3_meta.json", "w"), indent=1)

    # --- print key tables
    print(json.dumps(out, indent=1)[:600])
    print(pd.DataFrame(use).round(1).to_string(index=False))
    k = R[(R.limit == "UL")].pivot_table(index=["nutrient"], columns=["group", "method"], values="pct").round(1)
    print("\n% ABOVE UL (selected groups)")
    print(k[[("all", "M1_day1"), ("all", "M3_shrink_then_add"), ("supplement_users", "M3_shrink_then_add"),
             ("infertility_history", "M3_shrink_then_add"), ("infertility_and_supp_user", "M3_shrink_then_add")]].to_string())
    k2 = R[(R.limit == "EAR")].pivot_table(index=["nutrient"], columns=["group", "method"], values="pct").round(1)
    print("\n% BELOW EAR")
    print(k2[[("all", "M1_day1"), ("all", "M3_shrink_then_add"), ("supplement_users", "M3_shrink_then_add"),
              ("infertility_history", "M3_shrink_then_add")]].to_string())
    print(pd.DataFrame(any_rows).round(1).to_string(index=False))
    print(pd.DataFrame(reg).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
