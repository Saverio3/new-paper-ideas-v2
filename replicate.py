"""Exact (as far as the papers report) replications of three published NHANES
diet-infertility papers, followed by one-choice-at-a-time perturbations.

  R1 Wang et al. 2024, Front Nutr 11:1391983 (DII; 2013-2018; 20-44; n=3,071)
  R2 Shen et al. 2024, BMC Public Health (CDAI; 2013-2020; 20-45; n=3,259)
  R3 Fu et al. 2025, Front Nutr 12:1587240 (DI-GM; 2013-2020; 18-45; n=2,946)

Methods were taken from each paper's text; where a paper is silent (weights,
category cut-offs) both readings are run and reported.
python replicate.py -> results/replication.csv, results/replication_perturb.csv
"""
import numpy as np
import pandas as pd
from analyse import logit_fit, Design

D = "data/nhanes/"


def rd(comp, c):
    return pd.read_parquet(f"{D}P_{comp}.parquet" if c == "P" else f"{D}{comp}_{c}.parquet")


def extra_vars():
    rows = []
    for c in ["H", "I", "P", "J"]:
        r = rd("RHQ", c)
        keep = ["SEQN", "RHQ010", "RHQ031", "RHQ078", "RHQ540"] + (["RHQ420"] if "RHQ420" in r else [])
        x = r[keep].copy()
        a = rd("ALQ", c)
        if "ALQ121" in a:  # P and J cycles: >=12 drinks in past year approximated by drinking at least monthly
            x = x.merge(a[["SEQN", "ALQ121"]], on="SEQN", how="left")
            x["drink12"] = np.where(x["ALQ121"].between(1, 7), 1.0, np.where(x["ALQ121"].between(0, 10), 0.0, np.nan))
        else:
            x = x.merge(a[["SEQN", "ALQ101"]], on="SEQN", how="left")
            x["drink12"] = x["ALQ101"].map({1: 1.0, 2: 0.0})
        dp = rd("DPQ", c)
        items = [f"DPQ0{i}0" for i in range(1, 10)]
        v = dp[items].where(dp[items] <= 3)
        dp["phq9"] = v.sum(1, min_count=9)
        x = x.merge(dp[["SEQN", "phq9"]], on="SEQN", how="left")
        bp = rd("BPQ", c)
        x = x.merge(bp[["SEQN", "BPQ080"]], on="SEQN", how="left")
        x["cycle"] = c
        rows.append(x)
    x = pd.concat(rows, ignore_index=True)
    x["regular_periods"] = x["RHQ031"].map({1: 1.0, 2: 0.0})
    x["pid"] = x["RHQ078"].map({1: 1.0, 2: 0.0})
    x["hormones"] = x["RHQ540"].map({1: 1.0, 2: 0.0})
    x["pill"] = x["RHQ420"].map({1: 1.0, 2: 0.0}) if "RHQ420" in x else np.nan
    m = x["RHQ010"].where(x["RHQ010"].between(5, 25))
    x["menarche"] = m
    x["menarche_cat"] = pd.cut(m, [0, 10, 15, 99], labels=["le10", "11to15", "gt15"]).astype(object)
    x["depress"] = np.where(x["phq9"] >= 10, 1.0, np.where(x["phq9"].notna(), 0.0, np.nan))
    x["hyperlip"] = x["BPQ080"].map({1: 1.0, 2: 0.0})
    return x[["SEQN", "cycle", "regular_periods", "pid", "hormones", "pill", "menarche", "menarche_cat", "drink12",
              "depress", "hyperlip"]]


def load():
    df = pd.read_parquet("data/analysis.parquet").merge(extra_vars(), on=["SEQN", "cycle"], how="left")
    df["stratum"] = df["cycle"] + "_" + df["SDMVSTRA"].astype(int).astype(str)
    df["psu"] = df["stratum"] + "_" + df["SDMVPSU"].astype(int).astype(str)
    df["hyst_ooph"] = (df["RHD280"] == 1) | (df["RHQ305"] == 1)
    df["pregnant_now"] = (df["RHD143"] == 1) | (df["RIDEXPRG"] == 1)
    df["race5"] = df["race"].replace({"asian": "other"})
    df["race4"] = df["race"].replace({"asian": "other", "othhisp": "other"})
    df["educ5"] = df["DMDEDUC2"].where(df["DMDEDUC2"].isin([1, 2, 3, 4, 5])).astype("Int64").astype(str).replace("<NA>", np.nan)
    df["educ3"] = df["DMDEDUC2"].map({1: "lths", 2: "lths", 3: "hs", 4: "coll", 5: "coll"})
    df["pir3"] = pd.cut(df["pir"], [-1, 1.3, 3.5, 99], right=False, labels=["lt1.3", "1.3-3.5", "ge3.5"]).astype(object)
    df["bmi3"] = pd.cut(df["bmi"], [0, 25, 30, 999], right=False, labels=["lt25", "25-30", "ge30"]).astype(object)
    # marital (Fu: married, never married, living with partner, other); P cycle merges married+partner
    mr = df["marital_raw"]
    df["marital4"] = np.where(df["cycle"] == "P", mr.map({1: "married_or_partner", 2: "other", 3: "never"}),
                              mr.map({1: "married_or_partner", 6: "married_or_partner", 2: "other", 3: "other",
                                      4: "other", 5: "never"}))
    df["smoke100"] = df["SMQ020"].map({1: 1.0, 2: 0.0})
    df["ever_preg_f"] = df["RHQ131"].map({1: 1.0, 2: 0.0})
    df["kcal2"] = df["_kcal__d2"]
    return df


def cdai(df, mask, d="d2"):
    s = 0
    for c in ["vita", "vitc", "vite", "zinc", "sele", "magn"]:
        v = df[f"_{c}__{d}"]
        s = s + (v - v[mask].mean()) / v[mask].std()
    return s


def digm(df, mask, d="d2", zero_rule="positive"):
    """Kase et al. 2024. zero_rule: 'literal' (>= median, so median 0 scores everyone 1)
    or 'positive' (any intake when the median is 0)."""
    g = 0
    for c in ["avocado", "broccoli", "chickpea", "coffee", "cranberry", "ferm_dairy", "fibe", "green_tea", "soy", "wg"]:
        v = df[f"_{c}__{d}"]
        med = v[mask].median()
        if med > 0 or zero_rule == "literal":
            g = g + (v >= med).astype(float)
        else:
            g = g + (v > 0).astype(float)
    for c in ["redmeat", "procmeat", "refined"]:
        v = df[f"_{c}__{d}"]
        med = v[mask].median()
        g = g + (v < med).astype(float) if med > 0 else g + (v == 0).astype(float)
    g = g + (df[f"_fat_e__{d}"] < 40).astype(float)
    return g.where(df[f"_kcal__{d}"].notna())


def design_matrix(sub, expo_cols, covs, cats):
    cols, names = [np.ones(len(sub))], ["const"]
    for c in expo_cols:
        cols.append(sub[c].values.astype(float)); names.append(c)
    for c in covs:
        if c in cats:
            dm = pd.get_dummies(sub[c].astype(str), drop_first=True, dtype=float)
            for k in dm.columns:
                cols.append(dm[k].values); names.append(f"{c}={k}")
        else:
            cols.append(sub[c].values.astype(float)); names.append(c)
    X = np.column_stack(cols)
    keep = [0] + [i for i in range(1, X.shape[1]) if X[:, i].std() > 0]
    return X[:, keep], [names[i] for i in keep]


def fit(df, mask, y, expo_cols, covs, cats, weighted, design=None, wcol=None, impute=False):
    out = _fit(df, mask, y, expo_cols, covs, cats, weighted, design, wcol, impute)
    k = expo_cols[-1]
    out.update(OR=out[f"OR_{k}"], lo=out[f"lo_{k}"], hi=out[f"hi_{k}"], p=out[f"p_{k}"])
    return out


def _fit(df, mask, y, expo_cols, covs, cats, weighted, design=None, wcol=None, impute=False):
    sub = df[mask].copy()
    if impute:
        for c in covs:
            if c in cats:
                sub[c] = sub[c].fillna(sub[c].mode().iloc[0])
            else:
                sub[c] = sub[c].fillna(sub[c].median())
    ok = sub[[y] + expo_cols + covs].notna().all(1)
    if weighted:
        ok &= sub[wcol].notna() & (sub[wcol] > 0)
    sub = sub[ok]
    X, names = design_matrix(sub, expo_cols, covs, cats)
    yy = sub[y].values
    w = sub[wcol].values / sub[wcol].values.mean() if weighted else np.ones(len(sub))
    beta, H, p = logit_fit(X, yy, w)
    U = X * (w * (yy - p))[:, None]
    Hi = np.linalg.inv(H)
    if weighted:
        idx = np.where(df.index.isin(sub.index))[0]
        V = Hi @ design.meat(U, idx) @ Hi
    else:
        V = Hi @ (U.T @ U) @ Hi * len(yy) / (len(yy) - X.shape[1])
    out = {"n": len(yy), "events": int(yy.sum())}
    for c in expo_cols:
        i = names.index(c)
        b, se = beta[i], np.sqrt(V[i, i])
        out[f"OR_{c}"] = np.exp(b)
        out[f"lo_{c}"] = np.exp(b - 1.96 * se)
        out[f"hi_{c}"] = np.exp(b + 1.96 * se)
        from scipy.stats import norm
        out[f"p_{c}"] = 2 * norm.sf(abs(b / se))
    return out


def quart_dummies(df, col, mask, prefix):
    q = pd.qcut(df.loc[mask, col].rank(method="first"), 4, labels=False)
    for k in (1, 2, 3):
        df[f"{prefix}Q{k+1}"] = np.nan
        df.loc[mask, f"{prefix}Q{k+1}"] = (q == k).astype(float)
    return [f"{prefix}Q{k}" for k in (2, 3, 4)]


def main():
    df = load().reset_index(drop=True)
    designs = {c: Design(df, c) for c in ["HI", "HIP", "HIJ"]}
    res, pert = [], []
    CAT = {"race", "race5", "race4", "marital", "marital4", "educ", "educ5", "educ3", "pir3", "bmi3", "smoke",
           "menarche_cat", "alcohol"}

    # ---------------- R1 Wang 2024 (DII)
    # Wang: "average of two recalls"; women with only day 1 keep day 1 (reproduces their n far better)
    df["DII_avail"] = df["DII__d2"].fillna(df["DII__d1"])
    m1 = df["cycle"].isin(["H", "I", "J"]) & df["age"].between(20, 44) & ~df["hyst_ooph"] & df["DII_avail"].notna() & df["y_O3"].notna()
    q = quart_dummies(df, "DII_avail", m1, "dii")
    models = {"unadjusted": [], "Model I": ["age", "marital", "race"],
              "Model II": ["age", "marital", "race", "educ", "pir", "bmi", "regular_periods", "pid", "hormones", "pill",
                           "drink12", "smoke100"]}
    for wtd in (True, False):
        for mname, cov in models.items():
            for ex in (["DII_avail"], q):
                r = fit(df, m1, "y_O3", ex, cov, CAT, wtd, designs["HIJ"], "w_HIJ_d2")
                res.append({"paper": "R1 Wang 2024 DII", "model": mname, "weighted": wtd, "exposure": ex[-1], **r})
    # ---------------- R2 Shen 2024 (CDAI)
    m2 = df["cycle"].isin(["H", "I", "P"]) & df["age"].between(20, 45) & df["y_O1"].notna()
    df["CDAI_r2"] = cdai(df, m2 & df["_kcal__d2"].notna())
    m2 &= df["CDAI_r2"].notna()
    q2 = quart_dummies(df, "CDAI_r2", m2, "cdai")
    models2 = {"Model 1": [], "Model 2": ["age", "race5"],
               "Model 3": ["age", "race5", "educ5", "pir3", "kcal2", "bmi3", "marital", "smoke", "hypert", "diabetes",
                           "menarche_cat", "pid", "hormones", "ever_preg_f"]}
    for wtd in (False, True):
        for mname, cov in models2.items():
            r = fit(df, m2, "y_O1", q2, cov, CAT, wtd, designs["HIP"], "w_HIP_d2", impute=True)
            res.append({"paper": "R2 Shen 2024 CDAI", "model": mname, "weighted": wtd, "exposure": "cdaiQ4", **r})
    # ---------------- R3 Fu 2025 (DI-GM)
    m3 = df["cycle"].isin(["H", "I", "P"]) & df["age"].between(18, 45) & ~df["hyst_ooph"] & df["y_O3"].notna()
    models3 = {"Model 1": [], "Model 2": ["age", "race4"],
               "Model 3": ["age", "race4", "educ3", "pir3", "bmi", "marital4", "smoke100", "drink12", "any_mvpa",
                           "menarche", "regular_periods", "pid", "hormones", "depress", "hypert", "diabetes", "hyperlip"]}
    for rule in ("positive",):
        df["DIGM_r3"] = digm(df, m3 & df["_kcal__d2"].notna(), zero_rule=rule)
        mm = m3 & df["DIGM_r3"].notna()
        cat = pd.cut(df["DIGM_r3"], [-1, 3, 4, 5, 99], labels=["0-3", "4", "5", "6+"])
        for k in ["4", "5", "6+"]:
            df[f"digm_{k}"] = (cat == k).astype(float).where(mm)
        for wtd in (True, False):
            for mname, cov in models3.items():
                for ex in (["DIGM_r3"], ["digm_4", "digm_5", "digm_6+"]):
                    r = fit(df, mm, "y_O3", ex, cov, CAT, wtd, designs["HIP"], "w_HIP_d2")
                    res.append({"paper": f"R3 Fu 2025 DI-GM ({rule} zero rule)", "model": mname, "weighted": wtd,
                                "exposure": ex[-1], **r})
    R = pd.DataFrame(res)
    R.to_csv("results/replication.csv", index=False)

    # ---------------- one-choice-at-a-time perturbations from each fully adjusted published spec
    def run(paper, mask, y, ex_col, cov, wtd, cyc, wcol, quart=True, impute=False, label="published"):
        msk = mask & df[ex_col].notna() & df[y].notna()
        if quart:
            ex = quart_dummies(df, ex_col, msk, "pz")
        else:
            df["_z"] = (df[ex_col] - df.loc[msk, ex_col].mean()) / df.loc[msk, ex_col].std()
            ex = ["_z"]
        r = fit(df, msk, y, ex, cov, CAT, wtd, designs[cyc], wcol, impute=impute)
        k = ex[-1]
        pert.append({"paper": paper, "change": label, "OR": r[f"OR_{k}"], "lo": r[f"lo_{k}"], "hi": r[f"hi_{k}"],
                     "p": r[f"p_{k}"], "n": r["n"], "events": r["events"], "coding": "Q4 vs Q1" if quart else "per SD"})

    specs = {
        "R1 Wang 2024 DII": dict(mask=m1, y="y_O3", ex_col="DII_avail", cov=models["Model II"], wtd=True, cyc="HIJ", wcol="w_HIJ_d2"),
        "R2 Shen 2024 CDAI": dict(mask=m2, y="y_O1", ex_col="CDAI_r2", cov=models2["Model 3"], wtd=False, cyc="HIP", wcol="w_HIP_d2", impute=True),
    }
    df["DIGM_r3"] = digm(df, m3 & df["_kcal__d2"].notna(), zero_rule="positive")
    specs["R3 Fu 2025 DI-GM"] = dict(mask=m3, y="y_O3", ex_col="DIGM_r3", cov=models3["Model 3"], wtd=True, cyc="HIP", wcol="w_HIP_d2")
    for paper, s in specs.items():
        base = dict(s)
        run(paper, **base)
        run(paper, **{**base, "wtd": not base["wtd"]}, label="flip survey weighting")
        run(paper, **{**base, "y": "y_O1" if base["y"] == "y_O3" else "y_O3"}, label="other infertility definition")
        run(paper, **{**base, "mask": base["mask"] & ~df["pregnant_now"]}, label="exclude currently pregnant")
        run(paper, **{**base, "cov": [c for c in base["cov"] if c not in ("bmi", "bmi3")]}, label="drop BMI")
        run(paper, **{**base, "cov": ["age", "race"]}, label="minimal adjustment (age, race)")
        run(paper, **{**base, "mask": base["mask"] & df["age"].between(20, 40)}, label="age 20-40")
        run(paper, **{**base, "quart": False}, label="per-SD instead of quartiles")
        if base["cyc"] == "HIP":
            run(paper, **{**base, "mask": base["mask"] & df["cycle"].isin(["H", "I"]), "cyc": "HI", "wcol": "w_HI_d2"},
                label="2013-2016 only")
        else:
            run(paper, **{**base, "mask": (base["mask"] & df["cycle"].isin(["H", "I"])) | (df["cycle"].eq("P") & df["age"].between(20, 44) & ~df["hyst_ooph"]),
                          "cyc": "HIP", "wcol": "w_HIP_d2"}, label="2013-2020 (pre-pandemic file)")
        run(paper, **{**base, "impute": not base.get("impute", False)}, label="flip missing-data handling")
    P = pd.DataFrame(pert)
    P.to_csv("results/replication_perturb.csv", index=False)
    pd.set_option("display.width", 200)
    print(R[["paper", "model", "weighted", "exposure", "n", "events", "OR", "lo", "hi", "p"]].round(3).to_string())
    print(P.round(3).to_string())


if __name__ == "__main__":
    main()
