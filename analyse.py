"""GLP-1 RA users' diet in NHANES 2009-March 2020 (pre-registered in DESIGN.md,
deviations in DEVIATIONS.md).  python analyse.py -> results/*.csv, results/summary.txt"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

D = "data/nhanes/"
CYC = {"F": 2.0, "G": 2.0, "H": 2.0, "I": 2.0, "P": 3.2}
GLP1 = ["SEMAGLUTIDE", "LIRAGLUTIDE", "DULAGLUTIDE", "EXENATIDE", "LIXISENATIDE", "ALBIGLUTIDE", "TIRZEPATIDE"]
GLUCOSE = ["METFORMIN", "GLIPIZIDE", "GLYBURIDE", "GLIMEPIRIDE", "PIOGLITAZONE", "ROSIGLITAZONE", "SITAGLIPTIN",
           "SAXAGLIPTIN", "LINAGLIPTIN", "ALOGLIPTIN", "CANAGLIFLOZIN", "DAPAGLIFLOZIN", "EMPAGLIFLOZIN",
           "ERTUGLIFLOZIN", "INSULIN", "REPAGLINIDE", "NATEGLINIDE", "ACARBOSE", "MIGLITOL", "CHLORPROPAMIDE",
           "TOLBUTAMIDE", "TOLAZAMIDE", "PRAMLINTIDE", "BROMOCRIPTINE", "COLESEVELAM"] + GLP1
DPP4 = ["SITAGLIPTIN", "SAXAGLIPTIN", "LINAGLIPTIN", "ALOGLIPTIN"]
NUT = {"KCAL": "kcal", "PROT": "prot", "FIBE": "fibe", "CALC": "calc", "IRON": "iron", "MAGN": "magn",
       "ZINC": "zinc", "VARA": "vita", "VC": "vitc", "VD": "vitd", "ATOC": "vite", "FDFE": "fola",
       "VB12": "b12", "POTA": "pota", "SODI": "sodi", "TFAT": "tfat", "SFAT": "sfat", "MFAT": "mfat",
       "PFAT": "pfat", "CARB": "carb", "SUGR": "sugr"}
DS = {"CALC": "calc", "IRON": "iron", "MAGN": "magn", "ZINC": "zinc", "VC": "vitc", "VD": "vitd",
      "FDFE": "fola", "VB12": "b12", "POTA": "pota"}
FP = ["F_TOTAL", "F_JUICE", "V_TOTAL", "V_DRKGR", "V_LEGUMES", "G_WHOLE", "G_REFINED", "PF_MPS_TOTAL", "PF_EGGS",
      "PF_NUTSDS", "PF_SOY", "PF_LEGUMES", "PF_SEAFD_HI", "PF_SEAFD_LOW", "D_TOTAL", "ADD_SUGARS"]


def rd(comp, c):
    return pd.read_parquet(f"{D}P_{comp}.parquet" if c == "P" else f"{D}{comp}_{c}.parquet")


def lin(x, lo, hi, maxpts, reverse=False):
    s = np.clip((x - lo) / (hi - lo), 0, 1) * maxpts
    return maxpts - s if reverse else s


def day(c, k):
    t = rd(f"DR{k}TOT", c)
    cols = {f"DR{k}T{a}": b for a, b in NUT.items() if f"DR{k}T{a}" in t}
    out = t[["SEQN"] + list(cols)].rename(columns=cols)
    out["ok"] = t[f"DR{k}DRSTZ"] == 1
    f = rd(f"FPED_DR{k}TOT", c) if False else pd.read_parquet(f"{D}FPED_DR{k}TOT_{c}.parquet")
    f = f[["SEQN"] + [f"DR{k}T_{x}" for x in FP]].rename(columns={f"DR{k}T_{x}": x for x in FP})
    return out.merge(f, on="SEQN", how="left")


def hei(x):
    kc = x["kcal"].clip(lower=1) / 1000
    return (lin(x["F_TOTAL"] / kc, 0, .8, 5) + lin((x["F_TOTAL"] - x["F_JUICE"]) / kc, 0, .4, 5)
            + lin((x["V_TOTAL"] + x["V_LEGUMES"]) / kc, 0, 1.1, 5) + lin((x["V_DRKGR"] + x["V_LEGUMES"]) / kc, 0, .2, 5)
            + lin(x["G_WHOLE"] / kc, 0, 1.5, 10) + lin(x["D_TOTAL"] / kc, 0, 1.3, 10)
            + lin((x["PF_MPS_TOTAL"] + x["PF_EGGS"] + x["PF_NUTSDS"] + x["PF_SOY"] + x["PF_LEGUMES"]) / kc, 0, 2.5, 5)
            + lin((x["PF_SEAFD_HI"] + x["PF_SEAFD_LOW"] + x["PF_NUTSDS"] + x["PF_SOY"] + x["PF_LEGUMES"]) / kc, 0, .8, 5)
            + lin((x["mfat"] + x["pfat"]) / x["sfat"].clip(lower=.01), 1.2, 2.5, 10)
            + lin(x["G_REFINED"] / kc, 1.8, 4.3, 10, True) + lin(x["sodi"] / 1000 / kc, 1.1, 2.0, 10, True)
            + lin(100 * x["ADD_SUGARS"] * 16 / x["kcal"].clip(lower=1), 6.5, 26, 10, True)
            + lin(100 * x["sfat"] * 9 / x["kcal"].clip(lower=1), 8, 16, 10, True))


def build():
    rows = []
    for c in CYC:
        demo = rd("DEMO", c)
        demo = demo[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "RIDEXPRG", "INDFMPIR", "SDMVPSU", "SDMVSTRA"]]
        rx = rd("RXQ_RX", c)
        drug = rx["RXDDRUG"].astype(str).str.upper()
        f = pd.DataFrame({"SEQN": rx["SEQN"]})
        for nm, lst in [("glp1", GLP1), ("glucose_any", GLUCOSE), ("dpp4", DPP4), ("insulin", ["INSULIN"]),
                        ("metformin", ["METFORMIN"]), ("sema_tirz", ["SEMAGLUTIDE", "TIRZEPATIDE"])]:
            m = np.zeros(len(rx), bool)
            for g in lst:
                m |= drug.str.contains(g, regex=False).values
            f[nm] = m
        f = f.groupby("SEQN").max().reset_index()
        d1, d2 = day(c, 1), day(c, 2)
        num = [k for k in d1.columns if k not in ("SEQN", "ok")]
        d1 = d1[d1.ok].set_index("SEQN")[num]
        d2 = d2[d2.ok].set_index("SEQN")[num]
        both = d1.index.intersection(d2.index)
        mean = d1.copy()
        mean.loc[both] = (d1.loc[both] + d2.loc[both]) / 2
        mean["ndays"] = 1
        mean.loc[both, "ndays"] = 2
        mean["hei"] = hei(mean)
        for k in ["kcal", "prot", "calc", "iron", "magn", "zinc", "vita", "vitc", "vitd", "vite", "fola", "b12", "pota", "fibe"]:
            mean[f"{k}_d1"] = d1[k]
            mean[f"{k}_d2"] = d2[k].reindex(mean.index)
        ds = rd("DSQTOT", c)
        dsc = {f"DSQT{a}": f"ds_{b}" for a, b in DS.items() if f"DSQT{a}" in ds}
        ds = ds[["SEQN"] + list(dsc)].rename(columns=dsc).fillna(0)
        bmx = rd("BMX", c)[["SEQN", "BMXWT", "BMXHT", "BMXBMI"]]
        diq = rd("DIQ", c)[["SEQN", "DIQ010"]]
        ghb = rd("GHB", c)[["SEQN", "LBXGH"]]
        w = rd("DR1TOT", c)
        wc = "WTDRD1PP" if c == "P" else "WTDRD1"
        w = w[["SEQN", wc]].rename(columns={wc: "w_d1"})
        df = (demo.merge(f, on="SEQN", how="left").merge(mean.reset_index(), on="SEQN", how="inner")
              .merge(ds, on="SEQN", how="left").merge(bmx, on="SEQN", how="left").merge(diq, on="SEQN", how="left")
              .merge(ghb, on="SEQN", how="left").merge(w, on="SEQN", how="left"))
        df["cycle"] = c
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    for k in ["glp1", "glucose_any", "dpp4", "insulin", "metformin", "sema_tirz"]:
        df[k] = df[k].fillna(False).astype(bool)
    tot = sum(CYC.values())
    df["w"] = df["w_d1"] * df["cycle"].map(CYC) / tot
    df["stratum"] = df["cycle"] + "_" + df["SDMVSTRA"].astype(int).astype(str)
    df["psu"] = df["stratum"] + "_" + df["SDMVPSU"].astype(int).astype(str)
    df["male"] = (df["RIAGENDR"] == 1).astype(float)
    df["age"] = df["RIDAGEYR"]
    df["race"] = df["RIDRETH1"].map({1: "mexam", 2: "othhisp", 3: "white", 4: "black", 5: "other"})
    df["educ"] = df["DMDEDUC2"].map({1: "lths", 2: "lths", 3: "hs", 4: "somecoll", 5: "coll"})
    df["pir"] = df["INDFMPIR"]
    df["bmi"] = df["BMXBMI"]
    df["hba1c"] = df["LBXGH"]
    df["diabetes"] = df["DIQ010"] == 1
    # protein per kg adjusted body weight (Devine IBW)
    h_in = df["BMXHT"] / 2.54
    ibw = np.where(df["male"] == 1, 50, 45.5) + 2.3 * (h_in - 60)
    wt = df["BMXWT"]
    df["abw"] = np.where(wt > 1.25 * ibw, ibw + 0.4 * (wt - ibw), wt)
    df["prot_gkg_abw"] = df["prot"] / df["abw"]
    df["prot_gkg_act"] = df["prot"] / wt
    df["prot_lt12"] = (df["prot_gkg_abw"] < 1.2).astype(float).where(df["prot_gkg_abw"].notna())
    df["prot_lt08"] = (df["prot_gkg_act"] < 0.8).astype(float).where(df["prot_gkg_act"].notna())
    df["prot_pct_e"] = 100 * df["prot"] * 4 / df["kcal"].clip(lower=1)
    for k in ["prot", "fibe", "calc", "iron"]:
        df[f"{k}_per1000"] = df[k] / (df["kcal"].clip(lower=1) / 1000)
    # energy plausibility (Mifflin-St Jeor)
    bmr = 10 * wt + 6.25 * df["BMXHT"] - 5 * df["age"] + np.where(df["male"] == 1, 5, -161)
    df["ei_bmr"] = df["kcal"] / bmr
    return df


def ear_table(df):
    a, m = df["age"], df["male"] == 1
    return {
        "calc": np.where(m, np.where(a > 70, 1000, 800), np.where(a > 50, 1000, 800)),
        "iron": np.where(m, 6, np.where(a > 50, 5, 8.1)),
        "magn": np.where(m, np.where(a <= 30, 330, 350), np.where(a <= 30, 255, 265)),
        "zinc": np.where(m, 9.4, 6.8), "vita": np.where(m, 625, 500), "vitc": np.where(m, 75, 60),
        "vitd": np.full(len(df), 10.0), "vite": np.full(len(df), 12.0), "fola": np.full(len(df), 320.0),
        "b12": np.full(len(df), 2.0),
        "pota": np.where(m, 3400, 2600),  # AI
        "fibe": np.where(m, np.where(a > 50, 30, 38), np.where(a > 50, 21, 25)),  # AI
    }


# ---------------------------------------------------------------- survey estimation
class Design:
    def __init__(self, df):
        self.psu_codes, self.psu_idx = np.unique(df["psu"].values, return_inverse=True)
        st = pd.Series(df["stratum"].values).groupby(self.psu_idx).first().values
        self.st_codes, self.psu_st = np.unique(st, return_inverse=True)
        self.dof = len(self.psu_codes) - len(self.st_codes)

    def meat(self, U, idx):
        T = np.zeros((len(self.psu_codes), U.shape[1]))
        np.add.at(T, self.psu_idx[idx], U)
        M = np.zeros((U.shape[1], U.shape[1]))
        for h in range(len(self.st_codes)):
            Th = T[self.psu_st == h]
            if len(Th) < 2:
                continue
            C = Th - Th.mean(0)
            M += len(Th) / (len(Th) - 1) * C.T @ C
        return M


def wls(df, des, mask, y, treat, covs, extra_w=None):
    """survey-weighted linear regression (risk difference for binary y); returns coef on treat"""
    sub = df[mask & df[y].notna()]
    for c in covs:
        sub = sub[sub[c].notna()]
    idx = np.where(df.index.isin(sub.index))[0]
    cols, names = [np.ones(len(sub)), sub[treat].astype(float).values], ["const", treat]
    for c in covs:
        if not pd.api.types.is_numeric_dtype(sub[c]):
            dm = pd.get_dummies(sub[c], drop_first=True, dtype=float)
            for k in dm:
                cols.append(dm[k].values); names.append(f"{c}={k}")
        else:
            cols.append(sub[c].astype(float).values); names.append(c)
    X = np.column_stack(cols)
    w = sub["w"].values * (extra_w.loc[sub.index].values if extra_w is not None else 1)
    w = w / w.mean()
    yy = sub[y].astype(float).values
    XtW = X.T * w
    Hi = np.linalg.pinv(XtW @ X)
    b = Hi @ XtW @ yy
    U = X * (w * (yy - X @ b))[:, None]
    V = Hi @ des.meat(U, idx) @ Hi
    se = np.sqrt(V[1, 1])
    t = b[1] / se
    return {"est": b[1], "se": se, "lo": b[1] - 1.96 * se, "hi": b[1] + 1.96 * se,
            "p": 2 * stats.t.sf(abs(t), des.dof), "n": len(sub), "n_treated": int(sub[treat].sum())}


def wmean(df, mask, y):
    s = df[mask & df[y].notna()]
    return np.average(s[y], weights=s["w"]) if len(s) else np.nan


def entropy_balance(df, treat_mask, ctrl_mask, covs):
    """weights for controls so that their survey-weighted covariate means equal the treated ones"""
    X = pd.get_dummies(df[covs], drop_first=True, dtype=float)
    X = (X - X[ctrl_mask | treat_mask].mean()) / (X[ctrl_mask | treat_mask].std() + 1e-9)
    target = np.average(X[treat_mask], axis=0, weights=df.loc[treat_mask, "w"])
    Xc = X[ctrl_mask].values
    q = df.loc[ctrl_mask, "w"].values
    q = q / q.sum()

    def dual(lam):
        z = Xc @ lam
        zmax = z.max()
        return np.log(np.sum(q * np.exp(z - zmax))) + zmax - lam @ target

    res = minimize(dual, np.zeros(X.shape[1]), method="BFGS")
    z = Xc @ res.x
    wts = np.exp(z - z.max())
    wts = wts / wts.mean()
    out = pd.Series(1.0, index=df.index)
    out[ctrl_mask] = wts
    bal = np.abs(np.average(Xc, axis=0, weights=q * wts) - target).max()
    return out, bal


def shrink(df, mask, k):
    """measurement-error shrinkage of 2-day means toward the group mean"""
    s = df[mask]
    both = s[f"{k}_d1"].notna() & s[f"{k}_d2"].notna()
    if both.sum() < 10:
        return s[k]
    sw2 = np.mean((s.loc[both, f"{k}_d1"] - s.loc[both, f"{k}_d2"]) ** 2) / 2
    mu = s[k].mean()
    sb2 = max(s[k].var() - sw2 / s["ndays"].mean(), 1e-9)
    f = np.sqrt(sb2 / (sb2 + sw2 / s["ndays"]))
    return mu + f * (s[k] - mu)


def main():
    df = build().reset_index(drop=True)
    df.to_parquet("data/analysis.parquet", index=False)
    des = Design(df)
    L, out = [], {}

    def P(*a):
        s = " ".join(str(x) for x in a); print(s); L.append(s)

    adult = (df["age"] >= 20) & ~(df["RIDEXPRG"] == 1)
    users = adult & df["glp1"]
    P("== Sample ==")
    P("GLP-1 users with a reliable recall, by cycle:", df[users].groupby("cycle").size().to_dict())
    P("  with diabetes:", int((users & df.diabetes).sum()), " without diabetes:", int((users & ~df.diabetes).sum()),
      " semaglutide/tirzepatide:", int((users & df.sema_tirz).sum()))
    c1_t = adult & df.diabetes & df.glp1
    c1_c = adult & df.diabetes & df.glucose_any & ~df.glp1
    P("C1: GLP-1 users with diabetes", int(c1_t.sum()), "vs other glucose-lowering users", int(c1_c.sum()))
    out["n"] = {"users": int(users.sum()), "c1_treated": int(c1_t.sum()), "c1_control": int(c1_c.sum()),
                "users_by_cycle": df[users].groupby("cycle").size().to_dict()}
    c1 = c1_t | c1_c
    df["T"] = df["glp1"].astype(float)
    covs = ["age", "male", "race", "educ", "pir", "bmi", "hba1c", "insulin", "cycle"]
    df["insulin"] = df["insulin"].astype(float)
    complete = df[covs].notna().all(axis=1)
    eb, bal = entropy_balance(df, c1_t & complete, c1_c & complete, covs)
    P(f"entropy balancing: max standardised imbalance after weighting = {bal:.4f}")
    ear = ear_table(df)
    for k, v in ear.items():
        df[f"inad_{k}"] = (df[k] < v).astype(float).where(df[k].notna())
        if f"ds_{k}" in df:
            tot = df[k] + df[f"ds_{k}"].fillna(0)
            df[f"inadS_{k}"] = (tot < v).astype(float).where(df[k].notna())
    outcomes = ["kcal", "prot_gkg_abw", "prot_lt12", "prot_lt08", "prot_pct_e", "hei", "prot_per1000",
                "fibe_per1000", "calc_per1000", "iron_per1000"] + [f"inad_{k}" for k in ear] + \
               [f"inadS_{k}" for k in ear if f"inadS_{k}" in df]
    rows = []
    for y in outcomes:
        r_adj = wls(df, des, c1, y, "T", covs)
        r_dr = wls(df, des, c1, y, "T", covs, extra_w=eb)
        rows.append({"outcome": y, "users_mean": wmean(df, c1_t, y), "comparators_mean": wmean(df, c1_c, y),
                     "diff_adj": r_adj["est"], "lo_adj": r_adj["lo"], "hi_adj": r_adj["hi"], "p_adj": r_adj["p"],
                     "diff_dr": r_dr["est"], "lo_dr": r_dr["lo"], "hi_dr": r_dr["hi"], "p_dr": r_dr["p"],
                     "n": r_adj["n"], "n_users": r_adj["n_treated"]})
    R = pd.DataFrame(rows)
    R.to_csv("results/c1_main.csv", index=False)
    P("\n== C1 main results (users vs other glucose-lowering drug users, both with diabetes) ==")
    P(R.round(3).to_string(index=False))
    # H1
    k = R.set_index("outcome")
    out["H1_kcal"] = k.loc["kcal", ["users_mean", "comparators_mean", "diff_adj", "lo_adj", "hi_adj", "diff_dr", "lo_dr", "hi_dr"]].to_dict()
    # H2 share below 1.2 g/kg ABW among all users
    out["H2_share_users_lt12"] = wmean(df, users, "prot_lt12")
    out["H2_share_users_lt08_actual"] = wmean(df, users, "prot_lt08")
    out["H2_mean_gkg_abw_users"] = wmean(df, users, "prot_gkg_abw")
    # H3 count of EAR nutrients with higher inadequacy in users
    ears = ["calc", "iron", "magn", "zinc", "vita", "vitc", "vitd", "vite", "fola", "b12"]
    higher = [n for n in ears if k.loc[f"inad_{n}", "lo_dr"] > 0]
    out["H3_ear_nutrients_sig_higher"] = higher
    out["H3_point_higher"] = [n for n in ears if k.loc[f"inad_{n}", "diff_dr"] > 0]
    # H4 HEI
    out["H4_hei"] = k.loc["hei", ["users_mean", "comparators_mean", "diff_dr", "lo_dr", "hi_dr"]].to_dict()
    # H5 negative control: DPP-4 vs other glucose-lowering (no GLP-1)
    nc = c1_c.copy()
    df["T2"] = df["dpp4"].astype(float)
    eb2, bal2 = entropy_balance(df, nc & df.dpp4 & complete, nc & ~df.dpp4 & complete, covs)
    r5 = wls(df, des, nc, "kcal", "T2", covs, extra_w=eb2)
    out["H5_dpp4_kcal"] = {**r5, "n_dpp4": int((nc & df.dpp4).sum()), "balance": bal2}
    P("\nH5 negative control (DPP-4 vs other, kcal):", {kk: round(v, 2) if isinstance(v, float) else v for kk, v in r5.items()})
    # robustness
    rob = []
    for name, m in [("plausible reporters only (EI/BMR>=0.9)", df["ei_bmr"] >= 0.9),
                    ("both recall days", df["ndays"] == 2), ("women", df["male"] == 0), ("men", df["male"] == 1),
                    ("2013-2020 only", df["cycle"].isin(["H", "I", "P"]))]:
        for y in ["kcal", "prot_gkg_abw", "prot_lt12", "hei"]:
            try:
                r = wls(df, des, c1 & m, y, "T", covs, extra_w=eb)
                rob.append({"check": name, "outcome": y, **r})
            except Exception as e:
                rob.append({"check": name, "outcome": y, "note": str(e)})
    for y in ["kcal", "prot_gkg_abw"]:
        s = df[c1].copy()
        X = np.column_stack([np.ones(len(s)), s["T"].values])
        b = np.linalg.lstsq(X, s[y].fillna(s[y].mean()).values, rcond=None)[0]
        rob.append({"check": "unweighted, unadjusted", "outcome": y, "est": b[1]})
    Rb = pd.DataFrame(rob)
    Rb.to_csv("results/robustness.csv", index=False)
    P("\n== Robustness ==")
    P(Rb.round(3).to_string(index=False))
    # shrinkage-adjusted inadequacy prevalence (users vs comparators)
    sh = []
    for kk in ["calc", "magn", "vitd", "vite", "vita", "vitc", "zinc", "fola", "pota", "fibe"]:
        for nm, m in [("users", c1_t), ("comparators", c1_c)]:
            v = shrink(df, m, kk)
            e = pd.Series(ear[kk], index=df.index)[m]
            sh.append({"nutrient": kk, "group": nm,
                       "inadequate_2day": float(np.average((df.loc[m, kk] < e), weights=df.loc[m, "w"])),
                       "inadequate_shrunk": float(np.average((v < e), weights=df.loc[m, "w"]))})
    Sh = pd.DataFrame(sh)
    Sh.to_csv("results/inadequacy_shrunk.csv", index=False)
    P("\n== Inadequacy prevalence, 2-day mean vs measurement-error shrunk ==")
    P(Sh.pivot(index="nutrient", columns="group").round(3).to_string())
    # E-value for kcal (standardised difference)
    sd = df.loc[c1, "kcal"].std()
    dstd = abs(out["H1_kcal"]["diff_dr"]) / sd
    rr = np.exp(0.91 * dstd)
    out["E_value_kcal"] = rr + np.sqrt(rr * (rr - 1))
    # verdict
    n_users = out["n"]["c1_treated"]
    half = (out["H1_kcal"]["hi_dr"] - out["H1_kcal"]["lo_dr"]) / 2
    nc_ok = (r5["lo"] < 0 < r5["hi"]) or abs(r5["est"]) < 100
    out["H1_ci_halfwidth"] = half
    if n_users < 50:
        v = "NO-GO (fewer than 50 users)"
    elif n_users < 100:
        v = "WEAK (50-99 users)"
    elif half <= 250 and nc_ok:
        v = "GO"
    else:
        v = "WEAK (imprecise or negative control failed)"
    out["verdict"] = v
    P("\n== Hypotheses ==")
    P(json.dumps(out, indent=1, default=float))
    open("results/summary.txt", "w").write("\n".join(L))
    json.dump(out, open("results/summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
