"""Assemble the analysis file: one row per woman, diet indices for day 1 and for
the 2-day mean, outcomes, covariates and survey design. -> data/analysis.parquet
No outcome-exposure association is computed here."""
import warnings
import numpy as np
import pandas as pd
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
from scipy.stats import norm

D = "data/nhanes/"
CYC = {"H": "", "I": "", "P": "P_", "J": ""}  # J (2017-18) used only by replicate.py


def rd(comp, c):
    return pd.read_parquet(f"{D}P_{comp}.parquet" if c == "P" else f"{D}{comp}_{c}.parquet")


# ---------------- nutrients per day ----------------
NUT = {"KCAL": "kcal", "PROT": "prot", "CARB": "carb", "SUGR": "sugr", "FIBE": "fibe", "TFAT": "tfat",
       "SFAT": "sfat", "MFAT": "mfat", "PFAT": "pfat", "CHOL": "chol", "ATOC": "vite", "VARA": "vita",
       "BCAR": "bcar", "VB1": "b1", "VB2": "b2", "NIAC": "niac", "VB6": "b6", "FOLA": "fola",
       "VB12": "b12", "VC": "vitc", "VD": "vitd", "VK": "vitk", "CALC": "calc", "PHOS": "phos",
       "MAGN": "magn", "IRON": "iron", "ZINC": "zinc", "COPP": "copp", "SODI": "sodi", "POTA": "pota",
       "SELE": "sele", "CAFF": "caff", "ALCO": "alco", "P182": "p182", "P183": "p183", "P204": "p204",
       "P205": "p205", "P225": "p225", "P226": "p226", "LZ": "lz", "LYCO": "lyco", "ACAR": "acar"}
FP = ["F_TOTAL", "F_JUICE", "V_TOTAL", "V_DRKGR", "V_LEGUMES", "V_STARCHY_POTATO", "G_WHOLE",
      "G_REFINED", "PF_MPS_TOTAL", "PF_MEAT", "PF_CUREDMEAT", "PF_ORGAN", "PF_POULT", "PF_SEAFD_HI",
      "PF_SEAFD_LOW", "PF_EGGS", "PF_SOY", "PF_NUTSDS", "PF_LEGUMES", "D_TOTAL", "D_YOGURT",
      "D_CHEESE", "ADD_SUGARS", "A_DRINKS"]

KW = {  # DI-GM food items and SSB, from food descriptions (lower-case substring match)
    "avocado": ["avocado", "guacamole"], "broccoli": ["broccoli"],
    "chickpea": ["chickpea", "garbanzo", "hummus"], "cranberry": ["cranberr"],
    "ferm_dairy": ["yogurt", "kefir", "buttermilk", "cheese"], "green_tea": ["green tea"],
}


def day_nutrients(c, day):
    t = rd(f"DR{day}TOT", c)
    keep = {"SEQN": "SEQN"}
    for k, v in NUT.items():
        col = f"DR{day}T{k}"
        if col in t:
            keep[col] = v
    t = t[list(keep)].rename(columns=keep)
    st = rd(f"DR{day}TOT", c)[f"DR{day}DRSTZ"].values
    t["reliable"] = st == 1
    f = pd.read_parquet(f"{D}FPED_DR{day}TOT_{c}.parquet")
    f = f[["SEQN"] + [f"DR{day}T_{x}" for x in FP]].rename(columns={f"DR{day}T_{x}": x for x in FP})
    t = t.merge(f, on="SEQN", how="left")
    # food-level items from the individual foods file
    iff = rd(f"DR{day}IFF", c)[["SEQN", f"DR{day}IFDCD", f"DR{day}IGRMS"]]
    iff.columns = ["SEQN", "code", "grams"]
    fcd = rd("DRXFCD", c)
    fcd = fcd.rename(columns={"DRXFDCD": "code"})
    fcd["desc"] = (fcd["DRXFCLD"].astype(str)).str.lower()
    iff = iff.merge(fcd[["code", "desc"]], on="code", how="left")
    iff["desc"] = iff["desc"].fillna("")
    for k, words in KW.items():
        m = np.zeros(len(iff), bool)
        for w in words:
            m |= iff["desc"].str.contains(w, regex=False).values
        if k == "ferm_dairy":
            m &= ~iff["desc"].str.contains("cheese sauce|cheeseburger|cheese pizza|pizza|macaroni", regex=True).values
        iff[k] = np.where(m, iff["grams"], 0.0)
    code = iff["code"].astype(int).astype(str)
    sweet = (code.str[:3].isin(["924", "925"]) | code.str[:2].isin(["95"]))
    diet = iff["desc"].str.contains("diet|sugar free|sugar-free|zero|unsweetened|low calorie", regex=True)
    iff["ssb"] = np.where(sweet & ~diet, iff["grams"], 0.0)
    iff["coffee_g"] = np.where(iff["desc"].str.contains("coffee", regex=False), iff["grams"], 0.0)
    agg = iff.groupby("SEQN")[list(KW) + ["ssb", "coffee_g"]].sum().reset_index()
    t = t.merge(agg, on="SEQN", how="left")
    return t


# ---------------- indices for one set of intakes ----------------
DII_P = {  # parameter: (effect, global mean, global SD) Shivappa et al. 2014
    "alco": (-0.278, 13.98, 3.72), "b12": (0.106, 5.15, 2.70), "b6": (-0.365, 1.47, 0.74),
    "bcar": (-0.584, 3718, 1720), "caff_g": (-0.110, 8.05, 6.67), "carb": (0.097, 272.2, 40.0),
    "chol": (0.110, 279.4, 51.2), "kcal": (0.180, 2056, 338), "tfat": (0.298, 71.4, 19.4),
    "fibe": (-0.663, 18.8, 4.9), "fola": (-0.190, 273.0, 70.7), "iron": (0.032, 13.35, 3.71),
    "magn": (-0.484, 310.1, 139.4), "mfat": (-0.009, 27.0, 6.1), "niac": (-0.246, 25.90, 11.77),
    "n3": (-0.436, 1.06, 1.06), "n6": (-0.159, 10.80, 7.50), "prot": (0.021, 79.4, 13.9),
    "pfat": (-0.337, 13.88, 3.76), "b2": (-0.068, 1.70, 0.79), "sfat": (0.373, 28.6, 8.0),
    "sele": (-0.191, 67.0, 25.1), "b1": (-0.098, 1.70, 0.66), "vita": (-0.401, 983.9, 518.6),
    "vitc": (-0.424, 118.2, 43.46), "vitd": (-0.446, 6.26, 2.21), "vite": (-0.419, 8.73, 1.49),
    "zinc": (-0.313, 9.84, 2.19),
}


def lin(x, lo, hi, maxpts, reverse=False):
    """Score rising linearly from 0 at lo to maxpts at hi (or the reverse)."""
    s = np.clip((x - lo) / (hi - lo), 0, 1) * maxpts
    return maxpts - s if reverse else s


def indices(x):
    """x: DataFrame of intakes (one person-day or 2-day mean). Returns indices
    in their *native* orientation; orientation is unified in analyse.py."""
    out = pd.DataFrame(index=x.index)
    x = x.copy()
    x["caff_g"] = x["caff"] / 1000.0
    x["n3"] = x["p183"] + x["p205"] + x["p225"] + x["p226"]
    x["n6"] = x["p182"] + x["p204"]
    # DII
    dii = 0
    for k, (eff, mu, sd) in DII_P.items():
        z = (x[k] - mu) / sd
        dii = dii + (2 * norm.cdf(z) - 1) * eff
    out["DII"] = dii
    kc = x["kcal"].clip(lower=1) / 1000.0
    # HEI-2015 (per person)
    hei = (lin(x["F_TOTAL"] / kc, 0, 0.8, 5) + lin((x["F_TOTAL"] - x["F_JUICE"]) / kc, 0, 0.4, 5)
           + lin((x["V_TOTAL"] + x["V_LEGUMES"]) / kc, 0, 1.1, 5)
           + lin((x["V_DRKGR"] + x["V_LEGUMES"]) / kc, 0, 0.2, 5)
           + lin(x["G_WHOLE"] / kc, 0, 1.5, 10) + lin(x["D_TOTAL"] / kc, 0, 1.3, 10)
           + lin((x["PF_MPS_TOTAL"] + x["PF_EGGS"] + x["PF_NUTSDS"] + x["PF_SOY"] + x["PF_LEGUMES"]) / kc, 0, 2.5, 5)
           + lin((x["PF_SEAFD_HI"] + x["PF_SEAFD_LOW"] + x["PF_NUTSDS"] + x["PF_SOY"] + x["PF_LEGUMES"]) / kc, 0, 0.8, 5)
           + lin((x["mfat"] + x["pfat"]) / x["sfat"].clip(lower=0.01), 1.2, 2.5, 10)
           + lin(x["G_REFINED"] / kc, 1.8, 4.3, 10, reverse=True)
           + lin(x["sodi"] / 1000 / kc, 1.1, 2.0, 10, reverse=True)
           + lin(100 * x["ADD_SUGARS"] * 16 / x["kcal"].clip(lower=1), 6.5, 26, 10, reverse=True)
           + lin(100 * x["sfat"] * 9 / x["kcal"].clip(lower=1), 8, 16, 10, reverse=True))
    out["HEI2015"] = hei
    # AHEI-2010 (approx., women; no trans fat). Servings: veg 0.5 cup, fruit 1 cup... per Chiuve 2012
    veg = (x["V_TOTAL"] + x["V_LEGUMES"] - x["V_STARCHY_POTATO"]) / 0.5
    fruit = (x["F_TOTAL"] - x["F_JUICE"]) / 1.0
    wg_g = x["G_WHOLE"] * 28.35 * 0.5  # ~ grams of whole grain (1 oz-eq ~ 16 g whole grain)
    ssb = (x["ssb"] + x["F_JUICE"] * 240) / 240  # 8 fl oz servings
    nl = x["PF_NUTSDS"] / 1.0 + x["PF_LEGUMES"] / 4.0  # 1 oz nuts or 1 serving legumes
    rpm = (x["PF_MEAT"] + x["PF_CUREDMEAT"] + x["PF_ORGAN"]) / 4.0  # 4 oz servings
    epa_dha = (x["p205"] + x["p226"]) * 1000
    pufa_e = 100 * x["pfat"] * 9 / x["kcal"].clip(lower=1)
    drinks = x["alco"] / 14.0
    alc = np.where(drinks < 0.5 / 7, 2.5, np.where(drinks <= 1.5, 10, np.clip(10 * (2.5 - drinks) / 1.0, 0, 10)))
    out["AHEI"] = (lin(veg, 0, 5, 10) + lin(fruit, 0, 4, 10) + lin(wg_g, 0, 75, 10)
                   + lin(ssb, 0, 1, 10, reverse=True) + lin(nl, 0, 1, 10)
                   + lin(rpm, 0, 1.5, 10, reverse=True) + lin(epa_dha, 0, 250, 10)
                   + lin(pufa_e, 2, 10, 10) + alc)  # sodium decile component added in analyse sample
    out["_sodium_per_kcal"] = x["sodi"] / kc
    # DASH (Mellen 2008), per 1000 kcal
    def dash_pt(v, full, half, lower_better):
        if lower_better:
            return np.where(v <= full, 1, np.where(v <= half, 0.5, 0))
        return np.where(v >= full, 1, np.where(v >= half, 0.5, 0))
    k = x["kcal"].clip(lower=1)
    out["DASH"] = (dash_pt(100 * x["sfat"] * 9 / k, 6, 11, True) + dash_pt(100 * x["tfat"] * 9 / k, 27, 32, True)
                   + dash_pt(100 * x["prot"] * 4 / k, 18, 16.5, False) + dash_pt(x["chol"] / kc, 71.4, 107.1, True)
                   + dash_pt(x["fibe"] / kc, 14.8, 9.5, False) + dash_pt(x["magn"] / kc, 238, 158, False)
                   + dash_pt(x["calc"] / kc, 590, 402, False) + dash_pt(x["pota"] / kc, 2238, 1534, False)
                   + dash_pt(x["sodi"] / kc, 1143, 1286, True))
    # aMED / DI-GM / CDAI need sample medians or SDs: return raw components
    for c in ["vita", "vitc", "vite", "zinc", "sele", "magn", "alco", "fibe", "tfat", "kcal"]:
        out["_" + c] = x[c]
    for c in NUT.values():  # raw nutrients for the random-index benchmark
        out["_n_" + c] = x[c]
    out["_veg"] = x["V_TOTAL"] + x["V_LEGUMES"] - x["V_STARCHY_POTATO"]
    out["_leg"] = x["V_LEGUMES"]
    out["_fruit"] = x["F_TOTAL"]
    out["_nuts"] = x["PF_NUTSDS"]
    out["_wg"] = x["G_WHOLE"]
    out["_fish"] = x["PF_SEAFD_HI"] + x["PF_SEAFD_LOW"]
    out["_mufa_sfa"] = x["mfat"] / x["sfat"].clip(lower=0.01)
    out["_rpm"] = x["PF_MEAT"] + x["PF_CUREDMEAT"] + x["PF_ORGAN"]
    out["_redmeat"] = x["PF_MEAT"]
    out["_procmeat"] = x["PF_CUREDMEAT"]
    out["_refined"] = x["G_REFINED"]
    out["_fat_e"] = 100 * x["tfat"] * 9 / k
    out["_soy"] = x["PF_SOY"]
    out["_coffee"] = x["coffee_g"]
    for kk in KW:
        out["_" + kk] = x[kk]
    return out


def main():
    rows = []
    for c in CYC:
        demo = rd("DEMO", c)
        mar = "DMDMARTZ" if c == "P" else "DMDMARTL"
        demo = demo[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", mar, "RIDEXPRG",
                     "INDFMPIR", "SDMVPSU", "SDMVSTRA"]].rename(columns={mar: "marital_raw"})
        demo = demo[demo["RIAGENDR"] == 2]
        rhq = rd("RHQ", c)[["SEQN", "RHQ074", "RHQ076", "RHQ131", "RHD143", "RHD280", "RHQ305"]]
        bmx = rd("BMX", c)[["SEQN", "BMXBMI"]]
        smq = rd("SMQ", c)[["SEQN", "SMQ020", "SMQ040"]]
        diq = rd("DIQ", c)[["SEQN", "DIQ010"]]
        bpq = rd("BPQ", c)[["SEQN", "BPQ020"]]
        paq = rd("PAQ", c)
        paq["any_mvpa"] = ((paq[["PAQ605", "PAQ620", "PAQ650", "PAQ665"]] == 1).any(axis=1)).astype(float)
        paq.loc[paq[["PAQ605", "PAQ620", "PAQ650", "PAQ665"]].isna().all(axis=1), "any_mvpa"] = np.nan
        mcq = rd("MCQ", c)[["SEQN", "MCQ010"]]
        d1 = day_nutrients(c, 1)
        d2 = day_nutrients(c, 2)
        w = rd("DR1TOT", c)
        wcol = "WTDRD1PP" if c == "P" else "WTDRD1"
        w2col = "WTDR2DPP" if c == "P" else "WTDR2D"
        w = w[["SEQN", wcol]].rename(columns={wcol: "wt_d1"})
        w2 = rd("DR2TOT", c)[["SEQN", w2col]].rename(columns={w2col: "wt_d2"})
        df = (demo.merge(rhq, on="SEQN").merge(bmx, on="SEQN", how="left").merge(smq, on="SEQN", how="left")
              .merge(diq, on="SEQN", how="left").merge(bpq, on="SEQN", how="left")
              .merge(paq[["SEQN", "any_mvpa"]], on="SEQN", how="left").merge(mcq, on="SEQN", how="left")
              .merge(w, on="SEQN", how="left").merge(w2, on="SEQN", how="left"))
        d1 = d1[d1["reliable"]].set_index("SEQN")
        d2 = d2[d2["reliable"]].set_index("SEQN")
        num = [cc for cc in d1.columns if cc != "reliable"]
        i1 = indices(d1[num]).add_suffix("__d1")
        both = d1.index.intersection(d2.index)
        mean2 = (d1.loc[both, num] + d2.loc[both, num]) / 2
        i2 = indices(mean2).add_suffix("__d2")
        df = df.merge(i1, left_on="SEQN", right_index=True, how="left").merge(i2, left_on="SEQN", right_index=True, how="left")
        df["cycle"] = c
        # multi-cycle weights: 2013-14 & 2015-16 are 2-year, P is 3.2-year (NCHS guidance)
        rows.append(df)
    df = pd.concat(rows, ignore_index=True).copy()
    yrs = {"H": 2.0, "I": 2.0, "P": 3.2, "J": 2.0}
    for cs in ["HI", "HIP", "IP", "HIJ"]:
        tot = sum(yrs[c] for c in cs)
        for d in ["d1", "d2"]:
            src = "wt_d1" if d == "d1" else "wt_d2"
            df[f"w_{cs}_{d}"] = np.where(df["cycle"].isin(list(cs)), df[src] * df["cycle"].map(yrs) / tot, np.nan)
    # covariates (harmonised)
    df["age"] = df["RIDAGEYR"]
    df["race"] = df["RIDRETH3"].map({1: "mexam", 2: "othhisp", 3: "white", 4: "black", 6: "asian", 7: "other"})
    ed = df["DMDEDUC2"].where(df["DMDEDUC2"].isin([1, 2, 3, 4, 5]))
    df["educ"] = np.where(df["age"] < 20, "u20", ed.map({1: "lths", 2: "lths", 3: "hs", 4: "somecoll", 5: "coll"}))
    df.loc[(df["age"] >= 20) & ed.isna(), "educ"] = np.nan
    mr = df["marital_raw"]
    df["marital"] = np.where(df["cycle"] == "P",
                             mr.map({1: "married", 2: "prev", 3: "never"}),
                             mr.map({1: "married", 6: "married", 2: "prev", 3: "prev", 4: "prev", 5: "never"}))
    df.loc[df["age"] < 20, "marital"] = "u20"
    df["pir"] = df["INDFMPIR"]
    df["smoke"] = np.where(df["SMQ020"] == 2, "never",
                           np.where((df["SMQ020"] == 1) & (df["SMQ040"] == 3), "former",
                                    np.where((df["SMQ020"] == 1) & df["SMQ040"].isin([1, 2]), "current", None)))
    alc = df["_alco__d2"].fillna(df["_alco__d1"])
    df["alcohol"] = pd.cut(alc, [-0.1, 0.0001, 14, 1e9], labels=["none", "moderate", "heavy"]).astype(object)
    df["diabetes"] = df["DIQ010"].map({1: 1.0, 3: 1.0, 2: 0.0})
    df["hypert"] = df["BPQ020"].map({1: 1.0, 2: 0.0})
    df["bmi"] = df["BMXBMI"]
    df["y_O1"] = df["RHQ074"].map({1: 1.0, 2: 0.0})
    df["y_O2"] = df["RHQ076"].map({1: 1.0, 2: 0.0})
    df["y_O3"] = np.where((df["y_O1"] == 1) | (df["y_O2"] == 1), 1.0,
                          np.where((df["y_O1"] == 0) & (df["y_O2"].isin([0]) | df["y_O2"].isna()) , 0.0, np.nan))
    df["y_asthma"] = df["MCQ010"].map({1: 1.0, 2: 0.0})
    df["ever_preg"] = df["RHQ131"] == 1
    df["excl"] = (df["RHD143"] == 1) | (df["RIDEXPRG"] == 1) | (df["RHD280"] == 1) | (df["RHQ305"] == 1)
    df.to_parquet("data/analysis.parquet", index=False)
    print(df.shape)
    print(df.groupby("cycle")[["y_O1", "y_O2", "y_O3"]].count())


if __name__ == "__main__":
    main()
