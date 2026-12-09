"""Multiverse / specification-curve analysis (pre-registered in DESIGN.md).

python analyse.py grid            -> results/specs.parquet   (all 36,288 specs)
python analyse.py extras          -> results/random_index.csv, results/asthma.csv,
                                     results/reproduction.csv
python analyse.py perm --part k --nparts n -> results/perm_k.parquet
python analyse.py summary         -> results/summary.txt (+ csv tables)
"""
import itertools, sys, time, json
import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261210
INDICES = ["DII", "CDAI", "HEI2015", "AHEI", "DASH", "aMED", "DIGM"]
NATIVE_SIGN = {"DII": 1, "CDAI": -1, "HEI2015": -1, "AHEI": -1, "DASH": -1, "aMED": -1, "DIGM": -1}
DIMS = {
    "E": INDICES, "F": ["sd", "q4"], "D": ["d1", "d2"], "O": ["O1", "O2", "O3"],
    "A": ["18-44", "20-44", "20-40"], "P": ["all", "everpreg"], "C": ["HI", "HIP", "IP"],
    "K": ["K1", "K2", "K3", "K4", "K5", "K6"], "N": ["none", "energy"], "W": ["survey", "unweighted"],
}
CANON = dict(E=None, F="sd", D="d2", O="O1", A="20-44", P="all", C="HIP", K="K4", N="energy", W="survey")
# Appendix A: closest-to-published specifications (approximate; papers differ in details)
REPRO = {
    "DII": dict(F="sd", D="d2", O="O1", A="20-44", P="all", C="HI", K="K5", N="none", W="survey"),
    "CDAI": dict(F="q4", D="d2", O="O1", A="18-44", P="all", C="HI", K="K5", N="none", W="survey"),
    "HEI2015": dict(F="q4", D="d2", O="O1", A="20-44", P="all", C="HIP", K="K5", N="none", W="survey"),
    "AHEI": dict(F="q4", D="d2", O="O1", A="20-44", P="all", C="HIP", K="K5", N="none", W="survey"),
    "DASH": dict(F="q4", D="d2", O="O1", A="20-44", P="all", C="HIP", K="K5", N="none", W="survey"),
    "aMED": dict(F="q4", D="d2", O="O1", A="20-44", P="all", C="HIP", K="K5", N="none", W="survey"),
    "DIGM": dict(F="sd", D="d2", O="O1", A="18-44", P="all", C="HIP", K="K5", N="none", W="survey"),
}
COV = {
    "K1": ["age", "race"],
    "K2": ["age", "race", "educ", "pir", "marital"],
    "K3": ["age", "race", "educ", "pir", "marital", "smoke", "alcohol", "any_mvpa"],
    "K4": ["age", "race", "educ", "pir", "marital", "smoke", "alcohol", "any_mvpa", "diabetes", "hypert"],
}
COV["K5"] = COV["K4"] + ["bmi"]
COV["K6"] = COV["K4"]
CAT = ["race", "educ", "marital", "smoke", "alcohol"]


# ------------------------------------------------------------------ data
def load():
    df = pd.read_parquet("data/analysis.parquet")
    df = df[df["cycle"] != "J"].reset_index(drop=True)  # 2017-18 is inside P; J is for replicate.py only
    df["stratum"] = df["cycle"] + "_" + df["SDMVSTRA"].astype(int).astype(str)
    df["psu"] = df["stratum"] + "_" + df["SDMVPSU"].astype(int).astype(str)
    base = (df["age"].between(18, 44)) & (~df["excl"])
    for d in ["d1", "d2"]:
        kc = df[f"_kcal__{d}"]
        ok = base & kc.between(500, 5000)
        sub = df[ok]
        # CDAI (Wright 2004): sum of z-scores of 6 antioxidants
        cd = 0
        for c in ["vita", "vitc", "vite", "zinc", "sele", "magn"]:
            v = sub[f"_{c}__{d}"]
            cd = cd + (v - v.mean()) / v.std()
        df.loc[ok, f"CDAI__{d}"] = cd
        # AHEI sodium component: deciles, lowest decile = 10
        sod = sub[f"_sodium_per_kcal__{d}"]
        dec = pd.qcut(sod.rank(method="first"), 10, labels=False)
        df.loc[ok, f"AHEI__{d}"] = sub[f"AHEI__{d}"] + (9 - dec) * 10 / 9
        # aMED (Fung 2005): sample-median splits
        m = 0
        for c in ["veg", "leg", "fruit", "nuts", "wg", "fish", "mufa_sfa"]:
            v = sub[f"_{c}__{d}"]
            m = m + (v > v.median()).astype(int)
        v = sub[f"_rpm__{d}"]
        m = m + (v < v.median()).astype(int)
        a = sub[f"_alco__{d}"]
        m = m + a.between(5, 15).astype(int)
        df.loc[ok, f"aMED__{d}"] = m
        # DI-GM (Kase 2024), approximate
        g = 0
        for c in ["avocado", "broccoli", "chickpea", "coffee", "cranberry", "ferm_dairy", "fibe", "green_tea", "soy", "wg"]:
            v = sub[f"_{c}__{d}"]
            med = v.median()
            g = g + ((v > med) if med > 0 else (v > 0)).astype(int)
        for c in ["redmeat", "procmeat", "refined"]:
            v = sub[f"_{c}__{d}"]
            med = v.median()
            g = g + ((v < med) if med > 0 else (v == 0)).astype(int)
        g = g + (sub[f"_fat_e__{d}"] < 40).astype(int)
        df.loc[ok, f"DIGM__{d}"] = g
        for e in INDICES:
            df.loc[~ok, f"{e}__{d}"] = np.nan
            df[f"X_{e}__{d}"] = NATIVE_SIGN[e] * df[f"{e}__{d}"]
    df["base"] = base
    return df


# ------------------------------------------------------------------ estimator
def logit_fit(X, y, w, maxit=50):
    beta = np.zeros(X.shape[1])
    for _ in range(maxit):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = w * p * (1 - p)
        H = (X * W[:, None]).T @ X
        g = X.T @ (w * (y - p))
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(len(beta)), g)
        except np.linalg.LinAlgError:
            return None, None, None
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = np.clip(X @ beta, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    H = (X * (w * p * (1 - p))[:, None]).T @ X
    return beta, H, p


class Design:
    """Taylor-linearised variance for a domain (subpopulation) analysis."""

    def __init__(self, df, cycles):
        rows = df["cycle"].isin(list(cycles)).values
        self.rows = rows
        psu = df.loc[rows, "psu"].values
        st = df.loc[rows, "stratum"].values
        self.psu_codes, psu_idx = np.unique(psu, return_inverse=True)
        self.psu_idx_full = np.full(len(df), -1)
        self.psu_idx_full[rows] = psu_idx
        psu_stratum = pd.Series(st).groupby(psu_idx).first().values
        self.st_codes, self.psu_st = np.unique(psu_stratum, return_inverse=True)
        self.n_h = np.bincount(self.psu_st)
        self.df_design = len(self.psu_codes) - len(self.st_codes)

    def meat(self, U, idx):
        T = np.zeros((len(self.psu_codes), U.shape[1]))
        np.add.at(T, self.psu_idx_full[idx], U)
        M = np.zeros((U.shape[1], U.shape[1]))
        for h in range(len(self.st_codes)):
            Th = T[self.psu_st == h]
            nh = len(Th)
            if nh < 2:
                continue
            C = Th - Th.mean(0)
            M += nh / (nh - 1) * C.T @ C
        return M


def build_X(sub, exposure, F, K, N, d):
    x = sub[exposure].values.astype(float)
    if F == "sd":
        xe = ((x - x.mean()) / x.std())[:, None]
    else:
        q = np.quantile(x, [0.25, 0.5, 0.75])
        cat = np.digitize(x, q, right=True)
        if len(np.unique(cat)) < 4:  # ties (e.g. integer scores): rank-based quartiles
            cat = pd.qcut(pd.Series(x).rank(method="first"), 4, labels=False).values
        xe = np.column_stack([(cat == k).astype(float) for k in (1, 2, 3)])
    cols = [np.ones(len(sub)), *xe.T]
    for c in COV[K]:
        if c in CAT:
            dm = pd.get_dummies(sub[c].astype(str), drop_first=True, dtype=float)
            cols += [dm[k].values for k in dm.columns]
        else:
            v = sub[c].values.astype(float)
            cols.append((v - v.mean()) / (v.std() + 1e-12))
    if N == "energy":
        v = sub[f"_kcal__{d}"].values
        cols.append((v - v.mean()) / v.std())
    X = np.column_stack(cols)
    keep = np.ones(X.shape[1], bool)
    keep[1:] = X[:, 1:].std(0) > 0
    pos = xe.shape[1]  # exposure coefficient = last exposure column (Q4 or SD)
    return X[:, keep], pos


def run_spec(df, designs, s, ycol=None, yarr=None, exposure=None):
    d = s["D"]
    exposure = exposure or f"X_{s['E']}__{d}"
    lo, hi = map(int, s["A"].split("-"))
    m = df["base"].values & df["age"].between(lo, hi).values & df["cycle"].isin(list(s["C"])).values
    if s["P"] == "everpreg":
        m &= df["ever_preg"].values
    ycol = ycol or f"y_{s['O']}"
    y_all = yarr if yarr is not None else df[ycol].values
    m &= ~np.isnan(y_all) & df[exposure].notna().values
    wcol = f"w_{s['C']}_{d}"
    m &= df[wcol].notna().values & (df[wcol].values > 0)
    for c in COV[s["K"]]:
        m &= df[c].notna().values
    if s["K"] == "K6":
        m &= (df["bmi"].values < 30)
    idx = np.where(m)[0]
    if len(idx) < 200:
        return None
    sub = df.iloc[idx]
    y = y_all[idx]
    if y.sum() < 20:
        return None
    X, pos = build_X(sub, exposure, s["F"], s["K"], s["N"], d)
    if s["W"] == "survey":
        w = sub[wcol].values
        w = w / w.mean()
    else:
        w = np.ones(len(idx))
    beta, H, p = logit_fit(X, y, w)
    if beta is None:
        return None
    U = X * (w * (y - p))[:, None]
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    if s["W"] == "survey":
        des = designs[s["C"]]
        V = Hi @ des.meat(U, idx) @ Hi
        dof = des.df_design
    else:
        n, k = X.shape
        V = Hi @ (U.T @ U) @ Hi * n / (n - k)
        dof = np.inf
    b, se = beta[pos], np.sqrt(max(V[pos, pos], 1e-300))
    z = b / se
    pv = 2 * stats.t.sf(abs(z), dof) if np.isfinite(dof) else 2 * stats.norm.sf(abs(z))
    return dict(est=b, se=se, z=z, p=pv, n=len(idx), events=int(y.sum()))


def grid():
    keys = list(DIMS)
    return [dict(zip(keys, v)) for v in itertools.product(*DIMS.values())]


# ------------------------------------------------------------------ commands
def cmd_grid(df, designs):
    out = []
    t0 = time.time()
    G = grid()
    for i, s in enumerate(G):
        r = run_spec(df, designs, s)
        out.append({**s, **(r or {})})
        if i % 2000 == 0:
            print(i, len(G), round(time.time() - t0), flush=True)
    pd.DataFrame(out).to_parquet("results/specs.parquet", index=False)


def cmd_extras(df, designs):
    rng = np.random.default_rng(SEED)
    # reproduction specs
    rep = []
    for e, s in REPRO.items():
        r = run_spec(df, designs, {**s, "E": e})
        rep.append({"E": e, **s, **(r or {})})
    pd.DataFrame(rep).to_csv("results/reproduction.csv", index=False)
    # canonical spec per index + random-index benchmark (H4)
    can = [{"E": e, **{k: v for k, v in CANON.items() if k != "E"}, **(run_spec(df, designs, {**CANON, "E": e}) or {})}
           for e in INDICES]
    pd.DataFrame(can).to_csv("results/canonical.csv", index=False)
    nut = [c for c in df.columns if c.startswith("_n_") and c.endswith("__d2") and c != "_n_kcal__d2"]
    nut = nut[:30]
    Z = df[nut].div(df["_kcal__d2"] / 1000, axis=0)
    Z = np.log1p(Z.clip(lower=0))
    Z = (Z - Z[df["base"]].mean()) / Z[df["base"]].std()
    rnd = []
    for r in range(200):
        wts = rng.normal(size=len(nut))
        df["_RANDOM"] = Z.values @ wts
        res = run_spec(df, designs, {**CANON, "E": "RANDOM"}, exposure="_RANDOM")
        rnd.append({"draw": r, **(res or {})})
    pd.DataFrame(rnd).to_csv("results/random_index.csv", index=False)
    json.dump(nut, open("results/random_index_nutrients.json", "w"))
    # negative-control outcome on a random subset of 2,000 specs
    G = grid()
    pick = rng.choice(len(G), 2000, replace=False)
    neg = []
    for i in pick:
        s = G[i]
        r = run_spec(df, designs, s, ycol="y_asthma")
        neg.append({**s, "spec_id": int(i), **(r or {})})
    pd.DataFrame(neg).to_csv("results/asthma.csv", index=False)


def cmd_perm(df, designs, part, nparts, nperm=500):
    rng = np.random.default_rng(SEED + 1)
    G = grid()
    pick = rng.choice(len(G), 1000, replace=False)
    perms = range(part, nperm, nparts)
    cell = (df["cycle"] + "_" + (df["age"] // 5).astype(int).astype(str)).values
    Y = df[["y_O1", "y_O2", "y_O3"]].values
    res = []
    for k in perms:
        prng = np.random.default_rng([SEED, 7, k])
        Yp = Y.copy()
        for c in np.unique(cell):
            ii = np.where((cell == c) & df["base"].values)[0]
            Yp[ii] = Y[prng.permutation(ii)]
        zs = []
        for i in pick:
            s = G[i]
            col = {"O1": 0, "O2": 1, "O3": 2}[s["O"]]
            r = run_spec(df, designs, s, ycol=f"y_{s['O']}", yarr=Yp[:, col])
            zs.append(np.nan if r is None else r["z"])
        zs = np.array(zs)
        res.append({"perm": k, "median_z": np.nanmedian(zs), "share_sig_pos": np.nanmean((zs > 1.96)),
                    "share_sig_any": np.nanmean(np.abs(zs) > 1.96)})
        print("perm", k, res[-1], flush=True)
    pd.DataFrame(res).to_parquet(f"results/perm_{part}.parquet", index=False)
    # observed values on the same subset
    if part == 0:
        zs = []
        for i in pick:
            r = run_spec(df, designs, G[i])
            zs.append(np.nan if r is None else r["z"])
        zs = np.array(zs)
        json.dump({"median_z": float(np.nanmedian(zs)), "share_sig_pos": float(np.nanmean(zs > 1.96)),
                   "share_sig_any": float(np.nanmean(np.abs(zs) > 1.96))}, open("results/perm_observed.json", "w"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    df = load()
    designs = {c: Design(df, c) for c in DIMS["C"]}
    if cmd == "grid":
        cmd_grid(df, designs)
    elif cmd == "extras":
        cmd_extras(df, designs)
    elif cmd == "perm":
        part = int(sys.argv[sys.argv.index("--part") + 1])
        nparts = int(sys.argv[sys.argv.index("--nparts") + 1])
        cmd_perm(df, designs, part, nparts)
