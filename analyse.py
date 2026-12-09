"""Wales universal primary FSM vs England: Reception obesity DiD (DESIGN.md).
python analyse.py -> results/summary.json, results/*.csv"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

SEED = 20261210
YEARS = [2012, 2013, 2014, 2016, 2017, 2018, 2021, 2022, 2023, 2024]  # 2015 (no Wales file), 2019-20 (COVID) out
REF = 2021


def load(include_covid=False):
    e = pd.read_csv("data/raw/fingertips_90319.csv", low_memory=False)
    e = e[e["Area Type"].isin(["District", "UA"]) & (e["Sex"] == "Persons") & e["Category Type"].isna()]
    e["year"] = e["Time period"].str[:4].astype(int)
    e = e.rename(columns={"Area Code": "la", "Value": "obesity", "Denominator": "measured", "Area Name": "name"})
    e = e[["la", "name", "year", "obesity", "measured"]].dropna()
    e["wales"] = 0
    e["london"] = e["la"].str.startswith("E09").astype(int)
    w = pd.read_csv("data/wales_la.csv")
    w = w[w.la != "Wales"].rename(columns={})
    w["name"] = w["la"]
    w["la"] = "W_" + w["la"]
    w = w[["la", "name", "year", "obesity", "measured"]].dropna()
    w["wales"] = 1
    w["london"] = 0
    d = pd.concat([e, w], ignore_index=True)
    yrs = YEARS + ([2019, 2020] if include_covid else [])
    d = d[d.year.isin(yrs) & (d.measured > 0)]
    d["post"] = (d.year >= 2022).astype(int)
    d["treat"] = d.wales * d.post
    return d


def twfe(d, y="obesity", weight=True, extra=None, trend=False):
    """within transformation (LA and year FE) via alternating projections, weighted LS"""
    d = d.copy()
    w = d["measured"].values if weight else np.ones(len(d))
    X = d[["treat"] + (extra or [])].astype(float).values
    Y = d[y].astype(float).values
    if trend:
        d["t"] = d.year - 2018
    cols = [Y] + [X[:, j] for j in range(X.shape[1])]
    g1, g2 = d["la"].values, d["year"].values
    res = []
    for v in cols:
        v = v.copy()
        for _ in range(200):
            m1 = pd.Series(v * w).groupby(g1).transform("sum").values / pd.Series(w).groupby(g1).transform("sum").values
            v = v - m1
            m2 = pd.Series(v * w).groupby(g2).transform("sum").values / pd.Series(w).groupby(g2).transform("sum").values
            v = v - m2
            if np.abs(m1).max() < 1e-10 and np.abs(m2).max() < 1e-10:
                break
        if trend:  # remove LA-specific linear trends (on the FE-demeaned data)
            t = d["t"].values.astype(float)
            out = v.copy()
            for la, idx in pd.Series(range(len(d))).groupby(g1):
                ii = idx.values
                tt = t[ii] - np.average(t[ii], weights=w[ii])
                if np.sum(w[ii] * tt ** 2) > 0:
                    out[ii] = v[ii] - tt * np.sum(w[ii] * tt * v[ii]) / np.sum(w[ii] * tt ** 2)
            v = out
        res.append(v)
    Yt, Xt = res[0], np.column_stack(res[1:])
    XtW = Xt.T * w
    b = np.linalg.solve(XtW @ Xt, XtW @ Yt)
    e = Yt - Xt @ b
    # cluster-robust by LA
    G = pd.Series(range(len(d))).groupby(g1).apply(list)
    meat = np.zeros((len(b), len(b)))
    for ii in G:
        s = (Xt[ii] * (w[ii] * e[ii])[:, None]).sum(0)
        meat += np.outer(s, s)
    bread = np.linalg.inv(XtW @ Xt)
    nc = len(G)
    V = bread @ meat @ bread * nc / (nc - 1)
    return b, np.sqrt(np.diag(V)), (Xt, Yt, w, e, g1)


def wild_bootstrap(d, B=9999, seed=SEED):
    """restricted wild cluster bootstrap (Rademacher) for H0: beta = 0"""
    rng = np.random.default_rng(seed)
    b, se, (Xt, Yt, w, e, g1) = twfe(d)
    t_obs = b[0] / se[0]
    # restricted residuals: under H0 the fitted value is 0 after FE removal
    e0 = Yt.copy()
    clusters = pd.Series(range(len(d))).groupby(g1).apply(np.array)
    XtW = Xt.T * w
    bread = np.linalg.inv(XtW @ Xt)
    ts = []
    for _ in range(B):
        v = np.empty(len(Yt))
        for ii in clusters:
            v[ii] = rng.choice((-1.0, 1.0))
        ystar = e0 * v
        bs = bread @ (XtW @ ystar)
        es = ystar - Xt @ bs
        meat = 0
        for ii in clusters:
            s = (Xt[ii] * (w[ii] * es[ii])[:, None]).sum(0)
            meat = meat + np.outer(s, s)
        sb = np.sqrt((bread @ meat @ bread)[0, 0] * len(clusters) / (len(clusters) - 1))
        ts.append(bs[0] / sb)
    return float(np.mean(np.abs(ts) >= abs(t_obs)))


def placebo_ri(d, n=2000, seed=SEED):
    """randomisation inference: 22 random English LAs labelled as treated"""
    rng = np.random.default_rng(seed)
    eng = d[d.wales == 0].copy()
    las = eng.la.unique()
    out = []
    for _ in range(n):
        pick = set(rng.choice(las, 22, replace=False))
        eng["treat"] = eng.la.isin(pick).astype(int) * eng.post
        out.append(twfe(eng)[0][0])
    return np.array(out)


def event_study(d):
    d = d.copy()
    leads = [y for y in YEARS if y != REF]
    names = []
    for y in leads:
        c = f"ev_{y}"
        d[c] = ((d.year == y) & (d.wales == 1)).astype(int)
        names.append(c)
    d["treat"] = 0  # replaced by event dummies
    b, se, _ = twfe(d.assign(treat=d[names[0]]), extra=names[1:])
    return pd.DataFrame({"year": leads, "coef": b, "se": se})


def synth(d):
    """Wales aggregate vs English regions (donors), pre-period 2012-2018"""
    e = pd.read_csv("data/raw/fingertips_90319.csv", low_memory=False)
    e = e[(e["Area Type"] == "Regions (statistical)") & (e["Sex"] == "Persons") & e["Category Type"].isna()]
    e["year"] = e["Time period"].str[:4].astype(int)
    R = e.pivot_table(index="year", columns="Area Name", values="Value")
    wal = d[d.wales == 1].groupby("year").apply(lambda g: np.average(g.obesity, weights=g.measured))
    yrs = [y for y in YEARS if y in R.index and y in wal.index]
    R, wal = R.loc[yrs], wal.loc[yrs]
    pre = [y for y in yrs if y <= 2018]
    Y0, y1 = R.loc[pre].values, wal.loc[pre].values
    Y0c, y1c = Y0 - Y0.mean(0), y1 - y1.mean()
    k = R.shape[1]
    res = minimize(lambda w: np.sum((y1c - Y0c @ w) ** 2), np.ones(k) / k, bounds=[(0, 1)] * k,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    synth_ = R.values @ res.x + (y1.mean() - (Y0 @ res.x).mean())
    gap = pd.Series(wal.values - synth_, index=yrs)
    return gap, dict(zip(R.columns, np.round(res.x, 3)))


def main():
    d = load()
    out = {"n_la_england": int(d[d.wales == 0].la.nunique()), "n_la_wales": int(d[d.wales == 1].la.nunique()),
           "years": YEARS}
    # descriptive
    desc = d.groupby(["wales", "year"]).apply(lambda g: np.average(g.obesity, weights=g.measured)).unstack(0)
    desc.columns = ["England", "Wales"]
    desc["gap"] = desc.Wales - desc.England
    desc.to_csv("results/descriptive.csv")
    print(desc.round(2))
    b, se, _ = twfe(d)
    out["H1_beta_pp"] = [float(b[0]), float(se[0]), float(b[0] - 1.96 * se[0]), float(b[0] + 1.96 * se[0])]
    out["wild_bootstrap_p"] = wild_bootstrap(d, B=1999)
    ri = placebo_ri(d, n=1000)
    out["RI_p"] = float((1 + np.sum(np.abs(ri) >= abs(b[0]))) / (1 + len(ri)))
    out["RI_sd"] = float(ri.std())
    out["MDE_pp_80"] = float(2.8 * ri.std())
    ev = event_study(d)
    ev.to_csv("results/event_study.csv", index=False)
    pre = ev[ev.year < REF]
    # joint pre-trend test (Wald with cluster-robust SEs, ignoring covariance between leads: conservative proxy)
    chi = float(np.sum((pre.coef / pre.se) ** 2))
    from scipy.stats import chi2
    out["H2_pretrend_chi2"] = chi
    out["H2_pretrend_p"] = float(chi2.sf(chi, len(pre)))
    # H3 dose: first year vs later years
    d3 = d.copy()
    d3["treat"] = ((d3.wales == 1) & (d3.year == 2022)).astype(int)
    d3["late"] = ((d3.wales == 1) & (d3.year >= 2023)).astype(int)
    b3, se3, _ = twfe(d3, extra=["late"])
    out["H3_first_year"] = [float(b3[0]), float(se3[0])]
    out["H3_later_years"] = [float(b3[1]), float(se3[1])]
    # H4 healthy weight not available in England file at same granularity -> overweight incl. obesity instead
    rob = []

    def add(name, dd, **kw):
        bb, ss, _ = twfe(dd, **kw)
        rob.append({"check": name, "beta_pp": bb[0], "se": ss[0], "lo": bb[0] - 1.96 * ss[0], "hi": bb[0] + 1.96 * ss[0]})
    add("main", d)
    add("include COVID years 2019-20", load(include_covid=True))
    add("drop 2021/22", d[d.year != 2021])
    add("England excluding London", d[d.london == 0])
    add("unweighted", d, weight=False)
    add("LA-specific linear trends", d, trend=True)
    dl = d.copy(); p = dl.obesity / 100; dl["obesity"] = np.log(p / (1 - p))
    add("log-odds scale", dl)
    pd.DataFrame(rob).to_csv("results/robustness.csv", index=False)
    out["robustness"] = rob
    gap, wts = synth(d)
    gap.to_csv("results/synth_gap.csv")
    out["synth_post_gap_mean"] = float(gap[gap.index >= 2022].mean())
    out["synth_pre_rmse"] = float(np.sqrt((gap[gap.index <= 2018] ** 2).mean()))
    out["synth_weights"] = wts
    h2 = out["H2_pretrend_p"] > 0.10
    mde_ok = out["MDE_pp_80"] <= 1.0
    lo, hi = out["H1_beta_pp"][2], out["H1_beta_pp"][3]
    if not h2:
        v = "NO-GO (pre-trends)"
    elif hi < 0 and mde_ok:
        v = "GO (obesity fell in Wales relative to England)"
    elif lo > 0:
        v = "OPPOSITE (obesity rose in Wales relative to England)"
    elif mde_ok:
        v = "INFORMATIVE-NULL"
    else:
        v = "UNDERPOWERED"
    out["verdict"] = v
    json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    print(ev.round(3))


if __name__ == "__main__":
    main()
