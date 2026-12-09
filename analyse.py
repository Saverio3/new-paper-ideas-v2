"""Ad-ban search-demand analysis, pre-registered in DESIGN.md.
python analyse.py -> results/summary.json, results/*.csv"""
import glob, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.api as sm
from terms import GROUP, GEOS, BAN_DATE, VOLUNTARY_DATE, TREATED, PLACEBO_FOOD, PLACEBO_NONFOOD

SEED = 20261210
PRODUCT_LED = ["Pringles", "Doritos", "Haribo", "Skittles", "Maltesers", "KitKat", "Oreo", "Nutella", "Kinder",
               "Cadbury", "Ben & Jerry's", "Krispy Kreme", "Coca-Cola", "Fanta", "Red Bull"]
FAST_FOOD = ["McDonald's", "KFC", "Burger King", "Domino's", "Pizza Hut", "Papa John's", "Uber Eats"]
DONORS = [g for g in GEOS if g != "GB"]


def load():
    df = pd.concat([pd.read_csv(f) for f in glob.glob("data/trends/*.csv")], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    pulls = df.groupby(["term", "geo"])["pull"].nunique().rename("n_pulls")
    df = df.groupby(["term", "geo", "date"], as_index=False)["value"].mean()
    zero = df.groupby(["term", "geo"])["value"].apply(lambda v: (v == 0).mean()).rename("zero_share")
    meta = pd.concat([pulls, zero], axis=1).reset_index()
    keep = meta[meta.zero_share <= 0.10][["term", "geo"]]
    df = df.merge(keep, on=["term", "geo"])
    df["y"] = np.log1p(df["value"])
    W = df.pivot_table(index=["term", "date"], columns="geo", values="y")
    return W, meta


def gaps(W, donors=DONORS):
    """GB minus mean of available donors, per term x week"""
    d = [g for g in donors if g in W.columns]
    ok = W["GB"].notna() & W[d].notna().sum(1).ge(2)
    g = (W["GB"] - W[d].mean(1))[ok]
    return g


def beta_term(gs, start, end_post=None, pre_end=None, drop_between=None):
    """mean(post gap) - mean(pre gap) for one term, with HAC SE"""
    t = gs.index.get_level_values("date") if isinstance(gs.index, pd.MultiIndex) else gs.index
    s = pd.Series(gs.values, index=t).sort_index()
    pre_end = pre_end or start
    post = (s.index >= start) & ((s.index <= end_post) if end_post is not None else True)
    pre = s.index < pre_end
    if drop_between is not None:
        pre &= ~((s.index >= drop_between[0]) & (s.index < drop_between[1]))
    m = pre | post
    if post.sum() < 4 or pre.sum() < 26:
        return np.nan, np.nan
    X = sm.add_constant(post[m].astype(float))
    r = sm.OLS(s[m].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
    return r.params[1], r.bse[1]


def all_betas(G, start, **kw):
    out = {}
    for term, gs in G.groupby(level="term"):
        out[term] = beta_term(gs.droplevel("term"), start, **kw)
    return pd.DataFrame(out, index=["beta", "se"]).T


def delta(B, treated=TREATED, control=PLACEBO_FOOD):
    t = B.loc[B.index.intersection(treated), "beta"].mean()
    c = B.loc[B.index.intersection(control), "beta"].mean()
    return t - c, t, c


def scm(W, term, start):
    """synthetic control of GB from donor markets on the pre-period (weights >=0, sum 1)"""
    x = W.loc[term]
    d = [g for g in DONORS if g in x.columns and x[g].notna().all()]
    if "GB" not in x or len(d) < 2:
        return None
    pre = x.index < start
    Y0, y1 = x.loc[pre, d].values, x.loc[pre, "GB"].values
    # intercept-shifted SCM (demeaned, as in Doudchenko & Imbens / Ferman & Pinto)
    Y0c, y1c = Y0 - Y0.mean(0), y1 - y1.mean()
    f = lambda w: np.sum((y1c - Y0c @ w) ** 2)
    res = minimize(f, np.ones(len(d)) / len(d), bounds=[(0, 1)] * len(d),
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    w = res.x
    synth = x[d].values @ w + (y1.mean() - (Y0 @ w).mean())
    gap = x["GB"].values - synth
    post = ~pre
    rmspe_pre = np.sqrt(np.mean(gap[pre] ** 2))
    att = gap[post].mean()
    # in-space placebos: each donor treated in turn, the rest (+GB excluded) as donors
    plac = []
    for g0 in d:
        dd = [g for g in d if g != g0]
        Y0p, y1p = x.loc[pre, dd].values, x.loc[pre, g0].values
        Y0pc, y1pc = Y0p - Y0p.mean(0), y1p - y1p.mean()
        r2 = minimize(lambda w: np.sum((y1pc - Y0pc @ w) ** 2), np.ones(len(dd)) / len(dd),
                      bounds=[(0, 1)] * len(dd), constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
                      method="SLSQP")
        sp = x[dd].values @ r2.x + (y1p.mean() - (Y0p @ r2.x).mean())
        gp = x[g0].values - sp
        plac.append(abs(gp[post].mean()) / max(np.sqrt(np.mean(gp[pre] ** 2)), 1e-9))
    stat = abs(att) / max(rmspe_pre, 1e-9)
    p = (1 + sum(s >= stat for s in plac)) / (1 + len(plac))
    return {"term": term, "att": att, "rmspe_pre": rmspe_pre, "p_inspace": p, "weights": dict(zip(d, np.round(w, 3)))}


def main():
    rng = np.random.default_rng(SEED)
    W, meta = load()
    meta.to_csv("results/series_meta.csv", index=False)
    G = gaps(W)
    out = {"n_terms_GB": int(W["GB"].notna().groupby(level="term").any().sum()),
           "terms_dropped_any_geo": meta[meta.zero_share > .10][["term", "geo"]].values.tolist()}
    vol, ban = pd.Timestamp(VOLUNTARY_DATE), pd.Timestamp(BAN_DATE)
    B = all_betas(G, vol)
    B["group"] = B.index.map(GROUP)
    B.to_csv("results/betas_oct2025.csv")
    d, t, c = delta(B)
    out["main_delta_oct2025"] = {"delta": d, "treated_mean": t, "placebo_food_mean": c,
                                 "pct_effect": float(np.expm1(d))}
    B2 = all_betas(G, ban, drop_between=(vol, ban))
    B2.to_csv("results/betas_jan2026.csv")
    out["alt_delta_jan2026"] = dict(zip(["delta", "treated_mean", "placebo_food_mean"], delta(B2)))
    # placebo-in-time calibration
    post_len = G.index.get_level_values("date").max() - vol
    fakes = []
    for fd in pd.date_range("2023-01-01", "2024-12-31", freq="28D"):
        end = min(fd + post_len, pd.Timestamp("2025-09-30"))
        Gf = G[G.index.get_level_values("date") <= end]
        Bf = all_betas(Gf, fd)
        df_, _, _ = delta(Bf)
        nf, _, _ = delta(Bf, PLACEBO_NONFOOD, PLACEBO_FOOD)
        fakes.append({"fake_date": fd, "delta": df_, "nonfood_delta": nf,
                      "treated_mean": Bf.loc[Bf.index.intersection(TREATED), "beta"].mean()})
    F = pd.DataFrame(fakes)
    F.to_csv("results/placebo_in_time.csv", index=False)
    sd = F["delta"].std()
    out["placebo_in_time"] = {"n": len(F), "sd_delta": sd, "MDE_80pct_power": 2.8 * sd,
                              "MDE_pct": float(np.expm1(2.8 * sd)),
                              "p_two_sided": float((1 + np.sum(np.abs(F["delta"]) >= abs(d))) / (1 + len(F)))}
    # permutation of term labels (treated vs placebo food)
    pool = B.loc[B.index.intersection(TREATED + PLACEBO_FOOD), "beta"].dropna()
    nt = len(B.index.intersection(TREATED))
    perm = []
    for _ in range(1000):
        lab = rng.permutation(pool.index)
        perm.append(pool[lab[:nt]].mean() - pool[lab[nt:]].mean())
    out["perm_term_labels_p"] = float((1 + np.sum(np.abs(perm) >= abs(d))) / 1001)
    # H2
    out["H2"] = {"product_led_minus_placebo": delta(B, PRODUCT_LED)[0],
                 "fast_food_minus_placebo": delta(B, FAST_FOOD)[0]}
    # H3 non-food placebo
    out["H3_nonfood_minus_food_placebo"] = delta(B, PLACEBO_NONFOOD, PLACEBO_FOOD)[0]
    # H4 extra break at the statutory date
    G_post = G[G.index.get_level_values("date") >= vol]
    B4 = all_betas(G_post, ban)
    out["H4_extra_jan_break"] = delta(B4)[0]
    # event study (4-week bins relative to Oct 2025), treated minus placebo food
    dates = G.index.get_level_values("date")
    rel = ((dates - vol).days // 28)
    E = pd.DataFrame({"term": G.index.get_level_values("term"), "bin": rel, "gap": G.values})
    E["group"] = E.term.map(GROUP)
    pre_mean = E[E.bin < 0].groupby("term")["gap"].mean()
    E["dgap"] = E["gap"] - E.term.map(pre_mean)
    ev = E[E.bin >= -13].groupby(["bin", "group"])["dgap"].mean().unstack()
    ev.to_csv("results/event_study.csv")
    # robustness
    rob = []
    for name, donors in [("drop IE", [g for g in DONORS if g != "IE"]), ("US only", ["US"]),
                         ("AU+NZ+CA", ["AU", "NZ", "CA"])]:
        Gr = gaps(W, donors) if len(donors) > 1 else (W["GB"] - W["US"]).dropna()
        Br = all_betas(Gr, vol)
        rob.append({"check": name, "delta": delta(Br)[0]})
    # exploratory: remove pre-period week-of-year pattern of the gap
    wk = G.index.get_level_values("date").isocalendar().week.values
    Gs = pd.Series(G.values, index=G.index)
    pre = G.index.get_level_values("date") < vol
    seas = pd.DataFrame({"term": G.index.get_level_values("term"), "wk": wk, "g": G.values})[pre]
    seas = seas.groupby(["term", "wk"])["g"].mean()
    adj = Gs.values - np.array([seas.get((tm, w), 0) for tm, w in zip(G.index.get_level_values("term"), wk)])
    Ga = pd.Series(adj, index=G.index)
    rob.append({"check": "exploratory: deseasonalised gap", "delta": delta(all_betas(Ga, vol))[0]})
    pd.DataFrame(rob).to_csv("results/robustness.csv", index=False)
    out["robustness"] = rob
    # synthetic control per treated term
    S = [r for r in (scm(W, tm, vol) for tm in TREATED + PLACEBO_FOOD + PLACEBO_NONFOOD
                     if tm in W.index.get_level_values("term")) if r]
    S = pd.DataFrame(S)
    S["group"] = S.term.map(GROUP)
    S.to_csv("results/synthetic_control.csv", index=False)
    out["scm_mean_att"] = S.groupby("group")["att"].mean().to_dict()
    out["scm_share_p_le_1_6_treated"] = float((S[S.group == "treated"].p_inspace <= 1 / 6 + 1e-9).mean())
    # verdict
    mde = out["placebo_in_time"]["MDE_pct"]
    h1 = (d < 0) and out["placebo_in_time"]["p_two_sided"] < 0.05
    h3 = abs(out["H3_nonfood_minus_food_placebo"]) < 2.8 * sd
    if mde > 0.10:
        v = "NO-GO (design too noisy: MDE > 10%)"
    elif h1 and h3:
        v = "GO"
    elif abs(np.expm1(d)) < mde and mde <= 0.05:
        v = "INFORMATIVE-NULL"
    else:
        v = "INCONCLUSIVE"
    out["verdict"] = v
    json.dump(out, open("results/summary.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
