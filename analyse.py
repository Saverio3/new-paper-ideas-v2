"""HFSS bunching analysis, pre-registered in DESIGN.md.
python analyse.py  -> results/*.csv, results/summary.txt"""
import glob, json
import numpy as np
import pandas as pd
from categories import IN_SCOPE, DRINK_TAGS, ALCOHOL_TAGS, PLAIN_EXCLUDE, FRUIT_HEAVY, OWN_LABEL

SEED = 20261210
B = 2000
CONTROLS = ["fr", "de", "es", "it", "be", "nl", "ie"]
SMIN, SMAX = -15, 40

# ------------------------------------------------------------------ NPM 2004/05
E_T = [335 * k for k in range(1, 11)]
SF_T = list(range(1, 11))
SU_T = [4.5, 9, 13.5, 18, 22.5, 27, 31, 36, 40, 45]
NA_T = [90 * k for k in range(1, 11)]
FIB_T = [0.7, 1.4, 2.1, 2.8, 3.5]
PRO_T = [1.6, 3.2, 4.8, 6.4, 8.0]


def pts(v, thr):
    """points = number of thresholds strictly exceeded"""
    v = np.asarray(v, float)
    return (v[:, None] > np.asarray(thr)[None, :]).sum(1)


def npm(df, fibre="zero", fvn=None):
    a = pts(df["kj"], E_T) + pts(df["sfat"], SF_T) + pts(df["sugar"], SU_T) + pts(df["na_mg"], NA_T)
    fib = df["fibre"].fillna(0) if fibre == "zero" else df["fibre"]
    fp = pts(fib.fillna(0), FIB_T)
    pp = pts(df["prot"], PRO_T)
    fvn_pts = np.zeros(len(df), int) if fvn is None else fvn
    c_pp = np.where((a >= 11) & (fvn_pts < 5), 0, pp)
    score = a - (fvn_pts + fp + c_pp)
    if fibre == "exclude":
        score = np.where(df["fibre"].isna(), np.nan, score)
    return pd.Series(score, index=df.index), pd.Series(a, index=df.index)


# ------------------------------------------------------------------ data
def has_any(tags, lst):
    s = tags.fillna("")
    m = pd.Series(False, index=s.index)
    for t in lst:
        m |= s.str.contains(t + ",", regex=False) | s.str.endswith(t)
    return m


def load():
    cols = ["code", "categories_tags", "brands_tags", "created_t", "last_modified_t", "unique_scans_n",
            "data_quality_errors_tags", "energy-kj_100g", "energy-kcal_100g", "energy_100g", "fat_100g",
            "saturated-fat_100g", "sugars_100g", "salt_100g", "sodium_100g", "fiber_100g", "proteins_100g",
            "carbohydrates_100g"] + [f"in_{c}" for c in ["uk"] + CONTROLS]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob("data/off_products_part*.parquet"))],
                   ignore_index=True)
    n0 = len(df)
    kj = df["energy-kj_100g"].fillna(df["energy_100g"])
    kj = kj.where(kj.notna(), df["energy-kcal_100g"] * 4.184)
    na = df["sodium_100g"].where(df["sodium_100g"].notna(), df["salt_100g"] / 2.5) * 1000
    df = df.assign(kj=kj, sfat=df["saturated-fat_100g"], sugar=df["sugars_100g"], na_mg=na,
                   fibre=df["fiber_100g"], prot=df["proteins_100g"], fat=df["fat_100g"],
                   carb=df["carbohydrates_100g"])
    ok = df[["kj", "sfat", "sugar", "na_mg", "prot"]].notna().all(1)
    ok &= df["kj"].between(0, 3800)
    for c in ["sfat", "sugar", "prot", "fat", "carb", "fibre"]:
        ok &= ~(df[c] < 0) & ~(df[c] > 100)
    ok &= ~(df["na_mg"] > 40000)
    ok &= ~(df["sfat"] > df["fat"] + 0.5)
    ok &= ~(df["sugar"] > df["carb"] + 0.5)
    df = df[ok].copy()
    tags = df["categories_tags"]
    df["drink"] = has_any(tags, DRINK_TAGS) & ~has_any(tags, ALCOHOL_TAGS)
    df["alcohol"] = has_any(tags, ALCOHOL_TAGS)
    df["cat"] = None
    for cat, lst in reversed(list(IN_SCOPE.items())):  # first match wins
        df.loc[has_any(tags, lst), "cat"] = cat
    df.loc[has_any(tags, PLAIN_EXCLUDE) & (df["cat"] == "yoghurts"), "cat"] = None
    df["in_scope"] = df["cat"].notna()
    df["has_cat"] = tags.notna()
    df["fruit_heavy"] = has_any(tags, FRUIT_HEAVY)
    eu = df[[f"in_{c}" for c in CONTROLS]].any(axis=1)
    df["uk_only"] = df["in_uk"] & ~eu
    df["uk_any"] = df["in_uk"]
    df["eu"] = eu & ~df["in_uk"]
    df["score"], df["apts"] = npm(df)
    df["score_fibx"], _ = npm(df, fibre="exclude")
    df["dq_error"] = df["data_quality_errors_tags"].notna()
    df["mod_year"] = pd.to_datetime(df["last_modified_t"], unit="s").dt.year
    df["created_year"] = pd.to_datetime(df["created_t"], unit="s").dt.year
    bt = df["brands_tags"].fillna("")
    df["own_label"] = bt.apply(lambda s: any(t.split(":")[-1] in OWN_LABEL for t in s.split(",")))
    df["scans"] = df["unique_scans_n"].fillna(1).clip(lower=1)
    log = {"rows_raw": n0, "rows_clean": len(df), "uk_only": int(df.uk_only.sum()), "eu": int(df.eu.sum()),
           "uk_only_in_scope_food": int((df.uk_only & df.in_scope & ~df.drink).sum()),
           "eu_in_scope_food": int((df.eu & df.in_scope & ~df.drink).sum())}
    return df, log


# ------------------------------------------------------------------ statistics
def hist(sub, col="score", weight=None):
    """category x score count table"""
    s = sub[col]
    m = s.notna()
    sub = sub[m]
    w = None if weight is None else sub[weight]
    t = pd.crosstab(sub["cat"].fillna("_out"), sub[col].astype(int).clip(SMIN, SMAX), values=w,
                    aggfunc="sum" if w is not None else None).fillna(0)
    return t.reindex(columns=range(SMIN, SMAX + 1), fill_value=0)


def L(h, below, above, catw=None):
    """log ratio of products in 'below' scores to 'above' scores; catw reweights rows"""
    h = h if catw is None else h.mul(catw.reindex(h.index).fillna(0), axis=0)
    tot = h.sum(0)
    return np.log(tot[below].sum() / tot[above].sum())


def cat_weights(h_target, h_src):
    """weights making src category mix equal to target's"""
    t = h_target.sum(1) / h_target.values.sum()
    s = h_src.sum(1) / h_src.values.sum()
    return (t / s).replace([np.inf], 0).fillna(0)


def boot_hist(h, rng):
    """multinomial resample of products within the table (product-level bootstrap)"""
    n = int(round(h.values.sum()))
    p = (h.values / h.values.sum()).ravel()
    return pd.DataFrame(rng.multinomial(n, p).reshape(h.shape), index=h.index, columns=h.columns)


def did(hUi, hEi, hUo, hEo, below=(2, 3), above=(4, 5)):
    b, a = list(below), list(above)
    D_in = L(hUi, b, a) - L(hEi, b, a, cat_weights(hUi, hEi))
    D_out = L(hUo, b, a) - L(hEo, b, a)
    return D_in, D_out, D_in - D_out


def with_ci(f, tables, rng, B=B):
    est = f(*tables)
    draws = []
    for _ in range(B):
        draws.append(f(*[boot_hist(t, rng) for t in tables]))
    draws = np.array(draws)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return est, lo, hi, draws


def kleven(h, lo=1, hi=6, deg=5, fitrange=(-10, 30)):
    tot = h.sum(0).loc[fitrange[0]:fitrange[1]]
    x = np.array(tot.index, float)
    y = tot.values.astype(float)
    ex = (x >= lo) & (x <= hi)
    coef = np.polyfit(x[~ex], y[~ex], deg)
    cf = np.polyval(coef, x)
    below = (x >= lo) & (x <= 3)
    above = (x >= 4) & (x <= hi)
    b = (y[below] - cf[below]).sum() / cf[below].mean()
    m = (y[above] - cf[above]).sum() / cf[above].mean()
    return b, m


def knife_edge(sub):
    """share of products whose sugar/satfat/sodium/energy is within 5% below the next points threshold"""
    hit = np.zeros(len(sub), bool)
    for col, thr in [("sugar", SU_T), ("sfat", SF_T), ("na_mg", NA_T), ("kj", E_T)]:
        v = sub[col].values
        t = np.asarray(thr)
        nxt = np.array([t[t >= x].min() if (t >= x).any() else np.nan for x in v])
        hit |= (v <= nxt) & (v > 0.95 * nxt)
    return hit.mean() if len(hit) else np.nan


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(SEED)
    df, log = load()
    out = {"log": log}
    food = df[~df["drink"] & ~df["alcohol"] & df["has_cat"]]
    U, E = food[food.uk_only], food[food.eu]

    def tabs(Uset, Eset, col="score", weight=None):
        return (hist(Uset[Uset.in_scope], col, weight), hist(Eset[Eset.in_scope], col, weight),
                hist(Uset[~Uset.in_scope], col, weight), hist(Eset[~Eset.in_scope], col, weight))

    T = tabs(U, E)
    est, lo, hi, draws = with_ci(lambda *t: np.array(did(*t)), T, rng)
    out["H1_D_in"] = [est[0], lo[0], hi[0]]
    out["D_out"] = [est[1], lo[1], hi[1]]
    out["H2_DDD"] = [est[2], lo[2], hi[2]]
    # raw ratios for plain-language reporting
    out["ratios"] = {k: float(np.exp(L(t, [2, 3], [4, 5]))) for k, t in zip(["UK_in", "EU_in", "UK_out", "EU_out"], T)}
    out["ratios"]["EU_in_reweighted"] = float(np.exp(L(T[1], [2, 3], [4, 5], cat_weights(T[0], T[1]))))
    # H3: rank of the 3|4 split among all splits
    rows = []
    for s in range(-5, 25):
        b, a = (s - 1, s), (s + 1, s + 2)
        try:
            d_in, d_out, ddd = did(*T, below=b, above=a)
        except Exception:
            d_in = d_out = ddd = np.nan
        rows.append({"split": f"{s}|{s+1}", "D_in": d_in, "D_out": d_out, "DDD": ddd})
    sp = pd.DataFrame(rows)
    sp["rank_D_in"] = sp["D_in"].rank(ascending=False)
    sp["rank_DDD"] = sp["DDD"].rank(ascending=False)
    sp.to_csv("results/split_ranks.csv", index=False)
    out["H3_rank_3|4_D_in"] = float(sp.loc[sp.split == "3|4", "rank_D_in"].iloc[0])
    out["H3_rank_3|4_DDD"] = float(sp.loc[sp.split == "3|4", "rank_DDD"].iloc[0])
    # H4 knife edge at score 3 (in scope)
    u3 = U[U.in_scope & (U.score == 3)]
    e3 = E[E.in_scope & (E.score == 3)]
    ke_u = knife_edge(u3)
    # EU reweighted to UK category mix
    w = (u3["cat"].value_counts(normalize=True) / e3["cat"].value_counts(normalize=True)).fillna(0)
    e_hit = []
    for cat, g in e3.groupby("cat"):
        e_hit.append((knife_edge(g), w.get(cat, 0) * len(g)))
    ke_e = np.average([h for h, _ in e_hit], weights=[w_ for _, w_ in e_hit])
    bk = []
    for _ in range(500):
        bu = u3.sample(len(u3), replace=True, random_state=rng.integers(1e9))
        be = e3.sample(len(e3), replace=True, random_state=rng.integers(1e9))
        hits = [(knife_edge(g), w.get(c, 0) * len(g)) for c, g in be.groupby("cat")]
        bk.append(knife_edge(bu) - np.average([h for h, _ in hits], weights=[x for _, x in hits]))
    out["H4_knife_edge"] = {"UK": ke_u, "EU_reweighted": ke_e, "diff": ke_u - ke_e,
                            "ci": list(np.percentile(bk, [2.5, 97.5])), "n_UK_at_3": len(u3), "n_EU_at_3": len(e3)}
    # H5 drinks (descriptive)
    dr = df[df.drink & df.cat.eq("soft_drinks")]
    hU, hE = hist(dr[dr.uk_only]), hist(dr[dr.eu])
    f5 = lambda a, b: L(a, [-1, 0], [1, 2]) - L(b, [-1, 0], [1, 2])
    e5, l5, h5, _ = with_ci(f5, (hU, hE), rng, B=1000)
    out["H5_drinks_D"] = [e5, l5, h5, {"UK": float(np.exp(L(hU, [-1, 0], [1, 2]))), "EU": float(np.exp(L(hE, [-1, 0], [1, 2])))}]
    # positive control: French Nutri-Score 2017 B|C boundary at 2|3 (all foods)
    FR = food[food.in_fr & ~food.in_uk]
    hF, hUall = hist(FR), hist(U)
    fpc = lambda a, b: L(a, [1, 2], [3, 4]) - L(b, [1, 2], [3, 4])
    epc, lpc, hpc, _ = with_ci(fpc, (hF, hUall), rng, B=1000)
    out["positive_control_FR_2|3_vs_UK"] = [epc, lpc, hpc]
    fr_rank = []
    for s in range(-5, 25):
        fr_rank.append((s, L(hF, [s - 1, s], [s + 1, s + 2]) - L(hUall, [s - 1, s], [s + 1, s + 2])))
    fr_rank = pd.DataFrame(fr_rank, columns=["s", "gap"]).assign(rank=lambda d: d.gap.rank(ascending=False))
    out["positive_control_rank_2|3"] = float(fr_rank.loc[fr_rank.s == 2, "rank"].iloc[0])
    # Kleven excess mass (UK in scope) + control-based counterfactual
    out["kleven_UK_in"] = kleven(T[0])
    out["kleven_EU_in"] = kleven(T[1])
    # histograms for the figure
    pd.DataFrame({k: t.sum(0) for k, t in zip(["UK_in", "EU_in", "UK_out", "EU_out"], T)}).to_csv("results/histograms.csv")
    # ---------------- robustness
    rob = []

    json.dump(out, open("results/summary_main.json", "w"), indent=1, default=float)

    def add(name, Ts, below=(2, 3), above=(4, 5), B_=500):
        if min(t.values.sum() for t in Ts) < 50:
            rob.append({"check": name, "note": "too few products", "n_UK_in": int(Ts[0].values.sum()),
                        "n_EU_in": int(Ts[1].values.sum())})
            return
        e, l, h, _ = with_ci(lambda *t: np.array(did(*t, below=below, above=above)), Ts, rng, B=B_)
        rob.append({"check": name, "D_in": e[0], "D_in_lo": l[0], "D_in_hi": h[0], "DDD": e[2], "DDD_lo": l[2], "DDD_hi": h[2],
                    "n_UK_in": int(Ts[0].values.sum()), "n_EU_in": int(Ts[1].values.sum())})

    add("main", T)
    add("window {3} vs {4}", T, (3,), (4,))
    add("window {1,2,3} vs {4,5,6}", T, (1, 2, 3), (4, 5, 6))
    add("fibre missing excluded", tabs(U, E, "score_fibx"))
    add("drop fruit-heavy categories (no FVN data)", tabs(U[~U.fruit_heavy], E[~E.fruit_heavy]))
    Ua = food[food.uk_any]
    add("any-UK products", tabs(Ua, E))
    for c in CONTROLS:
        Ec = food[food[f"in_{c}"] & ~food.in_uk]
        add(f"control = {c.upper()} only", tabs(U, Ec))
    add("weighted by scans", tabs(U, E, weight="scans"))
    add("exclude data-quality errors", tabs(U[~U.dq_error], E[~E.dq_error]))
    add("modified 2023+", tabs(U[U.mod_year >= 2023], E[E.mod_year >= 2023]))
    add("own-label only", tabs(U[U.own_label], E[E.own_label]))
    add("branded only", tabs(U[~U.own_label], E[~E.own_label]))
    pd.DataFrame(rob).to_csv("results/robustness.csv", index=False)
    # per category
    pc = []
    for cat in IN_SCOPE:
        if cat == "soft_drinks":
            continue
        u, e = U[U.cat == cat], E[E.cat == cat]
        hu, he = hist(u), hist(e)
        try:
            r = L(hu, [2, 3], [4, 5]) - L(he, [2, 3], [4, 5])
        except Exception:
            r = np.nan
        nU = int(u.score.isin([2, 3, 4, 5]).sum())
        pc.append({"category": cat, "D": r, "n_UK_2to5": nU, "n_EU_2to5": int(e.score.isin([2, 3, 4, 5]).sum())})
    pd.DataFrame(pc).to_csv("results/per_category.csv", index=False)
    # exploratory: by creation-year cohort
    co = []
    for y in range(2014, 2027):
        u, e = U[U.created_year == y], E[E.created_year == y]
        try:
            d_in, d_out, ddd = did(*tabs(u, e))
        except Exception:
            d_in = d_out = ddd = np.nan
        co.append({"created_year": y, "D_in": d_in, "D_out": d_out, "DDD": ddd,
                   "n_UK_in": int(u.in_scope.sum())})
    pd.DataFrame(co).to_csv("results/cohorts.csv", index=False)
    # verdict
    h1 = out["H1_D_in"][1] > 0
    h2 = out["H2_DDD"][1] > 0
    h3 = out["H3_rank_3|4_D_in"] == 1
    out["verdict"] = "GO" if (h1 and h2 and h3) else ("WEAK" if h1 else "NO-GO")
    json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
