"""Minimal-change diet optimisation for women of reproductive age (DESIGN.md).
python optimise.py [variant] -> results/opt_<variant>.parquet ; python optimise.py summary"""
import sys, json, warnings
import numpy as np
import pandas as pd
from scipy.optimize import linprog

warnings.filterwarnings("ignore")
D = "data/nhanes/"
CYC = {"H": "2013/2014", "I": "2015/2016", "J": "2017/2018"}
NUTS = {"FDFE": "fola", "IRON": "iron", "CALC": "calc", "VD": "vitd", "VB12": "b12", "CHL": "chol_ine",
        "ZINC": "zinc", "VARA": "vita", "VC": "vitc", "MAGN": "magn", "POTA": "pota", "FIBE": "fibe",
        "P205": "epa", "P226": "dha", "KCAL": "kcal", "SODI": "sodi", "SFAT": "sfat", "ALCO": "alco"}
RDA = {"fola": 400, "iron": 18, "calc": 1000, "vitd": 15, "b12": 2.4, "chol_ine": 425, "zinc": 8, "vita": 700,
       "vitc": 75, "magn": None, "pota": 2600, "fibe": 25, "epadha": 250}
EAR = {"fola": 320, "iron": 8.1, "calc": 800, "vitd": 10, "b12": 2.0, "chol_ine": 425, "zinc": 6.8, "vita": 500,
       "vitc": 60, "magn": None, "pota": 2600, "fibe": 25, "epadha": 250}
TARGETS = list(RDA)


def rd(comp, c):
    return pd.read_parquet(f"{D}{comp}_{c}.parquet")


def load_cycle(c):
    demo = rd("DEMO", c)[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDEXPRG", "INDFMPIR", "SDMVPSU", "SDMVSTRA"]]
    rhq = rd("RHQ", c)[["SEQN", "RHD143", "RHQ200"]]
    w = rd("DR1TOT", c)[["SEQN", "WTDRD1", "DR1DRSTZ"]]
    p = demo.merge(rhq, on="SEQN", how="left").merge(w, on="SEQN")
    p = p[(p.RIAGENDR == 2) & p.RIDAGEYR.between(18, 44) & (p.DR1DRSTZ == 1) & ~(p.RIDEXPRG == 1)
          & ~(p.RHD143 == 1) & ~(p.RHQ200 == 1)].copy()
    recs = []
    for k in (1, 2):
        f = rd(f"DR{k}IFF", c)
        cols = {f"DR{k}I{a}": b for a, b in NUTS.items()}
        f = f[[ "SEQN", f"DR{k}DRSTZ", f"DR{k}IFDCD", f"DR{k}IGRMS"] + list(cols)].rename(
            columns={**cols, f"DR{k}IFDCD": "code", f"DR{k}IGRMS": "g", f"DR{k}DRSTZ": "ok"})
        f = f[f.ok == 1].copy()
        num = list(cols.values()) + ["g"]
        f[num] = f[num].where(f[num].abs() > 1e-9, 0.0)  # SAS transport stores 0 as ~1e-80
        f["day"] = k
        recs.append(f)
    r = pd.concat(recs)
    r["code"] = r["code"].astype(int)
    r["epadha"] = (r["epa"] + r["dha"]) * 1000  # g -> mg
    nut = ["fola", "iron", "calc", "vitd", "b12", "chol_ine", "zinc", "vita", "vitc", "magn", "pota", "fibe",
           "epadha", "kcal", "sodi", "sfat", "alco"]
    dens = r.groupby("code")[nut + ["g"]].sum()
    dens = dens[dens.g > 0]
    dens[nut] = dens[nut].div(dens["g"], axis=0)  # per gram
    women = r[r.SEQN.isin(p.SEQN)]
    portion = women[women.g > 0].groupby("code")["g"].median()
    daily = women.groupby(["SEQN", "day", "code"])["g"].sum().reset_index()
    p95 = daily.groupby("code")["g"].quantile(0.95)
    n_consumers = daily[daily.day == 1].groupby("code")["SEQN"].nunique().sort_values(ascending=False)
    ndays = daily.groupby("SEQN")["day"].nunique()
    cur = daily.groupby(["SEQN", "code"])["g"].sum().div(ndays, level="SEQN").rename("g").reset_index()
    cur_d1 = daily[daily.day == 1].groupby(["SEQN", "code"])["g"].sum().rename("g").reset_index()
    desc = rd("DRXFCD", c).rename(columns={"DRXFDCD": "code", "DRXFCLD": "desc"})[["code", "desc"]]
    desc["code"] = desc["code"].astype(int)
    p["cycle"] = c
    return p, dens, portion, p95, n_consumers, cur, cur_d1, desc.set_index("code")["desc"]


def prices():
    pr = pd.read_csv("data/ppnap/pp_national_average_prices_csv.csv", encoding="latin-1")
    pr["code"] = pr["food_code"].astype(int)
    return {c: pr[pr.year == y].groupby("code")["price_100gm"].mean() for c, y in CYC.items()}


def targets(age, kind):
    t = dict(RDA if kind == "rda" else EAR)
    t["magn"] = (310 if age <= 30 else 320) if kind == "rda" else (255 if age <= 30 else 265)
    return t


def solve(curg, cand, dens, portion, ub, age, kind="rda", drop=(), objective="portions", price=None):
    """curg: Series grams/day by code (current). Returns dict."""
    foods = sorted(set(curg.index) | set(cand))
    foods = [f for f in foods if f in dens.index and f in portion.index]
    n = len(foods)
    c0 = np.array([curg.get(f, 0.0) for f in foods])
    port = np.array([max(portion[f], 1.0) for f in foods])
    up = np.array([max(c0[i], ub.get(f, c0[i])) for i, f in enumerate(foods)])
    for i, f in enumerate(foods):
        if f not in cand:  # foods outside the candidate list can only be reduced
            up[i] = c0[i]
    Dn = dens.loc[foods]
    tg = {k: v for k, v in targets(age, kind).items() if k not in drop}
    # variables: x (n), u (n), s (len tg) shortfall fractions
    m = len(tg)
    A, b = [], []
    for j, (k, T) in enumerate(tg.items()):           # -(dens x) - T s <= -T
        row = np.zeros(2 * n + m); row[:n] = -Dn[k].values; row[2 * n + j] = -T
        A.append(row); b.append(-T)
    E = float(Dn["kcal"].values @ c0)
    row = np.zeros(2 * n + m); row[:n] = Dn["kcal"].values; A.append(row); b.append(1.05 * E)
    row = np.zeros(2 * n + m); row[:n] = -Dn["kcal"].values; A.append(row); b.append(-0.95 * E)
    na0 = float(Dn["sodi"].values @ c0)
    row = np.zeros(2 * n + m); row[:n] = Dn["sodi"].values; A.append(row); b.append(max(na0, 2300))
    sf_share = max(9 * float(Dn["sfat"].values @ c0) / max(E, 1), 0.10)
    row = np.zeros(2 * n + m); row[:n] = 9 * Dn["sfat"].values - sf_share * Dn["kcal"].values; A.append(row); b.append(0)
    for i in range(n):                                  # u >= |x - c|
        r1 = np.zeros(2 * n + m); r1[i] = 1; r1[n + i] = -1; A.append(r1); b.append(c0[i])
        r2 = np.zeros(2 * n + m); r2[i] = -1; r2[n + i] = -1; A.append(r2); b.append(-c0[i])
    bounds = [(0, up[i]) for i in range(n)] + [(0, None)] * n
    pr = np.array([price.get(f, np.nan) / 100 if price is not None else np.nan for f in foods])
    if objective == "portions":
        cobj = np.r_[np.zeros(n), 1 / port]
    else:  # cheapest diet within 10 portions moved
        cobj = np.r_[np.nan_to_num(pr, nan=0.0), np.zeros(n)]
        row = np.zeros(2 * n + m); row[n:2 * n] = 1 / port; A.append(row); b.append(10)
    A = np.array(A); b = np.array(b)
    # strict: s fixed at 0
    res = linprog(np.r_[cobj, np.zeros(m)], A_ub=A, b_ub=b, bounds=bounds + [(0, 0)] * m, method="highs")
    feasible = res.status == 0
    if not feasible:  # goal programming: shortfall weight 100 per 100 % short
        res = linprog(np.r_[cobj, np.full(m, 100.0)], A_ub=A, b_ub=b, bounds=bounds + [(0, 1)] * m, method="highs")
        if res.status != 0:
            return {"status": "fail"}
    x = res.x[:n]
    s = res.x[2 * n:]
    delta = x - c0
    moved = np.abs(delta) / port
    swaps = moved >= 0.25
    cost = np.nansum(delta * pr)
    cur_meet = {k: float(Dn[k].values @ c0) >= T * 0.999 for k, T in tg.items()}
    added = [(foods[i], float(delta[i]), float(moved[i])) for i in np.argsort(-moved) if swaps[i]]
    return {"status": "ok", "feasible": feasible, "portions_moved": float(moved.sum()), "n_swaps": int(swaps.sum()),
            "cost_delta": float(cost), "cur_cost": float(np.nansum(c0 * pr)),
            "short": {k: float(s[j]) for j, k in enumerate(tg) if s[j] > 0.01},
            "cur_meet_all": all(cur_meet.values()), "cur_meet": cur_meet, "changes": added[:8]}


def run(variant):
    pr = prices()
    out = []
    for c in CYC:
        if variant == "j_only" and c != "J":
            continue
        p, dens, portion, p95, ncons, cur, cur_d1, desc = load_cycle(c)
        price = pr[c]
        excl = dens.index[(dens["alco"] > 0)]
        priced = set(price.index)
        ranked = [f for f in ncons.index if f not in set(excl) and f in priced and str(f)[:3] not in ("940", "941")
                  and not str(f).startswith("117")]
        N = {"cand100": 100, "cand400": 400}.get(variant, 200)
        cand = ranked[:N]
        if variant == "no_fortified":
            cand = [f for f in cand if not str(f).startswith("57") and "fortified" not in str(desc.get(f, "")).lower()]
        cg = (cur_d1 if variant == "day1" else cur).groupby("SEQN")
        kind = "ear" if variant == "ear" else "rda"
        obj = "cost" if variant == "cost" else "portions"
        for _, row in p.iterrows():
            if row.SEQN not in cg.groups:
                continue
            g = cg.get_group(row.SEQN).set_index("code")["g"]
            r_full = solve(g, cand, dens, portion, p95, row.RIDAGEYR, kind, objective=obj, price=price)
            r_nod = solve(g, cand, dens, portion, p95, row.RIDAGEYR, kind, drop=("vitd",), objective=obj, price=price)
            rec = {"SEQN": row.SEQN, "cycle": c, "age": row.RIDAGEYR, "pir": row.INDFMPIR, "w": row.WTDRD1 / 3,
                   "psu": row.SDMVPSU, "strata": f"{c}_{row.SDMVSTRA}"}
            for tag, r in (("full", r_full), ("noD", r_nod)):
                if r["status"] != "ok":
                    rec[f"{tag}_status"] = "fail"; continue
                rec.update({f"{tag}_feasible": r["feasible"], f"{tag}_portions": r["portions_moved"],
                            f"{tag}_swaps": r["n_swaps"], f"{tag}_cost": r["cost_delta"], f"{tag}_curcost": r["cur_cost"],
                            f"{tag}_short": json.dumps(r["short"]), f"{tag}_cur_meet_all": r["cur_meet_all"],
                            f"{tag}_changes": json.dumps([(int(a), round(b, 1), round(m_, 2)) for a, b, m_ in r["changes"]])})
                if tag == "full":
                    for k, v in r["cur_meet"].items():
                        rec[f"cur_meet_{k}"] = v
            out.append(rec)
        print(variant, c, len(out), flush=True)
    pd.DataFrame(out).to_parquet(f"results/opt_{variant}.parquet", index=False)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "main")
