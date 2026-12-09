"""Version 2 of the minimal-change diet optimisation (DESIGN_v2.md).

Changes from v1 (all motivated by the v1 pilot, see DEVIATIONS.md):
1. Added-sugar guard-rail (FPED ADD_SUGARS per food): added sugar may not exceed
   max(current share of energy, 10 %).
2. Explicit, editable candidate food list `candidate_foods.csv` built by stated rules
   (popularity, price available, no sweets/sugary drinks/alcohol/fats-oils, added sugar
   <= 1.5 tsp per 100 g, sodium <= 800 mg per 100 g, excluded keywords). A dietitian can
   override any row with the column `include_override` (1 = include, 0 = exclude).
3. Mixed-integer programme: minimise the NUMBER of foods changed (z binary), then portions
   moved as a tie-breaker.
4. Three target sets per woman: all 13; all but vitamin D; all but vitamin D and EPA+DHA
   (the two nutrients usually advised as supplements before/in pregnancy).
python optimise_v2.py candidates            -> candidate_foods.csv
python optimise_v2.py run <variant> [cycle] -> results/v2_<variant>_<cycle>.parquet
"""
import sys, os, json, warnings, re
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

warnings.filterwarnings("ignore")
import optimise as V1  # data loaders and targets from v1

FPED_FILE = {"H": "FPED_1314.xls", "I": "FPED_1516.xls", "J": "FPED_1718.xls"}
EXCL_WORDS = ["cookie", "cake", "candy", "pie,", "pie ", "doughnut", "frosted", "soft drink", "chips", "french fr",
              "pastry", "brownie", "ice cream", "pudding", "syrup", "energy drink", "fast food", "candies",
              "chocolate", "sweet roll", "danish", "muffin", "pancake", "waffle", "milkshake", "fruit drink",
              "lemonade", "sweetened", "with sugar", "jam", "jelly", "honey", "nfs"]


def fped(c):
    d = pd.read_excel(f"data/ppnap/{FPED_FILE[c]}", sheet_name=0)
    d.columns = [str(x).split(" (")[0] for x in d.columns]
    d["code"] = d["FOODCODE"].astype(int)
    return d.set_index("code")[["ADD_SUGARS", "F_TOTAL", "V_TOTAL", "G_WHOLE", "PF_SEAFD_HI", "PF_EGGS", "D_TOTAL",
                                "V_LEGUMES"]] / 100.0  # per gram


def build_candidates():
    pr = V1.prices()
    rows = []
    for c in V1.CYC:
        p, dens, portion, p95, ncons, cur, cur_d1, desc = V1.load_cycle(c)
        F = fped(c)
        n_w = len(p)
        for code, n in ncons.items():
            if code not in dens.index:
                continue
            d = dens.loc[code]
            rows.append({"code": int(code), "cycle": c, "description": desc.get(code, ""), "share_women": n / n_w,
                         "has_price": code in pr[c].index, "alcohol": d["alco"] > 0,
                         "add_sugar_tsp_100g": float(F["ADD_SUGARS"].get(code, np.nan) * 100),
                         "sodium_mg_100g": float(d["sodi"] * 100), "kcal_100g": float(d["kcal"] * 100)})
    R = pd.DataFrame(rows)
    g = R.groupby("code").agg(description=("description", "first"), share_women=("share_women", "max"),
                              has_price=("has_price", "max"), alcohol=("alcohol", "max"),
                              add_sugar_tsp_100g=("add_sugar_tsp_100g", "max"),
                              sodium_mg_100g=("sodium_mg_100g", "max"), kcal_100g=("kcal_100g", "max"))
    g["group"] = g.index.astype(str).str[0].map({"1": "milk/dairy", "2": "meat/poultry/fish", "3": "eggs",
                                                 "4": "legumes/nuts/seeds", "5": "grains", "6": "fruit",
                                                 "7": "vegetables", "8": "fats/oils", "9": "sweets/beverages"})
    reason = []
    for code, r in g.iterrows():
        why = []
        if r.alcohol: why.append("alcohol")
        dl0 = str(r.description).lower()
        if str(code)[0] == "9": why.append(f"group {r.group}")
        if str(code)[0] == "8" and any(w in dl0 for w in ("oil", "butter", "margarine", "mayonnaise", "dressing",
                                                          "shortening", "lard", "cream cheese", "gravy", "sauce")):
            why.append("fats/oils/sauces")
        if not r.has_price: why.append("no price")
        if r.add_sugar_tsp_100g > 1.5: why.append("added sugar > 1.5 tsp/100g")
        if r.sodium_mg_100g > 800: why.append("sodium > 800 mg/100g")
        dl = str(r.description).lower()
        kw = [w.strip(", ") for w in EXCL_WORDS if w in dl]
        if kw: why.append("keyword: " + "/".join(kw))
        reason.append("; ".join(why))
    g["rule_exclusion"] = reason
    g["include_rule"] = (g["rule_exclusion"] == "").astype(int)
    g["include_override"] = ""
    g["dietitian_notes"] = ""
    g = g.sort_values("share_women", ascending=False)
    if os.path.exists("candidate_foods.csv"):  # keep any expert edits
        old = pd.read_csv("candidate_foods.csv", dtype={"include_override": str, "dietitian_notes": str}).set_index("code")
        for col in ["include_override", "dietitian_notes"]:
            g.loc[g.index.intersection(old.index), col] = old[col].reindex(g.index.intersection(old.index)).fillna("")
    g.reset_index().to_csv("candidate_foods.csv", index=False)
    print(g.include_rule.sum(), "foods pass the rules of", len(g))


def candidate_set(min_share):
    g = pd.read_csv("candidate_foods.csv", dtype={"include_override": str})
    inc = g["include_rule"] == 1
    ov = g["include_override"].fillna("").astype(str).str.strip()
    inc = np.where(ov == "1", True, np.where(ov == "0", False, inc))
    g = g[inc & (g["share_women"] >= min_share)]
    return set(g["code"].astype(int))


def preselect(curg, cand, dens, portion, age, kind, drop, k, price=None):
    """keep the k candidates that best fill this woman's current gaps (per portion)"""
    if k is None or len(cand) <= k:
        return list(cand)
    tg = {kk: v for kk, v in V1.targets(age, kind).items() if kk not in drop}
    own = [f for f in curg.index if f in dens.index]
    cur = {kk: float(dens.loc[own, kk].values @ curg[own].values) for kk in tg}
    gaps = {kk: max(T - cur[kk], 0) / T for kk, T in tg.items() if cur[kk] < T}
    cl = [f for f in cand if f in portion.index]
    D = dens.loc[cl]
    por = portion.loc[cl].clip(lower=1).values
    score = np.zeros(len(cl))
    for kk, gp in gaps.items():
        T = tg[kk]
        score += np.minimum(D[kk].values * por / (T * gp), 1.0)
    keep = set(np.argsort(-score)[:k])
    if price is not None:  # also the k best gap-fillers per dollar
        cost = np.array([price.get(f, np.nan) / 100 for f in cl]) * por
        per_dollar = score / np.where(np.isfinite(cost) & (cost > 0), cost, np.inf)
        keep |= set(np.argsort(-per_dollar)[:k])
    return [cl[i] for i in sorted(keep)]


def solve(curg, cand, dens, portion, ub, sug, age, kind="rda", drop=(), price=None, max_swaps=None,
          objective="swaps", time_limit=12, k=None):
    cand = set(preselect(curg, cand, dens, portion, age, kind, drop, k, price))
    foods = sorted(set(curg.index) | set(cand))
    foods = [f for f in foods if f in dens.index and f in portion.index]
    n = len(foods)
    c0 = np.array([curg.get(f, 0.0) for f in foods])
    port = np.array([max(portion[f], 1.0) for f in foods])
    up = np.array([max(c0[i], ub.get(f, c0[i])) if f in cand else c0[i] for i, f in enumerate(foods)])
    Dn = dens.loc[foods]
    sg = np.array([sug.get(f, 0.0) for f in foods]) * 16.0  # tsp eq -> kcal (4 g x 4 kcal)
    sg = np.nan_to_num(sg)
    tg = {k: v for k, v in V1.targets(age, kind).items() if k not in drop}
    m = len(tg)
    N = 3 * n + m  # x, u, z, s
    A, lo, hi = [], [], []

    def row():
        return np.zeros(N)
    for j, (k, T) in enumerate(tg.items()):
        r = row(); r[:n] = Dn[k].values; r[3 * n + j] = T
        A.append(r); lo.append(T); hi.append(np.inf)
    kcal = Dn["kcal"].values
    E = float(kcal @ c0)
    r = row(); r[:n] = kcal; A.append(r); lo.append(0.95 * E); hi.append(1.05 * E)
    r = row(); r[:n] = Dn["sodi"].values; A.append(r); lo.append(-np.inf); hi.append(max(float(Dn["sodi"].values @ c0), 2300))
    sf = max(9 * float(Dn["sfat"].values @ c0) / max(E, 1), 0.10)
    r = row(); r[:n] = 9 * Dn["sfat"].values - sf * kcal; A.append(r); lo.append(-np.inf); hi.append(0)
    sgs = max(float(sg @ c0) / max(E, 1), 0.10)
    r = row(); r[:n] = sg - sgs * kcal; A.append(r); lo.append(-np.inf); hi.append(0)
    M = np.maximum(up, c0) + 1.0
    for i in range(n):
        r = row(); r[i] = 1; r[n + i] = -1; A.append(r); lo.append(-np.inf); hi.append(c0[i])      # x - u <= c
        r = row(); r[i] = -1; r[n + i] = -1; A.append(r); lo.append(-np.inf); hi.append(-c0[i])    # -x - u <= -c
        r = row(); r[n + i] = 1; r[2 * n + i] = -M[i]; A.append(r); lo.append(-np.inf); hi.append(0)  # u <= M z
    if max_swaps is not None:
        r = row(); r[2 * n:3 * n] = 1; A.append(r); lo.append(-np.inf); hi.append(max_swaps)
    pr = np.array([price.get(f, np.nan) / 100 if price is not None else np.nan for f in foods])
    cons = LinearConstraint(np.array(A), np.array(lo), np.array(hi))
    integ = np.r_[np.zeros(2 * n), np.ones(n), np.zeros(m)]
    # objective: number of foods changed; tie-breakers: portions moved, then cost (1 change = $100)
    base = np.r_[np.nan_to_num(pr) * 0.01, 0.01 / port, np.ones(n), np.zeros(m)]
    if objective == "cost":
        base = np.r_[np.nan_to_num(pr), np.zeros(n), 0.001 * np.ones(n), np.zeros(m)]
    xb_hi = np.r_[up, np.full(n, np.inf), np.ones(n), np.zeros(m)]
    opts = {"time_limit": time_limit, "disp": False, "mip_rel_gap": 0.05}
    res = milp(base, constraints=cons, integrality=integ, bounds=Bounds(np.zeros(N), xb_hi), options=opts)
    feasible = res.status in (0, 1) and res.x is not None and max_swaps is None
    if res.x is None or max_swaps is not None:
        xb_hi[3 * n:] = 1.0
        c = base.copy(); c[3 * n:] = 10.0  # 10 % shortfall on one nutrient costs one extra food change
        res = milp(c, constraints=cons, integrality=integ, bounds=Bounds(np.zeros(N), xb_hi), options=opts)
        if res.x is None:
            return {"status": "fail"}
        feasible = bool(np.all(res.x[3 * n:] < 0.01))
    x, z, s = res.x[:n], res.x[2 * n:3 * n] > 0.5, res.x[3 * n:]
    delta = x - c0
    added = [(int(foods[i]), round(float(delta[i]), 1)) for i in np.argsort(-np.abs(delta)) if z[i]]
    return {"status": "ok", "feasible": feasible, "n_changes": int(z.sum()),
            "n_added": int((z & (delta > 0)).sum()), "n_reduced": int((z & (delta < 0)).sum()),
            "portions": float((np.abs(delta) / port).sum()), "cost": float(np.nansum(delta * pr)),
            "targets_met": int(np.sum(s < 0.01)), "n_targets": m,
            "short": {k: round(float(s[j]), 3) for j, k in enumerate(tg) if s[j] > 0.01}, "changes": added[:10]}


def run(variant, cycles, chunk=0, nchunks=1, subsample=None):
    pr = V1.prices()
    min_share = {"cand_strict": 0.01, "cand_broad": 0.0025}.get(variant, 0.005)
    cand_all = candidate_set(min_share)
    out = []
    for c in cycles:
        if variant == "j_only" and c != "J":
            continue
        p, dens, portion, p95, ncons, cur, cur_d1, desc = V1.load_cycle(c)
        sug = fped(c)["ADD_SUGARS"]
        price = pr[c]
        cand = [f for f in cand_all if f in dens.index and f in price.index]
        cg = (cur_d1 if variant == "day1" else cur).groupby("SEQN")
        kind = "ear" if variant == "ear" else "rda"
        p = p[p.SEQN.isin(cg.groups.keys())].sort_values("SEQN")
        if subsample:
            p = p.sample(n=min(subsample // 3, len(p)), random_state=20261210)
        p = p.iloc[chunk::nchunks]
        sets = {"all13": (), "noD": ("vitd",), "noD_noO3": ("vitd", "epadha")}
        if variant != "main":
            sets.pop("all13")
        for _, row in p.iterrows():
            g = cg.get_group(row.SEQN).set_index("code")["g"]
            rec = {"SEQN": row.SEQN, "cycle": c, "age": row.RIDAGEYR, "pir": row.INDFMPIR, "w": row.WTDRD1 / 3}
            for tag, drop in sets.items():
                kw = dict(kind=kind, drop=drop, price=price)
                if variant == "cost":
                    kw.update(objective="cost", max_swaps=5)
                if variant == "max3":
                    kw.update(max_swaps=3)
                r = solve(g, cand, dens, portion, p95, sug, row.RIDAGEYR, **kw)
                if r["status"] != "ok":
                    rec[f"{tag}_status"] = "fail"; continue
                for k in ["feasible", "n_changes", "n_added", "n_reduced", "portions", "cost", "targets_met", "n_targets"]:
                    rec[f"{tag}_{k}"] = r[k]
                rec[f"{tag}_short"] = json.dumps(r["short"])
                rec[f"{tag}_changes"] = json.dumps(r["changes"])
            out.append(rec)
            if len(out) % 200 == 0:
                print(variant, c, len(out), flush=True)
    pd.DataFrame(out).to_parquet(f"results/v2_{variant}_part{chunk}.parquet", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "candidates":
        build_candidates()
    else:
        a = sys.argv
        run(a[2], list(V1.CYC), chunk=int(a[3]), nchunks=int(a[4]), subsample=(None if a[2] == "main" else 1000))
