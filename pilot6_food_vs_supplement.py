"""
Pilot 6: Can everyday food deliver what a fertility supplement delivers, and at what cost?
Reuses the minimal-change diet optimiser of the preconception-swaps pilot (linear programme,
NHANES 2013-2018 women 18-44, USDA Purchase-to-Plate prices) with three target sets:

  NEED   : RDA for the 8 nutrients that both the optimiser and Pregnacare Conception cover
           (folate, iron, vitamin D, B12, zinc, vitamin C, magnesium)
  MATCH  : each woman's current intake PLUS the dose in one Pregnacare Conception tablet
           (folic acid 400 ug = 680 ug DFE; iron 14 mg; vitamin D 20 ug; B12 20 ug; zinc 15 mg;
           vitamin C 90 mg; magnesium 60 mg). Betacarotene not targeted.
  MATCH-noD: MATCH without vitamin D (advised as a supplement for everyone in the UK)

Also: how much of each supplement dose is 'redundant' (the woman already meets the RDA from food).
Supplement price: Pregnacare Conception GBP 8.50 / 30 tablets (UK retailer, Dec 2026) = GBP 0.28/day.
Run from the preconception-swaps folder (data + optimiser live there):
  cd ../wt-preconception-swaps && python ../wt-fert-supp/pilot6_food_vs_supplement.py
"""
import sys, os, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
import optimise as V1
import optimise_v2 as V2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DOSE = {"fola": 680, "iron": 14, "vitd": 20, "b12": 20, "zinc": 15, "vitc": 90, "magn": 60}
KEEP = list(DOSE)
N_SUB = 450
RNG = np.random.default_rng(20261212)
ORIG_TARGETS = V1.targets


def make_targets(kind_map):
    def t(age, kind):
        return kind_map(age)
    return t


def main():
    pr = V1.prices()
    cand_all = V2.candidate_set(0.005)
    rows = []
    for c in V1.CYC:
        p, dens, portion, p95, ncons, cur, cur_d1, desc = V1.load_cycle(c)
        cg = cur.groupby("SEQN")
        p = p[p.SEQN.isin(cg.groups)]
        p = p.sample(n=min(N_SUB // 3, len(p)), random_state=int(RNG.integers(1e9)))
        cand = [f for f in cand_all if f in dens.index and f in portion.index]
        price = pr[c]
        for _, row in p.iterrows():
            g = cg.get_group(row.SEQN).set_index("code")["g"]
            foods = [f for f in g.index if f in dens.index]
            curint = {k: float((dens.loc[foods, k] * g.loc[foods]).sum()) for k in KEEP}
            rda = {k: v for k, v in ORIG_TARGETS(row.RIDAGEYR, "rda").items() if k in KEEP}
            rec = {"SEQN": row.SEQN, "cycle": c, "w": row.WTDRD1 / 3, "age": row.RIDAGEYR,
                   "pir": row.INDFMPIR, "strata": f"{c}_{row.SDMVSTRA}", "psu": f"{c}_{row.SDMVSTRA}_{row.SDMVPSU}"}
            for k in KEEP:
                rec[f"cur_{k}"] = curint[k]
                rec[f"meets_rda_{k}"] = curint[k] >= rda[k]
                # share of the supplement dose that fills a gap to the RDA (rest is surplus)
                rec[f"useful_share_{k}"] = min(max(rda[k] - curint[k], 0), DOSE[k]) / DOSE[k]
            scen = {"NEED": lambda age: {k: v for k, v in ORIG_TARGETS(age, "rda").items() if k in KEEP},
                    "MATCH": lambda age: {k: curint[k] + DOSE[k] for k in KEEP},
                    "MATCH_noD": lambda age: {k: curint[k] + DOSE[k] for k in KEEP if k != "vitd"}}
            for name, fn in scen.items():
                V1.targets = make_targets(fn)
                for obj in ("portions", "cost"):
                    r = V1.solve(g, cand, dens, portion, p95, row.RIDAGEYR, "rda", objective=obj, price=price)
                    tag = f"{name}_{obj}"
                    if r["status"] != "ok":
                        rec[f"{tag}_feasible"] = False; continue
                    rec[f"{tag}_feasible"] = bool(r["feasible"])
                    rec[f"{tag}_portions"] = r["portions_moved"]
                    rec[f"{tag}_swaps"] = r["n_swaps"]
                    rec[f"{tag}_cost"] = r["cost_delta"]
                    rec[f"{tag}_short"] = json.dumps(r["short"])
                    if obj == "portions":
                        rec[f"{tag}_changes"] = json.dumps([(str(desc.get(a, a))[:45], round(b)) for a, b, _ in r["changes"][:5]])
            rows.append(rec)
        print("cycle", c, len(rows), flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(f"{OUT}/pilot6_raw_aggregate_free.parquet", index=False)
    w = R.w.values
    wm = lambda x: float(np.average(x[~np.isnan(x)], weights=w[~np.isnan(x)])) if (~np.isnan(x)).any() else np.nan
    summ = {"n": len(R)}
    summ["already_meet_rda_pct"] = {k: round(100 * wm(R[f"meets_rda_{k}"].astype(float).values), 1) for k in KEEP}
    summ["useful_share_of_dose_pct"] = {k: round(100 * wm(R[f"useful_share_{k}"].values), 1) for k in KEEP}
    for name in ("NEED", "MATCH", "MATCH_noD"):
        for obj in ("portions", "cost"):
            t = f"{name}_{obj}"
            f = R[f"{t}_feasible"].astype(float).values
            ok = f == 1
            cost = R[f"{t}_cost"].values.astype(float)
            sw = R[f"{t}_swaps"].values.astype(float)
            shorts = {}
            for s in R[f"{t}_short"].dropna():
                for k in json.loads(s):
                    shorts[k] = shorts.get(k, 0) + 1
            summ[t] = {"feasible_pct": round(100 * wm(f), 1),
                       "median_swaps_if_feasible": float(np.median(sw[ok])) if ok.any() else None,
                       "median_cost_usd_if_feasible": round(float(np.median(cost[ok])), 2) if ok.any() else None,
                       "p75_cost_usd_if_feasible": round(float(np.percentile(cost[ok], 75)), 2) if ok.any() else None,
                       "nutrients_left_short_count": dict(sorted(shorts.items(), key=lambda x: -x[1]))}
    top = {}
    for s in R["MATCH_noD_portions_changes"].dropna():
        for d, _ in json.loads(s):
            top[d] = top.get(d, 0) + 1
    summ["top_foods_added_MATCH_noD"] = sorted(top.items(), key=lambda x: -x[1])[:12]
    summ["supplement_cost_gbp_per_day"] = 0.28
    json.dump(summ, open(f"{OUT}/pilot6_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
