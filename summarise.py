"""Pre-registered summaries of the optimisation runs -> results/summary.txt, results/summary.json"""
import json, glob
import numpy as np
import pandas as pd

def wq(x, w, q):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, q)])

desc = {}
for c in "HIJ":
    d = pd.read_parquet(f"data/nhanes/DRXFCD_{c}.parquet")
    desc.update(dict(zip(d.DRXFDCD.astype(int), d.DRXFCLD)))
L, out = [], {}
def P(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)
for f in sorted(glob.glob("results/opt_*.parquet")):
    v = f.split("opt_")[1][:-8]
    R = pd.read_parquet(f)
    R = R[R.get("full_status", pd.Series("ok", index=R.index)).ne("fail")]
    w = R.w.values
    o = {"n": len(R)}
    o["cur_meet_all"] = float(np.average(R.full_cur_meet_all, weights=w))
    o["cur_meet_by_nutrient"] = {c[9:]: round(float(np.average(R[c].astype(float), weights=w)), 3)
                                 for c in R.columns if c.startswith("cur_meet_") and c != "cur_meet_all"}
    o["feasible_all13"] = float(np.average(R.full_feasible, weights=w))
    o["feasible_noD"] = float(np.average(R.noD_feasible, weights=w))
    ok = R.noD_feasible.astype(bool)
    o["H2_noD_feasible_le5swaps"] = float(np.average(ok & (R.noD_swaps <= 5), weights=w))
    o["swaps_noD_median"] = wq(R.noD_swaps[ok], w[ok], .5)
    o["swaps_noD_p25_p75"] = [wq(R.noD_swaps[ok], w[ok], .25), wq(R.noD_swaps[ok], w[ok], .75)]
    o["portions_noD_median"] = wq(R.noD_portions[ok], w[ok], .5)
    o["cost_noD_median"] = wq(R.noD_cost[ok], w[ok], .5)
    o["cost_noD_p25_p75"] = [wq(R.noD_cost[ok], w[ok], .25), wq(R.noD_cost[ok], w[ok], .75)]
    o["cur_cost_median"] = wq(R.noD_curcost, w, .5)
    okf = R.full_feasible.astype(bool)
    o["swaps_full_median_if_feasible"] = wq(R.full_swaps[okf], w[okf], .5) if okf.any() else None
    o["cost_full_median_if_feasible"] = wq(R.full_cost[okf], w[okf], .5) if okf.any() else None
    sh = pd.Series([k for s in R.full_short for k in json.loads(s)]).value_counts() / len(R)
    o["share_short_after_opt_full"] = sh.round(3).to_dict()
    sh2 = pd.Series([k for s in R.noD_short for k in json.loads(s)]).value_counts() / len(R)
    o["share_short_after_opt_noD"] = sh2.round(3).to_dict()
    low = R.pir < 1.3
    if (ok & low).sum() > 20 and (ok & ~low).sum() > 20:
        o["H5_swaps_low_vs_high"] = [wq(R.noD_swaps[ok & low], w[ok & low], .5), wq(R.noD_swaps[ok & ~low], w[ok & ~low], .5)]
        o["H5_cost_low_vs_high"] = [wq(R.noD_cost[ok & low], w[ok & low], .5), wq(R.noD_cost[ok & ~low], w[ok & ~low], .5)]
    adds = {}
    for s, ww in zip(R.noD_changes, w):
        for code, g, m in json.loads(s):
            if g > 0:
                adds[code] = adds.get(code, 0) + ww
    tot = w.sum()
    o["top_added_foods"] = [(desc.get(k, k), round(v / tot, 3)) for k, v in sorted(adds.items(), key=lambda x: -x[1])[:15]]
    cuts = {}
    for s, ww in zip(R.noD_changes, w):
        for code, g, m in json.loads(s):
            if g < 0:
                cuts[code] = cuts.get(code, 0) + ww
    o["top_reduced_foods"] = [(desc.get(k, k), round(v / tot, 3)) for k, v in sorted(cuts.items(), key=lambda x: -x[1])[:10]]
    out[v] = o
    P(f"\n===== {v} =====")
    P(json.dumps(o, indent=1, default=float))
m = out["main"]
h = {"H1_cur_meet_all_lt15pct": m["cur_meet_all"] < 0.15, "H2_ge80pct_noD_le5": m["H2_noD_feasible_le5swaps"] >= 0.80,
     "H3_median_cost_le_1usd": m["cost_noD_median"] <= 1.0,
     "H4_vitd_choline_most_binding": list(m["share_short_after_opt_full"])[:2],
     "H5": m.get("H5_swaps_low_vs_high")}
solved = m["n"]
out["hypotheses"] = h
P("\n== Hypotheses (main) ==", json.dumps(h, default=str))
json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
open("results/summary.txt", "w").write("\n".join(L))
