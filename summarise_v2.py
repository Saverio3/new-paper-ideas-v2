"""Summarise v2 optimisation (DESIGN_v2.md) -> results/v2_summary.json, results/v2_summary.txt"""
import glob, json
import numpy as np
import pandas as pd


def wq(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return float(x[min(np.searchsorted(c, q), len(x) - 1)])


desc = {}
for c in "HIJ":
    d = pd.read_parquet(f"data/nhanes/DRXFCD_{c}.parquet")
    desc.update(dict(zip(d.DRXFDCD.astype(int), d.DRXFCLD)))
v1 = pd.read_parquet("results/opt_main.parquet")[["SEQN", "cycle", "full_cur_meet_all"]]
out, L = {}, []
variants = sorted({f.split("v2_")[1].rsplit("_part", 1)[0] for f in glob.glob("results/v2_*_part*.parquet")})
for v in variants:
    R = pd.concat([pd.read_parquet(f) for f in glob.glob(f"results/v2_{v}_part*.parquet")], ignore_index=True)
    w = R.w.values
    o = {"n": len(R)}
    for tag in ["all13", "noD", "noD_noO3"]:
        if f"{tag}_feasible" not in R:
            continue
        ok = R[f"{tag}_feasible"].fillna(False).astype(bool).values
        nch = R[f"{tag}_n_changes"].values
        t = {"feasible": float(np.average(ok, weights=w)),
             "le5_changes_and_feasible": float(np.average(ok & (nch <= 5), weights=w)),
             "le3_changes_and_feasible": float(np.average(ok & (nch <= 3), weights=w)),
             "median_changes_if_feasible": wq(nch[ok], w[ok], .5) if ok.any() else None,
             "iqr_changes": [wq(nch[ok], w[ok], .25), wq(nch[ok], w[ok], .75)] if ok.any() else None,
             "median_added": wq(R[f"{tag}_n_added"].values[ok], w[ok], .5) if ok.any() else None,
             "median_cost_if_feasible": wq(R[f"{tag}_cost"].values[ok], w[ok], .5) if ok.any() else None,
             "iqr_cost": [wq(R[f"{tag}_cost"].values[ok], w[ok], .25), wq(R[f"{tag}_cost"].values[ok], w[ok], .75)] if ok.any() else None,
             "mean_targets_met": float(np.average(R[f"{tag}_targets_met"], weights=w)),
             "n_targets": int(R[f"{tag}_n_targets"].iloc[0])}
        sh = pd.Series([k for s in R[f"{tag}_short"] for k in json.loads(s)]).value_counts()
        t["share_short"] = {k: round(float(sum(w[i] for i, s in enumerate(R[f"{tag}_short"]) if k in json.loads(s)) / w.sum()), 3)
                            for k in sh.index}
        adds = {}
        for s, ww in zip(R[f"{tag}_changes"], w):
            for code, g in json.loads(s):
                if g > 0:
                    adds[code] = adds.get(code, 0) + ww
        t["top_added"] = [(desc.get(k, k), round(x / w.sum(), 3)) for k, x in sorted(adds.items(), key=lambda z: -z[1])[:12]]
        cuts = {}
        for s, ww in zip(R[f"{tag}_changes"], w):
            for code, g in json.loads(s):
                if g < 0:
                    cuts[code] = cuts.get(code, 0) + ww
        t["top_reduced"] = [(desc.get(k, k), round(x / w.sum(), 3)) for k, x in sorted(cuts.items(), key=lambda z: -z[1])[:8]]
        low = R.pir.values < 1.3
        m1, m2 = ok & low, ok & ~low
        if m1.sum() > 20 and m2.sum() > 20:
            t["H5_median_changes_low_vs_other"] = [wq(nch[m1], w[m1], .5), wq(nch[m2], w[m2], .5)]
            t["H5_median_cost_low_vs_other"] = [wq(R[f"{tag}_cost"].values[m1], w[m1], .5), wq(R[f"{tag}_cost"].values[m2], w[m2], .5)]
        o[tag] = t
    out[v] = o
m = out["main"]
s = m["noD_noO3"]
cur = v1.merge(out and pd.concat([pd.read_parquet(f) for f in glob.glob("results/v2_main_part*.parquet")])[["SEQN", "cycle", "w"]], on=["SEQN", "cycle"])
h = {"H1_cur_meet_all13": float(np.average(cur.full_cur_meet_all, weights=cur.w)),
     "H2prime_le5_supp_scenario": s["le5_changes_and_feasible"], "H3_median_cost_supp": s["median_cost_if_feasible"],
     "H4_most_short_all13": list(m["all13"]["share_short"].items())[:3],
     "H5": s.get("H5_median_changes_low_vs_other")}
h["H1"] = h["H1_cur_meet_all13"] < 0.15
h["H2prime"] = h["H2prime_le5_supp_scenario"] >= 0.50
h["H3"] = h["H3_median_cost_supp"] is not None and h["H3_median_cost_supp"] <= 1.0
stable = []
for v in ["ear", "cand_strict", "cand_broad"]:
    if v in out and "noD_noO3" in out[v]:
        t = out[v]["noD_noO3"]
        stable.append({"variant": v, "H2prime": t["le5_changes_and_feasible"] >= 0.5,
                       "H3": t["median_cost_if_feasible"] is not None and t["median_cost_if_feasible"] <= 1.0})
h["robustness"] = stable
h["verdict"] = "GO" if (h["H2prime"] and h["H3"] and all(x["H2prime"] == h["H2prime"] and x["H3"] == h["H3"] for x in stable)) \
    else ("WEAK" if not (h["H2prime"] or h["H3"]) else "PARTIAL")
out["hypotheses"] = h
json.dump(out, open("results/v2_summary.json", "w"), indent=1, default=float)
txt = json.dumps(out, indent=1, default=float)
open("results/v2_summary.txt", "w").write(txt)
print(json.dumps(h, indent=1, default=float))
for v in variants:
    for tag in ["all13", "noD", "noD_noO3"]:
        if tag in out[v]:
            t = out[v][tag]
            print(f"{v:12s} {tag:9s} feas {t['feasible']:.3f} <=5 {t['le5_changes_and_feasible']:.3f} <=3 {t['le3_changes_and_feasible']:.3f} "
                  f"med_chg {t['median_changes_if_feasible']} iqr {t['iqr_changes']} cost {t['median_cost_if_feasible']:.2f} iqr {np.round(t['iqr_cost'],2).tolist()} met {t['mean_targets_met']:.2f}/{t['n_targets']}")
print("main supp top added", m["noD_noO3"]["top_added"])
print("main supp top reduced", m["noD_noO3"]["top_reduced"])
print("main all13 short", m["all13"]["share_short"])
