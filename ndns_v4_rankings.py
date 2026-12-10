"""
NDNS second-day study - v4 (final checks before drafting):
  1. Corrected red-meat flag: NHS/SACN advise people eating MORE THAN 90 g/day (cooked) to cut to 70 g.
     Trigger is now > 90 g (70 g kept as sensitivity). All other limits unchanged (checked vs SACN/NHS/CMO).
  2. 'Any dietitian' multiverse:
       A) 1,000 random priority ORDERS: the goal = the highest-ranked problem present (how a ranked list is used)
       B) 1,000 random importance SCORES (integers 1-5 per problem, like a dietitian's scoring) x 2 severity scales
     + named scenarios: 'public-health first' and 'clinical safety first' orders.
  3. 'Was this a typical day?': re-run keeping only people whose 4 days were all reported as usual amounts.
Needs ndns_second_day.py and ndns_second_day_v2.py in the same folder. Aggregate output only -> ./ndns_results_v4/

    python ndns_v4_rankings.py "C:\\path\\to\\UKDA-6533-tab"  [--quick]
"""
import os, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1
import ndns_second_day_v2 as V2

OUT = "ndns_results_v4"
os.makedirs(OUT, exist_ok=True)
NRAND = 150 if V1.QUICK else 1000
B_REPS = 50 if V1.QUICK else 300
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ---------------- 'typical day' variable carried through the loader as an extra atom
QCOLS = ["UsualFoodQuantity", "FoodQuantity"]
QMAP = {}
_orig = V1.atoms_from_days


def atoms_q(d):
    A = _orig(d)
    col = next((c for c in QCOLS if c in d.columns), None)
    if col is None:
        A["usualq"] = -1.0
    else:
        s = d[col].astype(str).str.strip().str.lower()
        codes = []
        for v in s:
            if v in ("nan", "", "none", "-1", "-8", "-9", "-1.0", "-8.0", "-9.0"):
                codes.append(-1.0)
            else:
                if v not in QMAP:
                    QMAP[v] = float(len(QMAP))
                codes.append(QMAP[v])
        A["usualq"] = codes
    return A


V1.NUT = V1.NUT + QCOLS
_vlog = V1.log
V1.log = lambda *a: None if ("lacks" in " ".join(map(str, a)) and "FoodQuantity" in " ".join(map(str, a))) else _vlog(*a)
V1.ATOMS = V1.ATOMS + ["usualq"]
V1.atoms_from_days = atoms_q
QI = V1.ATOMS.index("usualq")

# ---------------- limits
V2.BASE[2] = ("redmeat_high", "redmeat_g", "high", 90)          # NHS/SACN trigger
NAMES = [b[0] for b in V2.BASE]
ORDERS = {  # named scenarios (most important first)
    "public_health_first": ["fruitveg_low", "fibre_low", "sodium_high", "satfat_high", "freesug_high", "redmeat_high",
                            "alcohol_high", "calcium_low", "iron_low", "protein_low"],
    "clinical_safety_first": ["iron_low", "alcohol_high", "protein_low", "calcium_low", "redmeat_high", "satfat_high",
                              "freesug_high", "sodium_high", "fibre_low", "fruitveg_low"]}
DEFIC = [NAMES.index(x) for x in ("iron_low", "protein_low", "calcium_low")]


def lexi_top(F, order_idx):
    """F: n x K bool flags; order_idx: flag indices, most important first -> chosen flag index or -1"""
    G = F[:, order_idx]
    t = np.array(order_idx)[G.argmax(1)]
    t[~G.any(1)] = -1
    return t


def wtop(S, w):
    X = S * w
    t = X.argmax(1)
    t[X.max(1) <= 0] = -1
    return t


def eval_tops(T1, T12, R, F_ref, w):
    has = F_ref.any(1)
    n = len(T1)
    nap = lambda T: V1.wavg(np.where(T >= 0, ~F_ref[np.arange(n), np.clip(T, 0, None)], True)[has], w[has])
    a, b = V1.wavg(T1 == R, w), V1.wavg(T12 == R, w)
    return {"day1": a, "days12": b, "gain": b - a, "kappa1": V1.kappa(T1, R, w), "kappa12": V1.kappa(T12, R, w),
            "notaproblem_day1": nap(T1), "notaproblem_days12": nap(T12)}


def run_block(B, rng):
    w = B.w
    out = {}
    # severity matrices (unweighted) for the three views, two scales
    S = {}
    for scale in ("std", "rel"):
        sc = V2.Scorer("equal", scale, 5, B.age, B.male, B.V4)
        S[scale] = [sc.sev(V) for V in (B.V[0], B.V12, B.V34)]
    F = [s > 0 for s in S["rel"]]
    # 1) headline rules with corrected red-meat trigger (and the old 70 g for comparison)
    for lim in (90, 70):
        V2.BASE[2] = ("redmeat_high", "redmeat_g", "high", lim)
        for spec in (V2.PRIMARY, V2.RECOMMENDED):
            m = V2.metrics(B, spec, rng, sim_reps=2 if V1.QUICK else 4, deep=False)
            out[f"redmeat{lim}|{'_'.join(map(str, spec))}"] = {k: m[k] for k in
                ("day1_vs_ref34", "days12_vs_ref34", "gain", "day1_vs_day2", "most_common_top", "most_common_top_share",
                 "top3_coverage", "day1_goal_not_a_problem_in_ref", "days12_goal_not_a_problem_in_ref",
                 "rule_share_asked", "rule_nobody", "rule_everyone", "rule_conf", "rule_random", "rule_share_of_gain",
                 "sim_1day", "sim_2days")}
    V2.BASE[2] = ("redmeat_high", "redmeat_g", "high", 90)
    # 2a) named orders, with cluster-bootstrap CIs
    for nm, order in ORDERS.items():
        oi = [NAMES.index(x) for x in order]
        T1, T12, R = (lexi_top(f, oi) for f in F)
        e = eval_tops(T1, T12, R, F[2], w)

        def bf(i):
            a, b = V1.wavg((T1 == R)[i], w[i]), V1.wavg((T12 == R)[i], w[i])
            return [a, b, b - a]
        lo, hi = V1.cluster_boot(bf, B.I.psu.values, rng, B_REPS)
        e["CI95_[day1,days12,gain]"] = [[round(x, 4), round(y, 4)] for x, y in zip(lo, hi)]
        dist = {NAMES[k]: round(V1.wavg(R == k, w), 3) for k in range(len(NAMES))}
        dist["none"] = round(V1.wavg(R == -1, w), 3)
        e["reference_top_distribution"] = dist
        out[f"order|{nm}"] = e
    # 2b) random orders
    rows = []
    for k in range(NRAND):
        oi = list(rng.permutation(len(NAMES)))
        T1, T12, R = (lexi_top(f, oi) for f in F)
        e = eval_tops(T1, T12, R, F[2], w)
        e.update({"family": "random_order", "deficiency_mean_position": float(np.mean([oi.index(d) for d in DEFIC])),
                  "first": NAMES[oi[0]]})
        rows.append(e)
    # 2c) random importance scores 1-5 (two severity scales)
    for scale in ("std", "rel"):
        for k in range(NRAND):
            wt = rng.integers(1, 6, len(NAMES)).astype(float)
            T1, T12, R = (wtop(s, wt) for s in S[scale])
            e = eval_tops(T1, T12, R, F[2], w)
            e.update({"family": f"random_scores_{scale}", "deficiency_mean_score": float(wt[DEFIC].mean())})
            rows.append(e)
    RR = pd.DataFrame(rows)
    RR.round(4).to_csv(f"{OUT}/{B.name}_random_rankings.csv", index=False)
    summ = {}
    for fam, g in RR.groupby("family"):
        summ[fam] = {"n_rankings": len(g), "gain>0_share": float((g.gain > 0).mean()),
                     "gain_median": float(g.gain.median()), "gain_p5": float(g.gain.quantile(.05)),
                     "gain_p95": float(g.gain.quantile(.95)), "gain_min": float(g.gain.min()),
                     "day1_median": float(g.day1.median()), "day1_p5": float(g.day1.quantile(.05)),
                     "day1_p95": float(g.day1.quantile(.95)),
                     "kappa_gain>0_share": float((g.kappa12 > g.kappa1).mean()),
                     "kappa1_median": float(g.kappa1.median()), "kappa12_median": float(g.kappa12.median()),
                     "notaproblem_day1_median": float(g.notaproblem_day1.median()),
                     "notaproblem_days12_median": float(g.notaproblem_days12.median())}
        drv = "deficiency_mean_position" if fam == "random_order" else "deficiency_mean_score"
        summ[fam]["corr_gain_with_" + drv] = float(np.corrcoef(g[drv], g.gain)[0, 1])
    out["random_rankings_summary"] = summ
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261214)
    log(f"NDNS v4 | TAB: {V1.TAB} | quick={V1.QUICK}")
    res = {}
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        try:
            I, Arr, DOW, flow = V1.load_block(BL)
        except Exception as e:
            log(f"  FAILED: {type(e).__name__}: {e}")
            continue
        B = V2.Block(I, Arr, DOW, BL["name"])
        r = run_block(B, rng)
        # 3) typical days only
        q = Arr[:, :, QI]
        valid = q[q >= 0]
        r["usual_quantity_codes"] = {"mapping_seen": {k: int(v) for k, v in QMAP.items()},
                                     "counts": {str(int(c)): int((valid == c).sum()) for c in np.unique(valid)}}
        if valid.size:
            mode = np.bincount(valid.astype(int)).argmax()
            typical = (q == mode).all(1)
            r["typical_all4_share"] = float(typical.mean())
            r["typical_modal_code"] = int(mode)
            if typical.sum() >= 200:
                Bt = V2.Block(I[typical].reset_index(drop=True), Arr[typical], DOW[typical], BL["name"] + "_typical")
                rt = run_block(Bt, rng)
                r["typical_days_only"] = {k: v for k, v in rt.items() if k.startswith("redmeat90") or k.startswith("order|")
                                          or k == "random_rankings_summary"}
                r["typical_days_only"]["n"] = int(typical.sum())
        res[BL["name"]] = r
        for k, v in r.items():
            if k.startswith("redmeat") or k.startswith("order|"):
                log(f"  {k:45s} day1 {v.get('day1_vs_ref34', v.get('day1')):.3f} -> days1+2 "
                    f"{v.get('days12_vs_ref34', v.get('days12')):.3f} (gain {v['gain']:+.3f})")
        for fam, s in r["random_rankings_summary"].items():
            log(f"  {fam:22s}: second day helps in {s['gain>0_share']:.0%} of {s['n_rankings']} rankings; "
                f"median gain {s['gain_median']:+.3f} [5-95%: {s['gain_p5']:+.3f}, {s['gain_p95']:+.3f}]")
        if "typical_days_only" in r:
            log(f"  typical days only: n={r['typical_days_only']['n']} ({r['typical_all4_share']:.0%})")
    json.dump(res, open(f"{OUT}/v4_summary.json", "w"), indent=1, default=float)
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {os.path.abspath(OUT)} (aggregate only)")
    open(f"{OUT}/run_log.txt", "w", encoding="utf-8").write("\n".join(LOG))


if __name__ == "__main__":
    main()
