"""
NDNS second-day study - published-rule check: the Food4Me goal-selection algorithm
(Forster et al. 2016, J Med Internet Res 18:e150; Multimedia Appendices 1-2).

Food4Me picks 3 goals, one per nutrient group, using traffic-light gradations (App. 1)
and a fixed public-health priority order within each group (App. 2):
  Group 1: SFA > omega-3 > total fat > MUFA > PUFA
  Group 2: folate > fibre > salt > B12 > riboflavin > thiamin > protein > carbohydrate
  Group 3: calcium > iron > vitamin C > vitamin A
Within a group: highest-priority RED nutrient; if none red, highest-priority AMBER; else no goal.

Question: does one day of intake give the same 3 Food4Me goals as days 3+4? Do 2 days do better?
Needs ndns_second_day.py in the same folder. Writes ONLY aggregate results to ./ndns_results_food4me/.

    python ndns_food4me.py "C:\\path\\to\\UKDA-6533-tab"  [--quick]
"""
import os, json, time
import numpy as np
import pandas as pd
import ndns_second_day as V1

OUT = "ndns_results_food4me"
os.makedirs(OUT, exist_ok=True)
B_REPS = 50 if V1.QUICK else 400
EXTRA = ["Fatg", "CisMonounsaturatedfattyacidsg", "Cisn3fattyacidsg", "Cisn6fattyacidsg", "Carbohydrateg",
         "Riboflavinmg", "Thiaminmg", "VitaminCmg",
         "FolateÂµg", "VitaminB12Âµg", "VitaminAretinolequivalentsÂµg"]   # NDNS files are UTF-8; read as latin-1 -> 'Âµ'
NEW_ATOMS = ["fat", "mufa", "n3", "n6", "carb", "ribo", "thia", "vitc", "folate", "b12", "vita"]
_orig_atoms = V1.atoms_from_days


def atoms_plus(d):
    A = _orig_atoms(d)

    def z(*cols):
        for c in cols:
            if c in d.columns:
                return pd.to_numeric(d[c], errors="coerce").fillna(0).clip(lower=0)
        return pd.Series(0.0, index=d.index)
    A["fat"] = z("Fatg"); A["mufa"] = z("CisMonounsaturatedfattyacidsg"); A["n3"] = z("Cisn3fattyacidsg")
    A["n6"] = z("Cisn6fattyacidsg"); A["carb"] = z("Carbohydrateg"); A["ribo"] = z("Riboflavinmg")
    A["thia"] = z("Thiaminmg"); A["vitc"] = z("VitaminCmg"); A["folate"] = z("FolateÂµg", "Folateµg")
    A["b12"] = z("VitaminB12Âµg", "VitaminB12µg")
    A["vita"] = z("VitaminAretinolequivalentsÂµg", "VitaminAretinolequivalentsµg")
    return A


V1.NUT = V1.NUT + EXTRA
V1.ATOMS = V1.ATOMS + NEW_ATOMS
V1.atoms_from_days = atoms_plus
ATOMS = V1.ATOMS
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ---------------------------------------------------------------- Food4Me gradations (App. 1)
# category codes: 0 = recommended (green); 1 = amber (low/high); 2 = red (very low/very high)
def band_low(x, vlow, low):            # below vlow = red, vlow..low = amber
    return np.where(x < vlow, 2, np.where(x < low, 1, 0))


def band_range(x, vl, l, h, vh):       # <vl red, vl-l amber, l-h green, h-vh amber, >vh red
    return np.where(x < vl, 2, np.where(x < l, 1, np.where(x <= h, 0, np.where(x <= vh, 1, 2))))


def food4me_categories(a, age, male, bw):
    g = lambda nm: a[:, ATOMS.index(nm)]
    kcal = np.clip(g("kcal"), 1, None)
    pct = lambda grams, f: 100 * grams * f / kcal
    old, mid = age > 70, (age > 50) & (age <= 70)
    salt = g("sodium") * 2.5 / 1000
    C = {}
    # group 1
    sfa = pct(g("satfat"), 9)
    C["SFA"] = np.where(sfa < 10, 0, np.where(sfa <= 15, 1, 2))
    C["omega3"] = band_low(pct(g("n3"), 9), 0.2, 0.6)
    C["total_fat"] = band_range(pct(g("fat"), 9), 15, 20, 35, 40)
    C["MUFA"] = band_range(pct(g("mufa"), 9), 10, 15, 20, 30)
    C["PUFA"] = band_range(pct(g("n3") + g("n6"), 9), 5, 6, 11, 12)
    # group 2
    C["folate"] = band_range(g("folate"), 240, 320, 1000, 1e9)
    fv, fl = np.where(male, np.where(age > 50, 20, 28), np.where(age > 50, 14, 15)), \
        np.where(male, np.where(age > 50, 30, 38), np.where(age > 50, 21, 25))
    C["fibre"] = band_low(g("fibre"), fv, fl)
    sl = np.where(old, 3.0, np.where(mid, 3.25, 3.75))
    C["salt"] = np.where(salt < sl, 0, np.where(salt <= 5.75, 1, 2))
    C["B12"] = band_low(g("b12"), 1.6, 2.0)
    C["riboflavin"] = band_low(g("ribo"), np.where(male, 0.9, 0.7), np.where(male, 1.1, 0.9))
    C["thiamin"] = band_low(g("thia"), np.where(male, 0.8, 0.7), np.where(male, 1.0, 0.9))
    p = g("protein") / bw
    C["protein"] = np.where(p < 0.52, 2, np.where(p < 0.66, 1, np.where(p <= 2.4, 0, 1)))
    C["carbohydrate"] = band_range(pct(g("carb"), 3.75), 40, 45, 65, 70)
    # group 3
    cav = np.where(male, np.where(age > 70, 800, 600), np.where(age > 50, 800, 600))
    cal = np.where(male, np.where(age > 70, 1000, 800), np.where(age > 50, 1000, 800))
    C["calcium"] = band_range(g("calcium"), cav, cal, 2500, 1e9)
    fev = np.where(male, 4.0, np.where(age > 50, 3.5, 3.15))
    fel = np.where(male, 6.0, np.where(age > 50, 5.0, 8.1))
    C["iron"] = band_range(g("iron"), fev, fel, 45, 1e9)
    C["vitC"] = band_range(g("vitc"), np.where(male, 60, 45), np.where(male, 75, 60), 2000, 1e9)
    C["vitA"] = band_range(g("vita"), np.where(male, 350, 300), np.where(male, 625, 500), 3000, 1e9)
    return C


GROUPS = {"G1_fats": ["SFA", "omega3", "total_fat", "MUFA", "PUFA"],
          "G2": ["folate", "fibre", "salt", "B12", "riboflavin", "thiamin", "protein", "carbohydrate"],
          "G3_minerals_vits": ["calcium", "iron", "vitC", "vitA"]}


def goals(a, age, male, bw):
    """returns dict group -> array of goal index within the group (-1 = no goal)"""
    C = food4me_categories(a, age, male, bw)
    out = {}
    for gname, order in GROUPS.items():
        M = np.column_stack([C[nm] for nm in order])          # n x k categories
        red, amb = M == 2, M == 1
        gi = np.where(red.any(1), red.argmax(1), np.where(amb.any(1), amb.argmax(1), -1))
        out[gname] = gi
    return out, C


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261212)
    log(f"Food4Me rule on NDNS | TAB: {V1.TAB} | quick={V1.QUICK}")
    res = {}
    for BL in [V1.RECALL, V1.DIARY]:
        log(f"\n=== {BL['label']}")
        try:
            I, Arr, DOW, flow = V1.load_block(BL)
        except Exception as e:
            log(f"  FAILED: {type(e).__name__}: {e}")
            continue
        age, male, w, bw = I.age.values, I.male.values, I.w.values, I.bw.values
        G1, _ = goals(Arr[:, 0], age, male, bw)
        G2, _ = goals(Arr[:, 1], age, male, bw)
        G12, _ = goals(Arr[:, :2].mean(1), age, male, bw)
        GR, CR = goals(Arr[:, 2:].mean(1), age, male, bw)
        r = {"n": len(I), "flow": flow}
        same = lambda A, B: np.column_stack([A[g] == B[g] for g in GROUPS])   # n x 3
        s1, s12, s1v2 = same(G1, GR), same(G12, GR), same(G1, G2)
        r["all3_goals_same_day1_vs_ref34"] = V1.wavg(s1.all(1), w)
        r["all3_goals_same_days12_vs_ref34"] = V1.wavg(s12.all(1), w)
        r["all3_goals_same_day1_vs_day2"] = V1.wavg(s1v2.all(1), w)
        r["avg_goals_same_(of3)_day1_vs_ref34"] = V1.wavg(s1.sum(1), w)
        r["avg_goals_same_(of3)_days12_vs_ref34"] = V1.wavg(s12.sum(1), w)
        for j, g in enumerate(GROUPS):
            r[f"{g}_same_day1_vs_ref34"] = V1.wavg(s1[:, j], w)
            r[f"{g}_same_days12_vs_ref34"] = V1.wavg(s12[:, j], w)
            names = GROUPS[g] + ["none"]
            r[f"{g}_ref34_goal_distribution"] = {names[k]: round(V1.wavg(GR[g] == (k if k < len(GROUPS[g]) else -1), w), 3)
                                                 for k in range(len(names))}
        # flagged (red or amber) prevalence, day 1 vs days 3+4
        _, C1 = goals(Arr[:, 0], age, male, bw)
        r["flag_red_or_amber_day1_vs_ref34"] = {k: [round(V1.wavg(C1[k] > 0, w), 3), round(V1.wavg(CR[k] > 0, w), 3)]
                                               for k in C1}

        def bf(i):
            a, b = V1.wavg(s1.all(1)[i], w[i]), V1.wavg(s12.all(1)[i], w[i])
            c, d = V1.wavg(s1.sum(1)[i], w[i]), V1.wavg(s12.sum(1)[i], w[i])
            return [a, b, b - a, c, d, d - c]
        lo, hi = V1.cluster_boot(bf, I.psu.values, rng, B_REPS)
        r["CI95_[all3_day1,all3_days12,gain,avg_day1,avg_days12,gain_avg]"] = [[round(x, 4), round(y, 4)] for x, y in zip(lo, hi)]
        # order-free: all 6 splits
        sp = []
        for ref in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            tst = [k for k in range(4) if k not in ref]
            R, _ = goals(Arr[:, list(ref)].mean(1), age, male, bw)
            one = np.mean([V1.wavg(same(goals(Arr[:, k], age, male, bw)[0], R).all(1), w) for k in tst])
            two = V1.wavg(same(goals(Arr[:, tst].mean(1), age, male, bw)[0], R).all(1), w)
            sp.append((one, two))
        sp = np.array(sp)
        r["allsplits_all3_1day"], r["allsplits_all3_2days"] = float(sp[:, 0].mean()), float(sp[:, 1].mean())
        res[BL["name"]] = r
        log(f"  n={len(I)} | all 3 goals same as days3+4: day1 {r['all3_goals_same_day1_vs_ref34']:.3f} -> days1+2 "
            f"{r['all3_goals_same_days12_vs_ref34']:.3f} | goals right (of 3): {r['avg_goals_same_(of3)_day1_vs_ref34']:.2f} -> "
            f"{r['avg_goals_same_(of3)_days12_vs_ref34']:.2f} | day1 vs day2 all3 {r['all3_goals_same_day1_vs_day2']:.3f}")
    json.dump(res, open(f"{OUT}/food4me_summary.json", "w"), indent=1, default=float)
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {os.path.abspath(OUT)} (aggregate only)")
    open(f"{OUT}/run_log.txt", "w", encoding="utf-8").write("\n".join(LOG))


if __name__ == "__main__":
    main()
