"""Pre-registered verdict for Pilot 2 (imputation). Usage: python analyse.py results/v2/raw.csv"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys, numpy as np; from verdict import *
df = load(sys.argv[1] if len(sys.argv) > 1 else "results/v2/raw.csv")
table(df, ["tv_dev"], ["tv_identified", "tv_roi_abs_err_pct", "dig_roi_abs_err_pct", "tv_cover90", "regret_pct", "promise_gap_pct"], how="mean")
table(df, ["tv_dev"], ["tv_roi_abs_err_pct", "tv_roi_err_pct", "dig_roi_abs_err_pct"], how="median")
print("\n=== Pre-registered rules ===")
r1 = rule("R1 imputed + week FE unidentified", stat(df, "imputed_fe", "tv_identified") == 0, f"identified rate {stat(df,'imputed_fe','tv_identified'):.3f}")
out = {}
for v in [0.15, 0.4, 0.8]:
    w = f"tv_dev=={v}"
    if df.query(w).empty:
        print(f"(no rows for tv_dev {v})"); continue
    ei, et = stat(df, "imputed_knots4", "tv_roi_abs_err_pct", w, "median"), stat(df, "true_geo_knots4", "tv_roi_abs_err_pct", w, "median")
    out[("R2", v)] = rule(f"R2 TV harm [dev {v}]", ei >= 1.5 * et, f"median |TV ROI err| imputed {ei:.1f}% vs true {et:.1f}% (ratio {ei/et:.2f})")
    sub = df.query(w).pivot_table(index=["scenario", "rep"], columns="method", values="tv_roi_err_pct")
    si = (sub.imputed_knots13 - sub.imputed_knots4).abs().median(); st = (sub.true_geo_knots13 - sub.true_geo_knots4).abs().median()
    out[("R3", v)] = rule(f"R3 knot sensitivity [dev {v}]", si >= 2 * st, f"median |knots13-knots4| imputed {si:.1f}pp vs true {st:.1f}pp")
    di, dt = stat(df, "imputed_knots4", "dig_roi_abs_err_pct", w, "median"), stat(df, "true_geo_knots4", "dig_roi_abs_err_pct", w, "median")
    out[("R4", v)] = rule(f"R4 contamination of digital [dev {v}]", di >= 1.25 * dt, f"{di:.1f}% vs {dt:.1f}%")
    c = stat(df, "imputed_knots4", "tv_cover90", w)
    out[("R5", v)] = rule(f"R5 false precision [dev {v}]", c < 0.75, f"imputed 90% CI coverage {c:.2f}")
    e2, en, ei2 = (stat(df, m, "tv_roi_abs_err_pct", w, "median") for m in ("two_stage", "national", "imputed_knots4"))
    d2, dfe = stat(df, "two_stage", "dig_roi_abs_err_pct", w, "median"), stat(df, "true_geo_fe", "dig_roi_abs_err_pct", w, "median")
    out[("R6", v)] = rule(f"R6 two-stage fix [dev {v}]", e2 <= en and e2 <= ei2 and d2 <= 1.1 * dfe,
                          f"TV err two-stage {e2:.1f} / national {en:.1f} / imputed {ei2:.1f}; digital {d2:.1f} vs geo-FE {dfe:.1f}")
    gi, gt = stat(df, "imputed_knots4", "regret_pct", w), stat(df, "true_geo_knots4", "regret_pct", w)
    out[("R7", v)] = rule(f"R7 decision harm [dev {v}]", gi >= 1.5 * gt, f"regret {gi:.2f} vs {gt:.2f}")
real = any(out.get((k, v), False) for k in ("R2", "R3") for v in (0.15, 0.4))
print("\nVERDICT:", ("IMPUTATION HARM AT REALISTIC VARIATION" if real else "NO MATERIAL HARM AT REALISTIC VARIATION"),
      "| fix works:", "YES" if any(out.get(("R6", v), False) for v in (0.4, 0.8)) else "NO")
