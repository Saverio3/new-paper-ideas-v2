"""Pre-registered verdict for Pilot 5 (optimiser's curse). Usage: python analyse.py results/v2/raw.csv"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys; from verdict import *
df = load(sys.argv[1] if len(sys.argv) > 1 else "results/v2/raw.csv")
keys = ["noise", "roi_sd", "bounds", "T"]
table(df, ["noise", "roi_sd", "bounds"], ["true_uplift_pct", "promised_pct", "promise_gap_pct", "regret_pct", "loss"], how="mean")
print("\n=== Pre-registered rules ===")
gaps = df[df.method == "plugin"].groupby("scenario").promise_gap_pct.agg(["mean", "std", "count"])
pos = ((gaps["mean"] > 2 * gaps["std"] / gaps["count"] ** 0.5)).sum()
w = "noise==0.08"; pr, tu = stat(df, "plugin", "promised_pct", w), stat(df, "plugin", "true_uplift_pct", w)
r1 = rule("R1 curse", pos == len(gaps) and pr >= 2 * tu, f"positive gap in {pos}/{len(gaps)} scenarios; high-noise promised {pr:.2f}% vs delivered {tu:.2f}%")
pl = stat(df, "plugin", "loss", w)
r2 = rule("R2 real losses", pl >= 0.25, f"P(plug-in loses money) at high noise = {pl:.2f}")
rem = {}
for m in ["bagged", "shrinkage", "robust_q20", "gated"]:
    hi = stat(df, m, "regret_pct", "noise==0.08") / stat(df, "plugin", "regret_pct", "noise==0.08")
    lo = stat(df, m, "regret_pct", "noise==0.03") / stat(df, "plugin", "regret_pct", "noise==0.03")
    rem[m] = rule(f"R3 remedy {m}", hi <= 0.8 and lo <= 1.1, f"regret ratio vs plug-in: high-noise {hi:.2f}, low-noise {lo:.2f}")
h = {}
for nz in (0.03, 0.08):
    w = f"noise=={nz}"; gp, gh = stat(df, "plugin", "promise_gap_pct", w), stat(df, "plugin_honest_promise", "promise_gap_pct", w)
    h[nz] = rule(f"R4 honest uplift [noise {nz}]", abs(gh) <= abs(gp) / 3, f"gap plug-in {gp:.2f}pp -> honest {gh:.2f}pp")
print("\nVERDICT:", "CURSE IS REAL AND COSTLY" if (r1 and r2) else "CURSE NOT MATERIAL", "| remedies:", [m for m, v in rem.items() if v],
      "| honest-uplift works:", all(h.values()))
