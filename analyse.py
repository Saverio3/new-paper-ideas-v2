"""Pre-registered verdict for Pilot 3 (ML vs MMM). Usage: python analyse.py results/v2/raw.csv"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys; from verdict import *
df = load(sys.argv[1] if len(sys.argv) > 1 else "results/v2/raw.csv")
keys = ["baseline", "endog", "bounds"]
table(df, keys, ["holdout_mape", "roi_abs_err_pct"], how="median")
table(df, keys, ["regret_pct", "true_uplift_pct", "promise_gap_pct"], how="mean")
print("\n=== Pre-registered rules ===")
ML = ["random_forest", "gbm", "gbm_monotone"]; hits = []
for sc, d in df.groupby("scenario"):
    for m in ML:
        pm, pb = stat(d, m, "holdout_mape", how="median"), stat(d, "mmm", "holdout_mape", how="median")
        rm, rb = stat(d, m, "regret_pct"), stat(d, "mmm", "regret_pct"); dm, se, _ = paired(d, m, "mmm", "regret_pct")
        if pm <= 0.9 * pb and rm >= 1.5 * rb and dm > 2 * se: hits.append((sc, m))
r1 = rule("R1 prediction-decision paradox", len(hits) > 0, f"scenarios where ML predicts >=10% better AND has >=1.5x regret: {hits}")
best = {b: min(ML, key=lambda m: stat(df, m, "holdout_mape", f"baseline=='{b}'", "median")) for b in ("simple", "complex")}
for b in ("simple", "complex"):
    w = f"baseline=='{b}'"; m = best[b]
    rule(f"R2 any ML predicts better [{b}]", stat(df, m, "holdout_mape", w, "median") < stat(df, "mmm", "holdout_mape", w, "median"),
         f"best ML {m} {stat(df, m, 'holdout_mape', w, 'median'):.2f}% vs mmm {stat(df, 'mmm', 'holdout_mape', w, 'median'):.2f}%")
dml = sum(stat(df, m, "regret_pct", "bounds=='wide'") - stat(df, m, "regret_pct", "bounds=='narrow'") for m in ML) / 3
dmm = stat(df, "mmm", "regret_pct", "bounds=='wide'") - stat(df, "mmm", "regret_pct", "bounds=='narrow'")
rule("R3 ML degrades more under extrapolation", dml > dmm, f"regret increase wide-narrow: ML avg {dml:.2f} vs mmm {dmm:.2f}")
gm = sum(stat(df, m, "promise_gap_pct") for m in ML) / 3
rule("R4 ML over-promises more", gm > stat(df, "mmm", "promise_gap_pct"), f"ML avg {gm:.2f} vs mmm {stat(df,'mmm','promise_gap_pct'):.2f}")
print("\nVERDICT:", "PARADOX FOUND" if r1 else "NO PARADOX - ML does not predict better in MMM-sized data")
