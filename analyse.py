"""Pre-registered verdict for Pilot 1 (spatial). Usage: python analyse.py results/v2/raw.csv"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys; from verdict import *
df = load(sys.argv[1] if len(sys.argv) > 1 else "results/v2/raw.csv")
table(df, ["pattern"], ["regret_pct", "gain_captured_pct", "roi_rmse_rel", "cover90"])
table(df, ["pattern", "hetero", "noise"], ["gain_captured_pct"])
print("\nLeroux rho_hat by pattern:", df[df.method == "leroux_eb"].groupby("pattern").rho_hat.median().round(2).to_dict())
print("\n=== Pre-registered rules ===")
res = {}
for p in ["smooth", "cluster", "mixed"]:
    w = f"pattern=='{p}'"; ri, rl = stat(df, "independent", "regret_pct", w), stat(df, "leroux_eb", "regret_pct", w)
    dm, se, _ = paired(df, "leroux_eb", "independent", "gain_captured_pct", w)
    res[p] = rule(f"R1 benefit [{p}]", rl <= 0.8 * ri and dm >= 5 and dm > 2 * se,
                  f"regret leroux {rl:.3f} vs indep {ri:.3f} (ratio {rl/ri:.2f}); gain captured +{dm:.1f}pp (MCSE {se:.2f})")
for p in ["scattered", "null"]:
    w = f"pattern=='{p}'"; ri, rl = stat(df, "independent", "regret_pct", w), stat(df, "leroux_eb", "regret_pct", w)
    res[p] = rule(f"R2 safety [{p}]", rl <= 1.10 * ri, f"regret leroux {rl:.3f} vs indep {ri:.3f} (ratio {rl/ri:.2f})")
w = "pattern=='scattered'"; ri, rf = stat(df, "independent", "regret_pct", w), stat(df, "fixed_spatial_ridge", "regret_pct", w)
r3 = rule("R3 naive fixed smoothing harms [scattered]", rf >= 1.2 * ri, f"fixed {rf:.3f} vs indep {ri:.3f} (ratio {rf/ri:.2f})")
for m in ["independent", "leroux_eb"]:
    print(f"R4 coverage {m}: {stat(df, m, 'cover90'):.3f} (target 0.85-0.95)")
ok = all(res[p] for p in ["smooth", "cluster", "mixed"]) and res["scattered"] and res["null"]
print("\nVERDICT:", "ADAPTIVE SPATIAL POOLING IS A FREE LUNCH (R1+R2)" if ok else "R1/R2 NOT BOTH MET - no free lunch", "| naive-smoothing warning:", "YES" if r3 else "NO")
