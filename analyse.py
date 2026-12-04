"""Pre-registered verdict for Pilot 4 (spillovers). Usage: python analyse.py results/v2/raw.csv"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys; from verdict import *
df = load(sys.argv[1] if len(sys.argv) > 1 else "results/v2/raw.csv")
keys = ["theta", "targeting"]
table(df, keys, ["nat_effect_abs_err_pct", "nat_effect_err_pct", "own_effect_abs_err_pct", "theta_hat"], how="median")
table(df, keys, ["regret_pct", "gain_captured_pct", "picked_true_W", "exp_iroas_bias_pct"], how="mean")
print("\n=== Pre-registered rules ===")
R = {}
for th in (0.3, 0.6):
    w = f"theta=={th}"
    l, s = stat(df, "local_only", "nat_effect_abs_err_pct", w, "median"), stat(df, "slx_selected", "nat_effect_abs_err_pct", w, "median")
    R[("R1", th)] = rule(f"R1 omission bias [theta {th}]", l >= 2 * s, f"|national effect err| local {l:.1f}% vs selected {s:.1f}%")
    g = stat(df, "slx_gravity", "nat_effect_abs_err_pct", w, "median")
    for m in ("slx_contiguity", "slx_knn4"):
        e = stat(df, m, "nat_effect_abs_err_pct", w, "median"); frac = (l - e) / max(l - g, 1e-9)
        rule(f"R2 wrong-W recovers >=50% [{m}, theta {th}]", frac >= 0.5, f"recovered {100*frac:.0f}% of the gap")
    rl, rs = stat(df, "local_only", "regret_pct", w), stat(df, "slx_selected", "regret_pct", w)
    R[("R4", th)] = rule(f"R4 decision [theta {th}]", rs <= 0.8 * rl, f"regret selected {rs:.3f} vs local {rl:.3f}")
w = "theta==0.0"
l, s = stat(df, "local_only", "nat_effect_abs_err_pct", w, "median"), stat(df, "slx_selected", "nat_effect_abs_err_pct", w, "median")
rule("R3 small cost when no spillover", s <= 1.1 * l, f"{s:.1f}% vs {l:.1f}%; regret {stat(df,'slx_selected','regret_pct',w):.3f} vs {stat(df,'local_only','regret_pct',w):.3f}")
w = "theta==0.3"; br, bb = stat(df, "experiment_random", "exp_iroas_bias_pct", w), stat(df, "experiment_block", "exp_iroas_bias_pct", w)
r5 = rule("R5 geo-experiment contamination [theta 0.3]", br <= -15 and abs(bb) <= abs(br) / 2, f"random design bias {br:.1f}% vs block {bb:.1f}%")
print("\nVERDICT: MMM-omission", "YES" if R[("R1", 0.3)] else "NO", "| experiment-contamination", "YES" if r5 else "NO")
