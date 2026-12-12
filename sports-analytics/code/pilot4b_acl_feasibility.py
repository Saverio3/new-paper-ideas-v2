"""
PILOT 4 (ACL prevention) - two feasibility checks.

PART A - Can a phone camera flag risky landings?
  A phone pose estimator (e.g. MediaPipe) outputs 2D joint coordinates. The known
  ACL-risk signal on landing is "knee valgus" (the knee caves inward relative to
  the hip-ankle line) - the Frontal Plane Projection Angle (FPPA). We simulate
  2D landmarks (hip/knee/ankle) for SAFE vs RISKY landings WITH realistic camera
  noise, build a simple valgus detector, and test if it separates them.
  (This validates the detector LOGIC on landmark data; real video + clinical
   validation is the next step.)

PART B - Why ADHERENCE is the whole game (value math).
  Using published FIFA 11+/11+ Kids effect sizes, we model a girls' squad season
  and show injuries prevented as a function of how consistently they do it.
"""
import numpy as np
RNG = np.random.default_rng(11)

# ---------------- PART A: valgus detector ----------------
def make_landing(risky, noise=0.03):
    """2D frontal-plane landmarks (hip, knee, ankle) for one leg, normalised.
    Safe: knee ~ on the hip-ankle vertical line. Risky: knee displaced medially."""
    hip = np.array([0.0, 1.0])
    ankle = np.array([0.0, 0.0]) + np.array([RNG.normal(0, 0.02), 0])
    # medial knee displacement: small if safe, large if valgus (knee caves in)
    valgus = RNG.normal(0.11, 0.03) if risky else RNG.normal(0.015, 0.02)
    knee = np.array([valgus, 0.5])
    pts = np.array([hip, knee, ankle]) + RNG.normal(0, noise, (3, 2))  # camera noise
    return pts

def valgus_index(pts):
    """Medial deviation of the knee from the hip-ankle line, / limb length."""
    hip, knee, ankle = pts
    line = ankle - hip
    L = np.hypot(*line) + 1e-9
    # signed perpendicular distance of knee from hip-ankle line
    perp = ((knee[0]-hip[0])*line[1] - (knee[1]-hip[1])*line[0]) / L
    return abs(perp) / L

def part_a(n=4000):
    labels = RNG.integers(0, 2, n)  # 1 = risky
    scores = np.array([valgus_index(make_landing(bool(y))) for y in labels])
    # AUC via rank statistic
    order = np.argsort(scores)
    ranks = np.empty(n); ranks[order] = np.arange(1, n + 1)
    pos = labels == 1
    auc = (ranks[pos].sum() - pos.sum()*(pos.sum()+1)/2) / (pos.sum()*(~pos).sum())
    # pick threshold at Youden's J
    thr_grid = np.linspace(scores.min(), scores.max(), 200)
    best_j, best = -1, None
    for t in thr_grid:
        tp = np.mean(scores[pos] >= t); fp = np.mean(scores[~pos] >= t)
        if tp - fp > best_j:
            best_j, best = tp - fp, (t, tp, 1 - fp)
    print("=" * 66)
    print("PILOT 4A  Phone-camera valgus detector (simulated landmarks + noise)")
    print("=" * 66)
    print(f"AUC separating risky vs safe landings: {auc:.3f}")
    print(f"at best threshold -> sensitivity {best[1]*100:.0f}%, specificity {best[2]*100:.0f}%")
    print("=> the ACL-risk signal is recoverable from 2D joint coordinates a phone")
    print("   pose model provides, even with camera noise. (Needs real-video + clinic check.)")

# ---------------- PART B: adherence value math ----------------
def part_b():
    SQUAD = 18
    SEASONS = 20000
    P_INJURY = 0.35      # season prob of a time-loss injury per player (youth girls)
    P_ACL = 0.025        # season prob of an ACL injury per player (high-risk)
    RED_INJ_MAX = 0.39   # 11+ max reduction, all injuries (full adherence)
    RED_ACL_MAX = 0.60   # ACL-type reduction at full adherence (conservative)
    COST_INJ = 400       # avg time-loss injury cost (GBP)
    COST_ACL = 9000      # ACL: surgery+rehab, lost season (GBP, conservative)

    print()
    print("=" * 66)
    print("PILOT 4B  Adherence -> injuries prevented (squad of 18, per season)")
    print("=" * 66)
    print(f"{'adherence':>10}{'injuries prevented':>20}{'ACLs prevented':>16}{'GBP saved':>12}")
    base_inj = SQUAD * P_INJURY
    base_acl = SQUAD * P_ACL
    for adh in [0.0, 0.25, 0.50, 0.75, 1.0]:
        red_inj = adh * RED_INJ_MAX
        red_acl = adh * RED_ACL_MAX
        inj_prev = base_inj * red_inj
        acl_prev = base_acl * red_acl
        saved = inj_prev * COST_INJ + acl_prev * COST_ACL
        print(f"{adh*100:>9.0f}%{inj_prev:>20.2f}{acl_prev:>16.3f}{saved:>12,.0f}")
    print("-" * 66)
    print("Benefit scales directly with adherence -> the product's whole job is")
    print("keeping adherence high. At 0% adherence the best program is worth nothing.")

if __name__ == "__main__":
    part_a()
    part_b()
