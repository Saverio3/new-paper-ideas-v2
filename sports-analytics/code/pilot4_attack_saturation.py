"""
PILOT 4  (ChatGPT idea #4) - Superstar saturation: the optimal share of attacks.

Your MMM saturation problem, transplanted to volleyball. A star hitter has
diminishing returns: as you funnel more attacks to them, fatigue + predictability
+ defensive focus erode success, so there is an OPTIMAL share, not 100%.

THE IDENTIFICATION TRAP (the crux ChatGPT correctly flagged): teams funnel MORE
attacks to the star exactly when they are losing / under pressure (game state g),
and those are also harder points. So naive regression of success on attack-share
conflates the saturation curve with game state and MIS-estimates the optimum.

Ground-truth simulation: we SET the true optimal share, then see which estimator
recovers it.

  true success(share) = A - B*(share - S_OPT)^2     (concave, peaks at S_OPT)
  game state g lowers success AND raises share -> confounding.

Methods:
  1. Naive quadratic   success ~ share + share^2           (ignores g)  -> biased
  2. Adjusted quadratic success ~ share + share^2 + g       (controls g) -> unbiased
"""
import numpy as np

RNG = np.random.default_rng(2026)
S_OPT = 0.34          # TRUE optimal share of attacks to the star
A, B = 0.52, 0.55     # curve height and curvature
G_ON_SUCCESS = -0.18  # trailing -> harder points
G_ON_SHARE = 0.22     # trailing -> funnel to star

def simulate(rng, n=4000):
    g = rng.normal(0, 1, n)                                   # game-state pressure
    share = np.clip(0.33 + G_ON_SHARE * g + rng.normal(0, 0.07, n), 0.05, 0.75)
    true_mean = A - B * (share - S_OPT) ** 2 + G_ON_SUCCESS * g
    success = true_mean + rng.normal(0, 0.05, n)             # observed success rate
    return success, share, g

def fit_optimum(y, share, g=None):
    """Fit success = b0 + b1*share + b2*share^2 (+ b3*g); optimum = -b1/(2 b2)."""
    cols = [np.ones_like(share), share, share ** 2]
    if g is not None:
        cols.append(g)
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    b1, b2 = beta[1], beta[2]
    return -b1 / (2 * b2)

def main():
    N = 400
    naive, adj = [], []
    for _ in range(N):
        y, share, g = simulate(RNG)
        naive.append(fit_optimum(y, share))
        adj.append(fit_optimum(y, share, g))
    naive, adj = np.array(naive), np.array(adj)

    print("=" * 66)
    print("PILOT 4  Volleyball - optimal share of attacks to the star")
    print(f"(TRUE optimal share = {S_OPT:.2f}; {N} simulated seasons)")
    print("=" * 66)
    print(f"{'method':<22}{'est optimal share':>18}{'bias(pp)':>12}")
    print(f"{'naive (ignores game state)':<22}{naive.mean():>18.3f}{(naive.mean()-S_OPT)*100:>11.1f}")
    print(f"{'adjusted (controls g)':<22}{adj.mean():>18.3f}{(adj.mean()-S_OPT)*100:>11.1f}")
    print("-" * 66)
    # what the wrong optimum costs: success lost by playing the naive optimum
    def succ(s):  # true curve at the correct game state (g=0)
        return A - B * (s - S_OPT) ** 2
    loss = (succ(S_OPT) - succ(naive.mean())) * 100
    print(f"Playing the NAIVE optimum ({naive.mean():.2f}) instead of the true one")
    print(f"({S_OPT:.2f}) costs ~{loss:.2f} percentage points of attack success.")
    print("The naive curve blames the star for points that were hard because the")
    print("team was already losing -> it recommends the wrong allocation.")

if __name__ == "__main__":
    main()
