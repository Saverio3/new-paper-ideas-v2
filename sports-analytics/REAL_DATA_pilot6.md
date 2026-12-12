# Pilot 6 — Attack saturation on REAL NCAA D1 women's volleyball (2023–24)

Data: ncaavolleyballr play-by-play (GitHub LFS), 2023+2024 D1 women's.
Panel: 122,922 player-match observations, 4,004 players, 10,075 matches.
Design: player fixed effects (within-player demeaning), WLS by attempts,
kill_rate ~ share + share² (+ game-state margin control).

## Findings (honest)
- within-player corr(share, kill_rate) = **+0.115** (positive, not the simple
  "more usage = lower efficiency" penalty).
- within-player corr(margin, share) = **+0.041** ≈ 0 → in this league teams do
  **not** strongly funnel to a hitter when behind. The endogeneity direction the
  simulation assumed is largely **absent here**.
- Quadratic (player FE): slope at mean **+0.57**, curvature **−0.85** → the
  relationship is **concave** (diminishing returns at high usage) even though the
  overall slope is positive.
- Adding the game-state control barely moves it (slope +0.57→+0.49, curvature
  −0.85→−0.68, margin coef +0.014). Game-state confounding is **real but small**.

## Honest read
- The saturation signal (concavity) IS present in real data — marginal value of
  feeding one hitter declines as their share grows.
- BUT the dramatic confounding from the simulation does **not** replicate: this
  league doesn't funnel-when-losing much.
- The residual **positive** slope is most likely **"feed-the-hot-hand" reverse
  causality within a match** (hitters get fed more when they're hot), which simple
  FE does not purge. THAT is the real identification problem — and solving it
  (instrument / finer within-set timing / usage shocks from rotations) is exactly
  what would make this a genuine methods paper rather than a descriptive one.

Caveats: crude margin proxy, simple FE without clustered SEs, no within-set
sequencing. A real paper needs those.
