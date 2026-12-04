# Pilot 5 v2 — The optimiser's curse in MMM budget allocation
*Pre-registered 2026-12-04, before the full run.*

**Question.** Budget optimisers (Robyn allocator, Meridian optimiser) pick the plan that looks
best under estimated response curves. Because the pick favours over-estimated channels, the
promised uplift is biased upward and may hide a real loss. How big is this, when does it matter,
and do simple remedies (and an honest-uplift correction) fix it?

**DGP.** National weekly MMM, five channels with real Robyn flighting. Factors: T {104, 156},
noise {3%, 8%}, true ROI dispersion {0 = channels equally good, 0.5}, bounds {±30%, ±70%}.
16 scenarios × 200 reps. Every replication fits the full Robyn-style model plus 20 residual
block-bootstrap refits.

**Decision rules.** `hold` (do nothing), `plugin` (reference: optimise point estimates),
`bagged` (optimise bootstrap-average curves), `shrinkage` (James–Stein shrink marginal ROIs),
`robust_q20` (maximise 20th percentile bootstrap uplift), `gated` (apply plug-in only if ≥ 90% of
bootstrap fits agree it gains). `plugin_honest_promise`: plug-in plan with bootstrap
optimism-corrected promise (Efron-style).

**Metrics.** True uplift, promised uplift, promise gap, regret (% of current media
contribution), P(loss).

**Pre-registered rules.** R1 curse: positive plug-in gap in every scenario and high-noise promise
≥ 2 × delivered. R2 P(loss) ≥ 0.25 at high noise. R3 remedy: regret ≤ 0.8 × plug-in at high noise and
≤ 1.1 × at low noise. R4 honest uplift: |gap| ≤ ⅓ of plug-in's.
