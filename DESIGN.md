# Pilot 4 v2 — Advertising without borders: regional spillovers
*Pre-registered 2026-12-04, before the full run.*

**Question.** If advertising in one region also reaches neighbours (commuting, media-market
overlap), how wrong are geo-MMMs that ignore it, does a guessed neighbour matrix help, and how
biased are geo lift tests used to calibrate MMMs?

**DGP.** 40-region panel; regional social spend spills into neighbours' exposure before
saturation: e_g = x_g + θ Σ_j W_gj x_j with a gravity W (population × distance decay). θ ∈ {0, 0.3,
0.6}; targeting {random, spatially clustered}; T ∈ {104, 156}. 12 scenarios × 200 reps.

**Methods.** `local_only` (reference), spatial-lag-of-X models with contiguity, 4-nearest,
gravity (true form) W, and `slx_selected` (best-fitting W; the realistic choice).
Geo lift tests (noise-free, pure design bias): random half of regions vs contiguous block.

**Metrics.** National effect of +10% spend (what budget decisions use), own-region effect, θ̂,
regional reallocation regret/gain captured, lift-test iROAS bias vs national rollout.

**Pre-registered rules.** R1 local-only national error ≥ 2 × selected (θ ≥ 0.3). R2 wrong W
recovers ≥ 50% of gap. R3 small cost when θ = 0. R4 selected regret ≤ 0.8 × local. R5 random-design
lift test bias ≤ −15% at θ = 0.3 and block design halves it.
