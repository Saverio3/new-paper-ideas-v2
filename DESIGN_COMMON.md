## Common engine (all five pilots, `mmm_core.py`)

**Why v2.** The v1 pilots were 50–80-line toys: known response curve, no carry-over, no
estimation of transformations, and (pilot 5) noise added directly to the true ROI. v2 runs every
pilot through a realistic MMM pipeline so the effects measured are the ones a practitioner would
actually experience.

* **Media dynamics:** geometric adstock (Robyn convention, un-normalised) + Hill saturation
  (slope 1). Channel-type decay ranges: TV 0.5–0.8, OOH 0.3–0.6, print 0.2–0.5, social
  0.05–0.35, search 0–0.2. Half-saturation 0.5–1.5 × mean adstocked spend.
* **Real spend paths:** every replication uses a random window of the weekly spend paths in
  Robyn's public demo data (TV/OOH/print dark in >50% of weeks), with ±15% weekly jitter. Each
  channel keeps its real flighting pattern but is rescaled to a Dirichlet(4) budget share.
* **Baseline:** level, trend, two yearly Fourier pairs, the demo data's competitor-sales control,
  and an unobserved AR(1) demand shock (omitted from every estimator, as in practice).
  Media share of revenue drawn U(15%, 30%).
* **Regional panel (pilots 1, 2, 4):** 40 regions on an irregular map (Delaunay adjacency),
  log-normal populations. Regional media shares deviate from population shares with log-sd
  calibrated to the public 26-region sample media dataset (measured sd: ~0 email, 0.17
  social/affiliate, 0.8 paid video). Regional seasonal amplitudes differ (sd 0.3) and per-capita
  noise falls with population.
* **Estimator ("Robyn-style"):** multi-start L-BFGS-B search over each channel's decay and
  half-saturation; for each candidate the controls are profiled out (Frisch–Waugh) and media
  coefficients are solved with non-negativity (NNLS). Regional models use geo fixed effects plus
  either week fixed effects or a common piece-wise linear time basis (knots every 13 or 4 weeks,
  Meridian-style).
* **Checks done before running:** noise-free data recovers the true parameters exactly
  (national: ROI error 0–1%); the water-filling allocator matches SLSQP to 6 decimals on random
  problems; in the regional model the SSE at the estimate is ≤ the SSE at the truth (so remaining
  gaps are genuine weak identification, not optimiser failure).
* **Seeds:** SeedSequence([20261204, scenario, rep]) → results identical however the work is split.
* **Decision rules are coded in `analyse.py`, committed before the full runs.**
