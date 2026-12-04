# Pilot 1 v2 — When geography misleads: spatial pooling of regional media effects
*Pre-registered 2026-12-04, before the full run.*

**Question.** When regional ROIs are noisy, should a geo-MMM borrow strength from neighbouring
regions? Does smoothing help when effects really are spatially smooth, and how much does it hurt
when they are not? Does an *adaptive* method (data decide how much to smooth) give the benefit
without the harm?

**DGP.** 40-region panel, T ∈ {104, 156}, three channels (TV, regional social = decision channel,
search). The decision channel's true regional effect multiplier follows a pattern:
`null` (no heterogeneity), `smooth` (Gaussian-process field), `cluster` (two hot-spots),
`scattered` (independent), `mixed` (half smooth + half independent: the realistic case).
Heterogeneity log-sd ∈ {0.25, 0.5}; noise ∈ {5%, 10%}. 40 scenarios × 200 reps.

**Estimation.** Stage 1: shared-transform regional MMM (geo + week fixed effects). Stage 2:
regional slopes of the decision channel with a heteroskedastic sandwich covariance. Stage 3:
pooling methods on the regional slopes:
`independent` (reference), `global_pool` (one ROI), `exchangeable_eb` (REML random effects),
`leroux_eb` (REML Leroux CAR: estimates how spatial the effects are, nests exchangeable),
`fixed_spatial_ridge` (v1 pilot's fixed Laplacian penalty — the naive practitioner rule).

**Metrics.** Regional ROI relative RMSE, rank correlation, 90% interval coverage; decision:
reallocating the regional budget (±50% per region, budget fixed) — regret (% of optimum) and
share of available gain captured.

**Pre-registered rules (analyse.py).**
- R1 benefit: in smooth, cluster and mixed, Leroux regret ≤ 0.8 × independent AND gain captured
  ≥ +5 pp (paired, > 2 MCSE).
- R2 safety: in scattered and null, Leroux regret ≤ 1.10 × independent.
- R3 naive harm: fixed spatial ridge regret ≥ 1.2 × independent in scattered.
- R4 coverage reported (target 0.85–0.95).
Verdict "free lunch" requires R1 and R2; R3 gives a practical warning.

**Limitations.** Two-stage (plug-in) rather than a full joint hierarchical model; transformation
hyper-parameters shared across regions; slope-1 Hill.
