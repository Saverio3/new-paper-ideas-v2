# Pilot 2 v2 — The synthetic geography trap: national media imputed to regions
*Pre-registered 2026-12-04, before the full run.*

**Question.** Meridian's documentation recommends imputing national-only media (typically TV) to
regions by population and running a geo model. How wrong is that, when, and is there a better fix?

**Key algebra (checked in-run as R1).** In a per-capita geo model, population-imputed media is the
same series in every region. With week fixed effects it is perfectly collinear with them and not
identified. It is identified only through what a smoother time specification cannot absorb — so
the estimate is driven by the time-effects specification, not by regional variation.

**DGP.** 40-region panel, three channels (TV = national-only, social and search observed by
region). Regional TV deviation from population share: log-sd ∈ {0, 0.15, 0.4, 0.8} (calibrated:
0.17 for social/affiliate and 0.8 for paid video in the public 26-region dataset); TV regional
ROI heterogeneity ∈ {0, 0.3}; T ∈ {104, 156}. 16 scenarios × 200 reps.

**Methods.** True regional TV with week FE / knots every 13 / knots every 4 weeks;
population-imputed TV with week FE / knots13 / knots4; national aggregate model;
`two_stage` (proposed fix: regional media from a geo model with week FE, which absorbs TV;
then TV estimated from the national week effects).
Reference: true_geo_knots4.

**Metrics.** TV ROI error (signed, absolute), digital ROI error (contamination), TV 90% CI
coverage (false precision), channel-mix reallocation regret and promise gap.

**Pre-registered rules.** R1 imputed+week FE unidentified (rate 0). R2 TV harm: imputed median
abs error ≥ 1.5 × true. R3 specification sensitivity: |knots13 − knots4| for imputed ≥ 2 × for true.
R4 digital contamination ≥ 1.25 ×. R5 coverage < 0.75. R6 fix: two-stage TV error ≤ national and
imputed, digital ≤ 1.1 × geo-FE. R7 decision regret ≥ 1.5 ×. Evaluated at dev 0.15, 0.4, 0.8.
Verdict "harm at realistic variation" if R2 or R3 holds at dev 0.15 or 0.4.

**Limitations.** Least-squares not Bayesian Meridian (priors would regularise, but the
identification argument is the same); pooled national coefficients.
