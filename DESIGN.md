# The Geography Trap — full study design (pre-registered)
*Fixed 2026-12-04 before any full-study result. Decision rules are coded in `analyse.py` in the same
commit. Deviations will be logged in `DEVIATIONS.md` with date and reason.*

## 1. Question
Geo-level MMMs (Meridian) recommend imputing national-only media (typically TV) to regions by
population share. Meridian scales KPI and media by population, so the imputed per-capita series is
identical in every region. What does this do to the national channel's ROI, its uncertainty, the
other channels, and the budget decision? Is there a simple, tested rule practitioners can use?

## 2. Theory (Proposition; proof in the paper's appendix)
Per-capita geo model: y_gt = a_g + mu_t + beta * h(x_gt) + other_gt + e_gt.
Population imputation gives x_gt = xbar_t for all g, so h(x_gt) = h_t.
(i) With week effects (mu_t free; Meridian default knots = n_times) h_t lies in the span of the
week dummies: beta is not identified (Meridian refuses to fit; checked in-run).
(ii) With a smooth time basis B (fewer knots), beta-hat - beta = (h~'h~)^-1 h~'(mu - P_B mu), where
h~ = M_B h. Identification comes only from the part of the national TV series the time basis cannot
absorb, and the bias is the covariance of that part with the part of demand the basis cannot absorb.
The estimate therefore depends on the knot choice, and is biased whenever TV flighting is timed to
demand (seasonal peaks, events) or correlates with unobserved common shocks.
(iii) The regional variation in true TV delivery, which identifies beta with observed data, is discarded.
(iv) Standard errors treat h_t as replicated G times; precision is overstated because the G copies
carry one time series of information (effective sample = T, not G x T).

## 3. Hypotheses (direction stated before results)
- H1 identification: imputed TV with week FE is never identified; Meridian refuses (guard).
- H2 accuracy: with real regional variation (tv_dev >= 0.4) imputed TV ROI error >= 1.5x observed
  (same estimator, same controls, same time basis).
- H3 fragility: imputed TV ROI moves >= 2x more than observed across reasonable time specifications.
- H4 false precision: imputed 90% intervals cover < 75% (model-based) and < 80% (week-clustered),
  so the problem is not only the interval formula.
- H5 decisions: imputation raises reallocation regret >= 1.25x at tv_dev >= 0.4.
- H6 national benchmark: a national model with comparably flexible time controls has TV error no
  larger than the imputed geo model at tv_dev <= 0.4.
- H7 robustness: H2 and H3 directions hold in >= 10 of 14 stress conditions.
- H8 stability: optimiser seed changes move TV ROI by < 2% (median), so findings are not optimiser noise.
- Meridian M1–M5: guard refuses; imputed error >= 1.5x observed; prior pull >= 2x observed; knot
  sensitivity >= 2x observed; lower coverage than observed.

## 4. Simulated world (`gt_core.world`) — what changed vs the pilot (reviewer-driven)
- 40 regions (stress 12, 80), irregular map, log-normal populations; T = 104/156 weeks.
- Four channels with real Robyn flighting: TV (national-planned), OOH (national-ish), social,
  search. Spend = 4–10% of revenue; media share 15–30%. Search spend follows latent demand.
- Saturation differs by channel: Hill slope 0.8–1.3 (S-shaped TV 1.8–3.0 in stress); half-saturation
  0.5–2.0x mean adstock (shallow 2–4x, deep 0.2–0.5x in stress). Estimators estimate decay,
  half-saturation and slope per channel (Robyn-style).
- Carry-over: geometric; delayed Weibull-lag TV in stress (estimator stays geometric = realistic
  misspecification).
- Baseline: price (geo AR(1), elasticity -1.5 to -2.5), promotions (geo), distribution build-up
  (geo), three national retail events, UK consumer confidence (OECD, real), competitor sales (real
  Robyn series), trend, yearly seasonality with regional amplitude, unobserved common demand shock.
- Regional TV delivery: log-share deviation sd tv_dev in {0, 0.15, 0.4, 0.8}, calibrated to a public
  26-region dataset (0 email, 0.17 social/affiliate, 0.8 paid video); stress uses the real regional
  deviation patterns themselves.
- Stress (one at a time, tv_dev 0.15 and 0.4): S-shaped TV, delayed carry-over, TV timed to demand,
  time-varying TV effect (-30% to +30%), strong regional heterogeneity, high noise, 12 regions, 80
  regions, two national channels imputed, real regional delivery, shallow saturation, deep
  saturation, no demand shock, strong search endogeneity.

## 5. Arms
Identical outcomes, controls and estimator; only observed vs imputed media changes, under each time
specification: week FE (Meridian default), knots every 4 weeks, knots every 13 weeks, trend+Fourier.
National models (same controls aggregated) with trend+Fourier and with 13-week knots (comparably
flexible). Stability refits (two fresh optimiser starts) for observed_k4 and imputed_k4.

## 6. Metrics
TV ROI (signed, absolute), OOH and digital ROI error (contamination), 90% interval coverage under
model-based and week-clustered standard errors and their width, TV decay/slope recovery, budget
reallocation (±30%, total fixed, scored on the true response over the last 52 weeks): regret, true
uplift, promise gap. Medians for error metrics (heavy tails), means with Monte Carlo SE for decisions.

## 7. Pre-registered practitioner rule ("geography check")
Flag the national channel's ROI as geography-fragile if EITHER
(a) imputed TV ROI range across {k4, k13, Fourier} / median > 0.25, OR
(b) |imputed_k4 - national_fourier| / national_fourier > 0.25.
If flagged, report the national model's TV ROI (and its plan); else the geo model's.
Success criteria: rule's median |TV error| at least 20% below always-imputed and not more than 10%
above always-national; flag sensitivity >= 0.7 for imputed errors > 25%; false-flag rate <= 0.5 for
imputed errors < 10%. Threshold curve 0.10–0.50 reported as exploratory.

## 8. Meridian experiment (`meridian_study.py`)
40 datasets (tv_dev 0.15 and 0.4, 20 each; 40 regions, 104 weeks). Arms: observed default knots,
observed 26 knots (default, 0.5x and 2x true-ROI TV priors), imputed 26 knots (same three priors),
imputed 8 knots, imputed automatic knot selection, national model. 2 chains x 500 draws after 500
adaptation + 500 burn-in; R-hat reported, nothing dropped.

## 9. Empirical application (`real_data.py`)
Public 26-region sample media dataset: hide each channel's observed regional delivery in turn,
impute by population share, refit in Meridian; report movement in response per unit and intervals.
No ground truth; framed as materiality, as in the first paper. The least-squares engine is not used
here: without priors it is unidentified on this dataset (contribution shares > 100% in the check run).
The data's email channel has no regional variation, so it is an in-sample example of the problem.

## 10. Size
Main study: 36 scenarios x 200 replications = 7,200 worlds, ~12 fits each (~86,000 fits).
Meridian: 40 datasets x 11 fits. Seeds: SeedSequence([20261204, scenario, rep]).
