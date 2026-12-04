# Pilot 3 v2 — Prediction vs decision: ML forecasters as budget tools
*Pre-registered 2026-12-04, before the full run.*

**Question.** Do ML models (random forest, gradient boosting) that forecast sales as well as, or
better than, an MMM give worse budget decisions? v1 failed because ML also lost on prediction;
v2 gives ML a fair chance with a baseline containing non-linear and interaction effects a standard
MMM cannot represent, and spend that follows demand.

**DGP.** National weekly data, T = 156 (130 train, 26 holdout), five channels with real Robyn
flighting. Factors: baseline {simple, complex}, spend–demand endogeneity {0, 0.5},
reallocation bounds {narrow ±30%, wide 0.3–2.0×}. 8 scenarios × 200 reps.

**Methods.** `mmm` (Robyn-style, reference), `mmm_flex_baseline` (+ generic polynomial and
interaction controls, not the true form), `random_forest`, `gbm`, `gbm_monotone`
(monotone in spend) — ML features: 0–8 week spend lags + controls (common practice).
ML ROI by channel-removal counterfactual; plan values from steady-state feature rows.

**Metrics.** Holdout MAPE, channel ROI error, choice among 300 budget-neutral candidate plans:
regret (% of current media contribution), true uplift, promise gap.

**Pre-registered rules.** R1 paradox: in some scenario an ML model has median holdout MAPE
≤ 0.9 × MMM AND regret ≥ 1.5 × MMM (> 2 MCSE). R2 does any ML predict better. R3 ML degrades
more from narrow to wide bounds. R4 ML over-promises more. Paper only if R1.
