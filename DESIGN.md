# Pre-registration: One question, many answers. A multiverse of diet scores and female infertility in NHANES 2013-2020

Status: written **before any diet-outcome association was computed**. Data were
downloaded by `fetch_nhanes.py`; before freezing `analyse.py`, only variable names,
row counts and missingness were inspected. Every later change goes to
`DEVIATIONS.md`.

## Motivation
Since 2023 a stream of cross-sectional papers has used the same NHANES 2013-2020
reproductive-health module to link one diet score at a time to self-reported
infertility: the Dietary Inflammatory Index (DII; at least two papers), the
Composite Dietary Antioxidant Index (CDAI), the Dietary Index for Gut Microbiota
(DI-GM; at least three in 2025), ultra-processed food, the Oxidative Balance Score,
single nutrients, and so on. Each paper makes its own choices about index, age
range, cycles, covariates, BMI handling, weighting and exposure coding, and
almost every one reports a significant association. We estimate the whole
**space of defensible analyses** at once (specification curve: Simonsohn, Simmons
& Nelson 2020; vibration of effects: Patel, Burford & Ioannidis 2015), and ask
how much of the published signal survives.

## Data
NHANES 2013-2014 (H), 2015-2016 (I), 2017-March 2020 pre-pandemic (P): DEMO,
RHQ, DR1TOT/DR2TOT, DR1IFF/DR2IFF + DRXFCD (food codes), FPED day 1/2 totals,
BMX, SMQ, COT, DIQ, BPQ, PAQ, DS1TOT/DS2TOT (supplements). Women only.

**Outcome definitions** (dimension O)
- O1 `RHQ074 == 1`: ever tried for >= 1 year to become pregnant (the definition
  used by most of the literature).
- O2 `RHQ076 == 1`: ever seen a doctor because unable to become pregnant.
- O3 either O1 or O2.
Responses 7/9 = missing.

**Diet exposures** (dimension E), each computed from day 1, or from the mean of
days 1-2 (dimension D):
1. DII (Shivappa et al. 2014): 27 NHANES-available parameters, global means/SDs.
2. CDAI (Wright et al. 2004): standardised sum of vitamins A, C, E, zinc,
   selenium, magnesium (sign flipped so higher = worse, see below).
3. HEI-2015 (FPED + nutrients, per-person scoring).
4. AHEI-2010 (approximate: no trans fat; sugar-sweetened beverages from food
   codes/descriptions).
5. DASH (Mellen et al. 2008, nutrient-based).
6. aMED (Fung et al. 2005; sample-median splits).
7. DI-GM (Kase et al. 2024; approximate, food descriptions + FPED).
All exposures are oriented so that **higher = less healthy** (DII as is;
CDAI, HEI, AHEI, DASH, aMED, DI-GM multiplied by -1). The "published direction"
is then OR > 1 for every index.

**Exposure coding** (dimension F): per-SD continuous; top vs bottom quartile
(Q4 vs Q1, quartiles defined in the analysis sample).

**Sample** (dimensions A, P, S, C):
- A age range: 18-44; 20-44; 20-40.
- P pregnancy denominator: all women; women ever pregnant (`RHQ131 == 1`).
  Always excluded: currently pregnant (`RHD143 == 1` or `RIDEXPRG == 1`),
  hysterectomy (`RHD280 == 1`), both ovaries removed (`RHQ305 == 1`),
  implausible energy (< 500 or > 5,000 kcal/day).
- C cycles: H+I (2013-2018); H+I+P (2013-2020); I+P (2015-2020).

**Adjustment** (dimension K):
- K1 age, race/ethnicity
- K2 K1 + education, poverty-income ratio, marital status
- K3 K2 + smoking (never/former/current), alcohol (dietary g/day category),
  any moderate/vigorous activity
- K4 K3 + diabetes, hypertension
- K5 K4 + BMI (continuous)
- K6 K4, restricted to BMI < 30 (BMI as effect-modifier/mediator handled by
  restriction)

**Energy** (dimension N): no adjustment; + total energy (kcal).
**Weighting** (dimension W): survey-weighted (dietary day-1 weight, combined
across cycles per NCHS rules, Taylor-linearised SEs with strata/PSU);
unweighted logistic with robust SEs.

Full grid: 7 x 2 x 2 x 3 x 3 x 2 x 3 x 6 x 2 x 2 = **36,288 specifications**,
each a logistic regression. Missing covariates: complete-case within each
specification.

## Pre-registered outputs and hypotheses
For each index and overall:
- median OR; share of specifications with OR > 1; share significant at p < .05
  in the published direction; share significant in the opposite direction.
- **H1 (reproduction)**: for each index, the specification closest to the
  published paper's choices (Appendix A of `analyse.py`) gives OR > 1 with p < .05
  for at least 4 of the 7 indices. If not, our measurement differs from the
  literature and the remaining hypotheses are reported with that caveat.
- **H2 (fragility)**: for at least 5 of the 7 indices, fewer than 50 % of
  specifications are significant in the published direction.
- **H3 (BMI)**: moving from K4 to K5 shrinks the median |log OR| by >= 30 % across
  indices (BMI explains a large share of the reported association).
- **H4 (random-index benchmark)**: 200 "random diet indices" (random signed
  weights on 30 standardised nutrients, seed 20261210) are run through the
  canonical specification (O1, F per-SD, D mean of 2 days, A 20-44, P all, C H+I+P,
  K4, N energy, W survey). If the published indices' |z| lie inside the central
  95 % of the random-index |z| distribution, the "signal" is no larger than what
  arbitrary nutrient combinations produce (confounding by general diet/SES).
- **H5 (joint inference)**: permutation test (Simonsohn et al. 2020): outcome
  shuffled within cycle x age-group cells, 500 permutations, on a stratified random
  subset of 1,000 specifications; p-value for (i) median z and (ii) share
  significant under the null of no association.
- **H6 (what drives variation)**: variance decomposition of log OR across the
  dimensions (ANOVA, share of variance by dimension).
- Negative-control outcome: self-reported hay fever / allergy is not available in
  all cycles, so we use **ever told asthma** (`MCQ010`), for which no diet-index
  infertility-style mechanism is claimed. If the indices "predict" asthma as often
  as infertility, residual confounding by SES/health is the likely explanation.
- E-value (VanderWeele & Ding 2017) for the canonical specification of each index.

## Verdict rule for the pilot
**GO** if H1 holds (we reproduce the literature) and H2 or H4 shows the
literature's significance is fragile or non-specific. **INTERESTING-NULL** if the
association is robust across almost all specifications (also publishable, as a
robustness confirmation). **NO-GO** if H1 fails badly (we cannot reproduce, so a
reviewer will say we measured something different).

## Limitations stated up front
Cross-sectional; infertility self-reported and lifetime (diet measured now);
24-hour recalls measure usual intake with error; approximations for AHEI and
DI-GM; NHANES does not record time trying to conceive in a way that separates
male factor. These limit every paper in this literature equally, which is the point
of the exercise.
