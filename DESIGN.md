# Pre-registration: What do people on GLP-1 medicines eat? Protein, micronutrient and diet-quality adequacy in a nationally representative US sample

Status: written **before** any diet outcome was compared between groups. Data are
downloaded by `fetch_nhanes.py`; before freezing `analyse.py` only file lists,
variable names and the **number of GLP-1 users** (needed to set the design) may be
inspected. Later changes go to `DEVIATIONS.md`.

## Why
GLP-1 receptor agonists (semaglutide, liraglutide, dulaglutide, tirzepatide, ...)
cut appetite and energy intake. Guidance asks dietitians to protect lean mass
(protein 1.2-2.0 g/kg adjusted body weight during weight loss) and to prevent
micronutrient shortfalls. Published intake data come from small convenience
samples (e.g. retail customers keeping food records). No nationally
representative estimate exists. NHANES 2021-2023 records every prescription taken
in the past 30 days together with two 24-hour recalls and measured weight.

## Data
NHANES August 2021-August 2023 (L, primary) and 2017-March 2020 pre-pandemic (P,
pooled secondary). Adults >= 20 y with a reliable day-1 recall, not pregnant.
Files: DEMO, RXQ_RX, DR1TOT/DR2TOT (+IFF), BMX, DIQ, GHB, DSQTOT (30-day supplements),
WHQ, SMQ, ALQ, PAQ, INQ/HIQ, FPED (if released for 2021-23).

**Exposure**: any GLP-1 receptor agonist in RXQ_RX (generic name contains
semaglutide, liraglutide, dulaglutide, exenatide, lixisenatide, albiglutide or
tirzepatide; fixed-ratio insulin combinations included).

**Comparison groups**
- **C1 active comparator (primary)**: adults with diagnosed diabetes taking at least one
  other glucose-lowering medicine and no GLP-1 RA. Compared with GLP-1 users who have
  diabetes. Same indication, so confounding by indication is reduced.
- **C2 weight-matched non-users**: adults without a GLP-1 RA, reweighted (entropy
  balancing on age, sex, race/ethnicity, education, poverty-income ratio, BMI,
  diabetes, HbA1c, cycle) to the GLP-1 users. Compared with all GLP-1 users.
- **Negative-control exposure**: DPP-4 inhibitor users vs other C1 members. DPP-4
  inhibitors act on the same incretin pathway but do not suppress appetite, so no
  energy reduction is expected. If one appears, the C1 design is picking up
  something other than the drug.

**Outcomes** (mean of available recall days; foods and beverages):
- **O1 energy intake** (kcal/day).
- **O2 protein**: g/kg adjusted body weight (ABW = IBW + 0.4 x (weight - IBW) when
  weight > 1.25 x IBW; IBW by Devine/Hamwi); share < 1.2 g/kg ABW; share < 0.8 g/kg
  actual weight (RDA); protein % energy.
- **O3 micronutrients**: share below the EAR (calcium, iron [EAR by sex and age],
  magnesium, zinc, vitamin A RAE, C, D, E, folate DFE, B12) and below the AI
  (potassium, fibre), from food only and from food + 30-day supplements.
- **O4 diet quality**: HEI-2020 total (only if FPED 2021-23 is available; otherwise
  P cycle only, reported as secondary).
- **O5 nutrient density** (per 1,000 kcal) for protein, fibre, calcium, iron:
  robust to energy under-reporting.

## Hypotheses (directional, pre-specified)
- **H1** GLP-1 users report lower energy intake than C1 (and C2).
- **H2** More than half of GLP-1 users consume < 1.2 g protein/kg ABW.
- **H3** Inadequacy (food only) is higher in users than in comparators for at least
  3 of the 10 EAR nutrients; supplements close part of the gap.
- **H4** Diet quality (HEI-2020) is not higher in users (difference <= +3 points).
- **H5** Negative control: DPP-4 users show no lower energy intake (|diff| < 100 kcal
  or CI covers 0).

## Estimation
Survey-weighted (dietary day-1 weights; pooled-cycle weights per NCHS) linear and
logistic regression with Taylor-linearised SEs, adjusted for age, sex,
race/ethnicity, education, PIR, BMI, HbA1c, insulin use; doubly robust version
combining entropy-balancing weights with the survey weights. Inadequacy prevalence
by the EAR cut-point method on the 2-day mean (pilot), with a sensitivity restricted
to people with both recall days, and a measurement-error shrinkage version (each
person's mean shrunk toward the group mean by the within/between variance ratio
estimated from the 2-day replicates).

## Robustness (pre-specified)
1. L cycle only vs P+L pooled. 2. Exclude implausible energy reporters (reported
energy / predicted BMR < 0.9, Mifflin-St Jeor). 3. Density outcomes (O5).
4. By sex. 5. Semaglutide/tirzepatide only (newer, stronger agents). 6. Users without
diabetes (weight-loss use) vs C2. 7. Unweighted. 8. E-values for H1 and the protein
shortfall difference.

## Pilot verdict
**GO** if the L cycle has >= 100 GLP-1 users with a valid recall, H1 is estimable with
a 95 % CI half-width <= 250 kcal, and the negative control passes. **WEAK** if
users < 100 (pool P+L and state the limitation). **NO-GO** if users < 50.

## Limitations stated up front
Cross-sectional: we see intake *while* on the drug, not change. Self-reported
24-hour recalls under-report, especially in people with obesity and people
dieting. Prescription use is self-reported for the past 30 days, with no dose or
start date. These limits are why the active comparator, the negative control and
the density outcomes are pre-specified.
