# Pre-registration addendum: NDNS (UK) validation — written before any NDNS output

Data: UK NDNS Rolling Programme Years 1-15 (UKDS SN 6533, End User Licence). Data stay on
the author's laptop; only aggregate results (`ndns_results/`) leave it.

## Why NDNS
NHANES has only 2 recall days, so the v1/v2 "truth" was either partly circular (shrunk 2-day
mean) or simulated. NDNS has **up to 4 days per person**:
- **Main (Intake24 online 24-h recalls, Years 12-15, 2019-2023)**: up to 4 non-consecutive recalls.
- **Replication (4-day estimated food diaries, Years 1-11, 2008-2019)**: different method.
With 4 days we can test 1 vs 2 days against an **independent reference built from days 3+4**
(a real-data holdout, not a simulation).

## Sample
Adults 19+, 4 valid days (day energy 250-8000 kcal), body weight available (measured; else
self-reported in Y12-15), not pregnant (PregNTJ == 1 excluded). Weights: wtd_Y1215 (else
wti_Y1215) for recalls; wti_* per diary wave, normalised to mean 1 within wave. Cluster
bootstrap by sampling area (PSU), 500 replicates.

## Priority flags (UK scheme, 10 flags; severity = relative distance past threshold, uncapped)
fibre < 30 g; fruit & veg < 5 portions (80 g; juice/smoothie max 1, beans max 1, dried
fruit x3, purée x5); red & processed meat > 70 g; free sugars > 5 % energy; saturated fat >
10 % energy; sodium > 2400 mg (6 g salt); protein < 0.75 g/kg; calcium < 525 mg (UK EAR);
iron < UK EAR (men 6.7; women 19-50 11.4; women 51+ 6.7 mg); alcohol > 16 g/day (14 units/wk).
Weightings: equal; evidence (GBD/SACN: fruit&veg, sodium = 3; fibre, free sugars, sat fat,
red meat, alcohol = 2; protein, calcium, iron = 1). Comparability scheme "US-style" = the
NHANES thresholds minus whole grain (not in NDNS), equal weights.

## Analyses
1. **Real holdout (primary)**: top priority from day 1, and from days 1+2, vs reference from
   days 3+4. Also all 6 splits of the 4 days (order-free), reliability of two disjoint 2-day
   references, kappa day 1 vs day 2, top-3 coverage.
2. **Simulation truth** (as NHANES v2) with within-person variance from 4 days: 1-4 days.
3. **Confidence rule**: shrinkage parameters and threshold set on training years (recall:
   Y12-13; diary: Y1-8), evaluated on test years (recall: Y14-15; diary: Y9-11), both on the
   real holdout and in simulation; vs margin rule, random same share, everyone, nobody.
   Share-asked curve 10-90 %.
4. Recall-order effects (mean intake by day number); subgroups (sex, women 19-44, 65+,
   day-of-week of day 1, income tertile).

## Hypotheses (UK)
- **U1** Day 1 matches the independent days-3+4 reference for < 60 % of adults, and days 1+2
  improve on day 1 by >= 5 points (primary, recall data).
- **U2** Simulation: 1 day < 60 %; 2 days >= 5 points better.
- **U3** Confidence rule (~30 % asked, test years, real holdout) gets >= half of the gain of
  asking everyone and beats a random 30 %.
- **U4** Top-3 coverage from day 1 (vs reference) >= 75 %.
- **U5** Replication: U1 direction holds in the diary data.
