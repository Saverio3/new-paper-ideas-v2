# Pre-registration: Would a second day's food record change what a dietitian prioritises?

Status: written **before** any day-1 vs day-2 comparison. Data: NHANES 2013-14 (H),
2015-16 (I), 2017-18 (J), copied from the public files downloaded for other pilots.
Later changes go to `DEVIATIONS.md`.

## Question
Dietitians often see one day of intake (a 24-hour recall or a one-day record) and choose
what to work on first. Day-to-day variation is well documented for population estimates;
the practical question is how often it changes **the first thing a dietitian would tell
this person**, and when a second day is worth asking for.

## Data and sample
Adults aged 20+ with two reliable 24-hour recalls (day 1 in person, day 2 by telephone
3-10 days later), not pregnant. Nutrients from DR1TOT/DR2TOT; food groups and added sugars
from FPED; body weight from BMX. Survey weights: day-2 dietary weights, pooled.

## Priority flags (`flags.csv`, editable by the dietitian)
Ten practice-relevant flags (fibre density, fruit/veg, whole grain, added sugar %E,
saturated fat %E, sodium, protein g/kg, calcium and iron vs EAR, alcohol). For each flag a
*severity* = relative distance beyond its threshold, capped at 1 (0 if not triggered),
multiplied by the flag's weight. **Top priority** = flag with the highest weighted
severity (or "none"). The pilot uses equal weights; the dietitian's ranking replaces them
in the full study.

## Comparisons
- **A**: top priority from day 1 vs from day 2 (two single-day assessments).
- **B**: day 1 vs the 2-day mean (does adding a second day change the decision?).
- **C**: each vs a measurement-error-corrected reference: per-nutrient best linear unbiased
  predictor (2-day mean shrunk toward the population mean by the within/between variance
  ratio, estimated from the two recalls).
- Agreement on the top-3 set (Jaccard), per-flag agreement, Cohen's kappa.
- Systematic day-1 vs day-2 differences (mode, weekday) reported.

## Decision rule (tested out of sample)
"Ask for a second day if the day-1 margin between the top and second priority is below
tau". tau is set on 2013-2016 so that 30 % of people would be asked; performance (agreement
with the corrected reference C, share asked) is evaluated on 2017-2018 only.

## Hypotheses
- **H1** Day-1 top priority agrees with the 2-day-mean top priority for < 70 % of adults.
- **H2** Day 1 and day 2 agree on the top priority for < 60 % of adults.
- **H3** The margin rule (30 % asked) raises agreement with reference C by >= 10 points on
  2017-2018, compared with day 1 alone.
- **H4** Flags based on episodically eaten items (alcohol, whole grains, fruit/veg) flip
  more often than flags based on nutrients spread over many foods (sodium, saturated fat).

## Verdict
**GO** if H1 or H2 holds (the second day matters in practice) and H3 holds (a simple rule
captures most of the benefit). **INFORMATIVE** if the decision is stable (agreement >= 80 %):
then a single day is adequate for prioritising, which is also useful for practice.
