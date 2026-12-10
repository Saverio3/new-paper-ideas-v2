# NDNS v2 addendum — written AFTER seeing NDNS v1 results, BEFORE any v2 output

Status: robustness and extension analyses prompted by v1 weaknesses. Labelled as such in the paper.

## Weaknesses in v1 and the response
1. **One flag dominated** (free sugars = top priority for 46-55 %). Cause: severity = gap / limit
   rewards strict limits (UK free-sugar limit 5 %: a typical 9-11 % intake scores ~1.0-1.2, while
   fibre 17 g vs 30 g scores 0.43). Response: **scoring multiverse** of 24 rules =
   3 weightings (equal; evidence = SACN/GBD/CMO as v1; gbd = GBD 2017 leading dietary risks:
   sodium, whole grains [fibre as proxy], fruit = 3; processed meat, alcohol = 2; others = 1)
   x 4 severity scales (rel = gap/limit; relcap = capped at 1; std = gap / between-person SD of
   4-day means, i.e. on a common statistical scale; pct = population percentile beyond the limit)
   x 2 free-sugar limits (5 % UK SACN; 10 % WHO strong recommendation).
   **Pre-specified recommended rule: evidence weights x std scale x 5 %** (chosen before running).
   Primary (continuity) remains equal x rel x 5 %.
2. **Recall gain +4.1 points (pre-registered >= 5)**: reported as a miss. Added: how often the
   gain is positive across 24 rules; simulation gain; plausible-reporter subset.
3. **Top-3 coverage < 75 %**: added **adaptive goal sets** — from day-1 posterior draws, add goals in
   order of probability until a calibrated threshold (set on training years) gives 70/80/90 %
   coverage of the days-3+4 top priority in the test years; report the average number of goals.
4. **Clinical impact of a wrong choice**: share of day-1 goals that are *not a problem at all*
   in days 3+4; share inside the reference top 3; median importance ratio (chosen / best).
5. **Ask-rule**: added a learned rule (penalised logistic regression on day-1 features:
   confidence, margin, number of flags, energy z and |z|, age, sex, weekend, max posterior
   probability, posterior entropy), trained on training years, compared with the confidence
   rule on test years (accuracy at 20-50 % asked; AUC).
6. **Under-reporting**: exclude 4-day mean EI:BMR (Schofield) < 1.10 (Goldberg/Black cut-off).
7. **Second-day timing**: weekday/weekend pattern of day 1 and day 2.

## Decision rules (stated in advance)
- Main conclusion ("a second day improves the priority") holds if gain > 0 in >= 20 of 24 rules
  in both data sets and the recommended rule's 95 % CI for the gain excludes 0.
- Free-sugar dominance is "fixed" if the recommended rule's most common top priority is < 35 %.
- The confidence rule is "robust" if it gets >= 50 % of the gain in >= 16 of 24 rules (both data).
