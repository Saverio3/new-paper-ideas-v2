# NDNS second-day study — v5 analysis plan (written before running v5)

Date: 10 December 2026. Committed to the repository before the v5 script was run on the NDNS data.

## Why v5 exists

The v1/v2 results showed that exact top-1 agreement is dominated by one flag. Under the
primary scoring rule, free sugars above 5% of energy is the reference top priority for 46%
(recalls) and 54% (diaries) of adults. A rule that ignores the food records and always
chooses free sugars therefore matches the reference at least as often as day 1 (41.4%, 47.8%)
and about as often as days 1+2 (45.5%, 54.4%). This was noticed from aggregate results after
v1-v4, so everything below is a post hoc (but pre-run) analysis and will be reported as such.

## Questions

1. Does day-level intake data identify an individual's priority better than defaults that use
   no intake data?
2. Does a second day help, once agreement is measured in ways not dominated by the common flag?
3. Does combining one or two days with population information (shrinkage) beat both the raw
   day(s) and the defaults?
4. Does a targeted second day still compare well with asking everyone, with paired CIs?

## Methods compared (all parameters learned on training years only)

| Code | Uses intake data? | Description |
|---|---|---|
| POP | no | Most common reference priority in the training years, given to everyone |
| DEMO | no | Most common reference priority within sex x age band (19-39, 40-64, 65+), training years |
| D1 | 1 day | Top flag on day 1 (current approach) |
| D12 | 2 days | Top flag on the mean of days 1 and 2 (current approach) |
| S1 | 1 day | Shrinkage priority: most probable usual-intake top flag given day 1 (variance components and population mean from training years; 200 posterior draws) |
| S12 | 2 days | As S1, using days 1 and 2 |
| H1 | 1 day | Default unless confident: D1 if the posterior probability of the day-1 top flag is at least tau, otherwise POP; tau tuned on training years for accuracy |
| RULE | 1-2 days | v2 confidence rule: D12 for the 30% least confident (training-year cut-off), D1 otherwise |
| SRULE | 1-2 days | Shrinkage rule: S12 for the 30% least confident, S1 otherwise |

## Outcomes (survey weighted; reference = top flag on mean of days 3 and 4)

1. Accuracy (exact agreement).
2. Cohen's kappa (POP has kappa 0 by construction).
3. Balanced accuracy: mean over reference classes (with at least 30 people) of the share whose
   priority is recovered. POP and DEMO score close to 1 / number of classes.
4. Accuracy among people whose reference priority is not the dominant flag.
5. Acceptable goal: the chosen flag is above its threshold on the reference days.
6. Severity captured: severity of the chosen flag on the reference days divided by the
   severity of the reference top flag (mean, people with any reference flag).
7. Per-flag sensitivity and positive predictive value.

## Evaluation sets

Primary: test years only (recalls Y14-15; diaries Y9-11), because POP, DEMO, tau, the
confidence cut-off and the shrinkage parameters are all learned on the training years.
Secondary: all years.

## Inference

Cluster bootstrap over primary sampling units (500 replicates), paired: every difference is
computed within the same bootstrap sample. Differences reported with 95% CIs:
D1-POP, D12-POP, S1-POP, S12-POP, H1-POP, D12-D1, S12-S1, S1-D1, RULE-D12, RULE-D1,
RULE-expected random (random asking the same share), SRULE-S12, SRULE-POP.

## Decision rules for the paper (fixed now)

- If S1 (or S12) has accuracy at least as high as POP (lower 95% limit of the difference above
  -1 point) AND higher balanced accuracy and kappa than D1: the main message becomes
  "use the record, but combine it with population information"; shrinkage is the recommended
  approach and the raw-day results become the baseline.
- If no intake-based method reaches POP accuracy: the main message becomes "for most adults a
  population default is as accurate as one or two days of records; the records mainly add
  information about less common priorities", reported with balanced accuracy and per-flag results.
- D12 vs D1 is judged on balanced accuracy and kappa as well as accuracy. A second day is
  described as helpful only if the paired CI for balanced accuracy excludes 0.
- RULE vs everyone and vs random is described as "similar" only if the paired CI lies within
  plus or minus 3 points; otherwise the actual difference is reported.
- All 24 scoring rules are re-run for POP, D1, D12, S1 and S12 (accuracy and balanced accuracy),
  to show whether conclusions depend on the scoring rule.
