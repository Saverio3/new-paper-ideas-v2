# Deviations / additions

1. Exploratory (not pre-registered), run after seeing results: the pre-registered severity
   cap of 1 creates ties (e.g. whole grains = 0 on many days) broken by flag order. Scoring
   sensitivity: uncapped severities, dropping the whole-grain flag, and a 5-flag set give
   day-1 vs day-2 agreement of 0.37-0.42 and day-1 vs 2-day-mean agreement of 0.65-0.69
   (pre-registered: 0.44 and 0.66). Conclusion unchanged. The full study will use the
   dietitian's explicit ranking and weights (flags.csv) instead of equal weights.
2. Reference C (shrunk 2-day mean) uses both recalls, so the "ask everyone" arm is partly
   circular; the full study should validate against a cohort with >= 3 recalls.
3. Evidence-based flag weights (weight_evidence in flags.csv: GBD 2017 leading dietary risks = 3; SACN/WHO/CMO priorities = 2; nutrient adequacy = 1) added as a pre-specified sensitivity after v2; results/v2_summary_weight_evidence.json. Conclusions unchanged.
