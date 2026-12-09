# Deviations from the pre-registration

1. NHANES SAS transport files store zero as ~1e-80; values below 1e-9 are set to 0
   (found while testing the solver on a synthetic diet, before any real optimisation).
2. Robustness check 7 ("swaps capped at 3") needs an integer programme; it is not run in
   the pilot. Planned for the full study.
3. Verdict: the optimiser returned a solution for 100 % of women (3,333), but H3 (median
   cost <= $1/day) reverses with 100- and 400-food candidate lists (1.09 and 1.49), so the
   pre-registered verdict is WEAK. Observed problem for the full study: without an added-
   sugar constraint and a dietitian-curated candidate list the optimiser picks fortified
   sweet foods (frosted cereal, chocolate sandwich cookies). Planned fix: FPED-based added-
   sugar and food-group constraints and an expert-curated, acceptability-scored food list.
