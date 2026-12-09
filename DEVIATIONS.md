# Deviations from the pre-registration

1. NHANES SAS transport files store zero as ~1e-80; values below 1e-9 are set to 0
   (found while testing the solver on a synthetic diet, before any real optimisation).
2. Robustness check 7 ("swaps capped at 3") needs an integer programme; it is not run in
   the pilot. Planned for the full study.
