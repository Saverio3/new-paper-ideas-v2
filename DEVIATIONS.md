# Deviations from the pre-registration

1. **No drug names in NHANES 2021-2023 (found at schema inspection, before any
   outcome analysis).** The public RXQ_RX_L file holds only "any prescription in
   the past 30 days" and a count; NCHS did not collect drug names in this cycle. GLP-1
   users therefore cannot be identified in 2021-2023. The primary sample becomes all
   cycles with drug-level data, 2009-2010 to 2017-March 2020 (F, G, H, I, P), pooled with
   NCHS multi-cycle weights. Consequences: users are mostly people with type 2 diabetes
   on older agents (liraglutide, dulaglutide, exenatide), not weight-loss semaglutide or
   tirzepatide users. C1 (active comparator within diabetes) becomes the only primary
   comparison; C2 and the "users without diabetes" robustness check are reported only if
   there are at least 30 such users.
2. Code fix before results were read: string-typed categorical covariates were cast to float (crash); now detected with is_numeric_dtype. No analytic change.
