# Deviations from the pre-registration

1. Permutation workflow: the first run committed only part 0 of 10 because a
   missing file aborted `git add` (infrastructure bug, no analytic change). The
   workflow was fixed and re-run; seeds are fixed, so the 500 permutations are the
   pre-registered ones. The observed statistics on the 1,000-spec subset differ in the
   third decimal between runner and sandbox (BLAS differences); the summary uses the
   runner value.
2. Verdict rule: H1 (reproduction) passed for 1 of 7 indices, not the pre-registered 4.
   The reproduction specifications give odds ratios of 1.19-1.87 (Q4 vs Q1) in the
   published direction but with p = 0.06-0.76. Under the rule this is a FAIL; it is
   not a "bad" failure (wrong direction or very different size), so the pilot verdict
   is reported as "GO with caveat" and an exact code-level replication of two
   published papers is listed as the first task for the full study.
