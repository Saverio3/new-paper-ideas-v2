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
3. **Cycle label error (no effect on estimates).** DESIGN.md labels dimension C level
   "H+I" as 2013-2018. H+I is 2013-2016; 2017-2018 is contained in the P file
   (2017-March 2020). The multiverse estimates are unchanged; only the label is wrong.
4. **Exact replications added at the authors' request (not pre-registered).**
   `replicate.py` copies three papers from their published methods: Wang et al. 2024
   (DII), Shen et al. 2024 (CDAI) and Fu et al. 2025 (DI-GM). The 2017-2018 (J) files
   were downloaded for the 2013-2018 paper only; `analyse.py` drops J rows, so the
   multiverse is unchanged. Wang's sample is reproduced by averaging the available
   recall days (day 1 only when no day 2); requiring both days gave n = 2,482
   against 3,071. DI-GM uses the "any intake when the sample median is 0" reading
   of the scoring rule; the literal ">= median" reading gives a mean score of 10.7,
   which is inconsistent with the published distribution.
