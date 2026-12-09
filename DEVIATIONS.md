# Deviations from the pre-registration

1. Wales 2015/16 workbook could not be located on the PHW site; 2015/16 is excluded for
   both nations. 2019/20 and 2020/21 are excluded as pre-registered (COVID).
2. 2021/22 (reference year): 3 Welsh LAs have suppressed obesity figures (low post-COVID
   participation); they are missing for that year only.
3. Parsing check (before any comparison): LA-weighted Wales totals reproduce the published
   all-Wales obesity prevalence within 0.04 pp in every year.
4. H4 (healthy weight) is replaced by overweight-including-obesity only if needed; the
   England healthy-weight series was not downloaded in the same format. Main outcome is
   unaffected.
5. Cluster-robust SEs use the G/(G-1) correction only (statsmodels adds a further
   (n-1)/(n-k) factor, about 6 % larger SEs); the wild-bootstrap and randomisation p-values
   do not depend on this choice.
