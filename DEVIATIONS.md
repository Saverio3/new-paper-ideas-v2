# Deviations from the pre-registration

1. **Fruit/vegetable/nut (FVN) percentage unavailable** (found at download, before
   any outcome analysis). The current OFF CSV export no longer contains any
   `fruits-vegetables-nuts*` column, so FVN points are 0 for every product. This
   overstates scores for fruit-rich products, equally in the UK and EU. Added
   robustness check: drop fruit-heavy categories (`categories.FRUIT_HEAVY`).
2. Soft-drink tags: `en:fruit-based-beverages` removed from the in-scope soft-drink
   list before analysis (pure juices are not in scope); yoghurts placed before
   desserts in the first-match order (OFF tags most yoghurts as desserts too).
