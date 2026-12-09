# Deviations from the pre-registration

1. **Fruit/vegetable/nut (FVN) percentage unavailable** (found at download, before
   any outcome analysis). The current OFF CSV export no longer contains any
   `fruits-vegetables-nuts*` column, so FVN points are 0 for every product. This
   overstates scores for fruit-rich products, equally in the UK and EU. Added
   robustness check: drop fruit-heavy categories (`categories.FRUIT_HEAVY`).
2. Soft-drink tags: `en:fruit-based-beverages` removed from the in-scope soft-drink
   list before analysis (pure juices are not in scope); yoghurts placed before
   desserts in the first-match order (OFF tags most yoghurts as desserts too).
3. Robustness checks with fewer than 50 products in any cell are reported as 'too few products' instead of crashing (own-label subset).
4. Own-label flag: OFF brand tags carry a language prefix (e.g. 'xx:tesco'); prefix stripped before matching (the first run flagged no UK product as own-label). Main estimates unaffected.
