# Pre-registration v2 (written after the v1 pilot, before any v2 run on real women)

The v1 pilot (DESIGN.md, results/opt_*.parquet) showed three problems: (i) without an
added-sugar limit the optimiser chose fortified sweet foods; (ii) the L1 objective spreads
change over many foods, so "swaps" were not minimised; (iii) results depended on an
arbitrary candidate list (top-N by popularity). v2 (`optimise_v2.py`) fixes these:

- Added-sugar guard-rail from FPED: added sugar <= max(current share, 10 % of energy).
- Candidate list `candidate_foods.csv` built by explicit rules (eaten by >= 0.5 % of women
  in a cycle, priced, not sweets/sugary drinks/alcohol/fats-oils-sauces, added sugar <= 1.5
  tsp/100 g, sodium <= 800 mg/100 g, keyword exclusions). Column `include_override` lets a
  dietitian include/exclude any food; the pilot uses the rule-based list unchanged.
- Mixed-integer programme: minimise the number of foods changed; tie-breakers portions
  moved then cost. 5 % MIP gap, 12 s time limit per plan.
- Target sets: all 13; all but vitamin D; all but vitamin D and EPA+DHA ("supplement
  scenario": UK/US advice already recommends vitamin D, and omega-3 is commonly advised
  as a supplement in pregnancy).

## Hypotheses (v2)
- **H1** < 15 % currently meet all 13 targets (unchanged).
- **H2'** In the supplement scenario, >= 50 % of women can meet all remaining targets with
  <= 5 food changes.
- **H3** Median extra cost of the minimal-change plan (supplement scenario) <= $1.00/day (2013-18 $).
- **H4** The nutrients most often left short are EPA+DHA and vitamin D.
- **H5** Low-income women (PIR < 1.3) need no more food changes than others (median diff <= 1).

## Robustness (random 1,000-woman subsample, seed 20261210)
EAR targets; strict list (>= 1 % eaten); broad list (>= 0.25 %); day-1 only; 2017-18 only;
max 3 changes (share of targets met); cost objective (cheapest plan with <= 5 changes).

## Verdict
**GO** if H2' and H3 conclusions hold in main and in the strict/broad/EAR variants.
