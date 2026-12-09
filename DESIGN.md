# Pre-registration: Do UK foods bunch just below the HFSS line?

Status: written and committed **before any outcome analysis**. The Open Food Facts
(OFF) snapshot is downloaded by `fetch_off.py`; only its column list, row counts
and missingness may be inspected before `analyse.py` is frozen. Every later change
goes to `DEVIATIONS.md` with a reason.

## Question
Since 2022 the UK has used the 2004/05 Nutrient Profiling Model (NPM) to decide
which products are "less healthy" (HFSS): foods scoring **4 or more** and drinks
scoring **1 or more**. The score drives placement restrictions (England, Oct 2022),
volume-promotion restrictions (Oct 2025), the TV/online advertising ban (voluntary
1 Oct 2025, statutory 5 Jan 2026) and Welsh/Scottish equivalents. A product at 3
escapes all of these; a product at 4 is caught. If firms respond, scores should
pile up at 2-3 and thin out at 4-5 **in the UK, in the regulated categories**,
but not abroad and not in unregulated categories.

## Data
OFF CSV export (snapshot date logged in `data/off_fetch_log.json`). Products
tagged as sold in the UK (treated) and in FR, DE, ES, IT, BE, NL, IE (controls).

**Cleaning (fixed rules)**: require energy, saturated fat, total sugars,
salt-or-sodium and protein per 100 g; drop impossible values (energy > 3,800 kJ;
any nutrient < 0 or > 100 g; saturated fat > fat + 0.5; sugars > carbohydrate + 0.5
when carbohydrate is present); drop duplicated barcodes; sodium = salt / 2.5 when
sodium is missing.

**NPM 2004/05 score** (FSA/DH technical guidance 2011): A points for energy
(> 335 kJ steps to 10), saturated fat (> 1 g steps), total sugars (> 4.5, 9, 13.5,
18, 22.5, 27, 31, 36, 40, 45 g), sodium (> 90 mg steps); C points for
fruit/veg/nuts (> 40 % = 1, > 60 % = 2, > 80 % = 5), AOAC fibre (> 0.7 ... > 3.5 g)
and protein (> 1.6 ... > 8.0 g). If A >= 11, protein counts only when FVN points = 5.
Score = A - C. FVN % = declared value, else OFF ingredient-based estimate, else 0.
Fibre missing = 0 points in the main analysis (the guidance's conservative case).

**Groups**
- *In scope*: the 13 regulated categories (soft drinks with added sugar; savoury
  snacks; breakfast cereals; confectionery; ice cream/lollies; cakes/cupcakes;
  sweet biscuits/bars; morning goods; desserts/puddings; sweetened yoghurts;
  pizza; potato products; ready meals/breaded/battered items), mapped from OFF
  `categories_tags` by the fixed keyword lists in `categories.py`.
- *Out of scope*: all other foods (cheese, meat, fish, bread, pasta, rice, oils,
  sauces, nuts, fruit, vegetables, ...).
- *Treated country*: sold in the UK. Main: UK-only products (not tagged for any
  control country). Sensitivity: any UK-tagged product.
- *Control countries*: tagged for any of FR, DE, ES, IT, BE, NL, IE and **not** UK.
- Foods and drinks analysed separately (different thresholds).

## Estimands and hypotheses
Let N_s = products with score s. Bunching statistic for foods:
`L = log[(N_2 + N_3) / (N_4 + N_5)]`.

- **H1 (primary, difference-in-bunching)**: `D = L_UK,in - L_EU,in > 0`, with EU
  products reweighted to the UK category mix (13 categories).
- **H2 (triple difference)**: `DDD = D_in - D_out > 0` (out-of-scope foods provide
  the counterfactual UK-vs-EU gap that is not caused by the rules).
- **H3 (sharpness)**: among all 30 interior split points s|s+1 from -5|-4 to 24|25,
  the UK-in-scope minus EU-in-scope gap at 3|4 is the largest (rank 1).
- **H4 (mechanism, knife edge)**: among in-scope products at score exactly 3, the
  share whose sugar, saturated fat, sodium or energy sits within 5 % below the
  next points threshold (i.e. one small change from scoring 4) is higher in the
  UK than in the EU.
- **H5 (drinks)**: soft drinks bunch at 0|1 in the UK more than in the EU. This is
  confounded by the Soft Drinks Industry Levy (sugar bands at 5 g and 8 g/100 ml)
  and is reported as descriptive only.
- **Positive control (method check)**: under the 2017 Nutri-Score, foods scoring
  0-2 got a B and 3-10 a C, so French products should bunch at 2|3. If the method
  cannot see that, a null on H1 is uninformative.

## Estimation and inference
- Point estimates on the cleaned data; 95 % CIs from 2,000 product-level bootstrap
  draws stratified by country group x scope (seed 20261210).
- Secondary estimator: Kleven-style excess mass. Degree-5 polynomial fitted to the
  UK in-scope score histogram (scores -10 to 30) excluding the window [1, 6];
  excess mass b = (observed - counterfactual) on {1, 2, 3} / mean counterfactual;
  plus a control-based counterfactual (EU in-scope histogram rescaled to UK
  totals outside the window).
- Pilot verdict = **GO** if H1 and H2 both have 95 % CIs above zero and H3 ranks
  3|4 first; **WEAK** if only H1 holds; **NO-GO** otherwise.

## Robustness (all pre-specified)
1. Windows: {3} vs {4}; {1,2,3} vs {4,5,6}.
2. Fibre missing -> excluded instead of 0 points.
3. FVN declared-only (estimate ignored).
4. Any-UK products instead of UK-only.
5. Each control country on its own (FR, DE, ES, IT, BE, NL, IE).
6. Popularity-weighted (OFF unique scans).
7. Exclude products with OFF data-quality error tags.
8. Products last modified from 2023 onwards (post-placement rules).
9. Per-category D for each of the 13 categories (heterogeneity).
10. Own-label (supermarket brands) vs branded.

## Exploratory (labelled as such)
Cohorts by OFF creation year (entry date is not formulation date; descriptive
only); the 2018 NPM (published Jan 2026) reclassification of products now
sitting at 2-3; nutrient-level heaping at each points threshold.

## Known limitations
OFF is crowd-sourced, not a sales-weighted census; country tags reflect where a
product was scanned; fibre and FVN are often missing; we cannot separate
reformulation from new-product design or from portfolio selection. Each is
addressed by a robustness check above or stated as a limitation.
