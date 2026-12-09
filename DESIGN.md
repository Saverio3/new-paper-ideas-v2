# Pre-registration: Did the UK junk-food ad ban change what people search for?

Status: written, and the term list (`terms.py`) frozen, **before any Google Trends
data were downloaded**. Changes after data arrive go to `DEVIATIONS.md`.

## Policy
TV advertising of identifiable "less healthy" (HFSS) products between 05:30 and
21:00 and all paid online advertising of them is banned in the UK from
**5 January 2026** (statutory), with an industry voluntary agreement to comply
from **1 October 2025**. Pure brand advertising (no identifiable HFSS product)
is exempt. We therefore expect, at most, a modest effect on interest in HFSS
brands, and it may be absorbed by brand-only creative.

## Data
Weekly Google Trends interest, 2 Jan 2022 - 5 Dec 2026, for 35 pre-registered
brand terms in six markets: GB (treated) and IE, US, CA, AU, NZ (donors, no
comparable ban). One request per term x market (own 0-100 scale), pulled twice
and averaged (Google samples searches). Terms (see `terms.py`):
- **Treated (22)**: HFSS-heavy brands advertised in TV/online (snacks,
  confectionery, ice cream, sugary drinks, fast food, food delivery).
- **Placebo food (8)**: zero-sugar or non-HFSS brands (Coke Zero, Diet Coke,
  Heinz, Alpro, Activia, Nescafe, Barilla, Lipton).
- **Placebo non-food (5)**: Nike, IKEA, Netflix, Spotify, Lego.

## Outcome and estimators
y = log(1 + interest), averaged over pulls. Series with more than 10 % zero weeks
in any market are dropped for that market (pre-specified, before seeing levels).

1. **Per-term difference-in-differences** (GB vs donor mean), with term x market
   and term x week fixed effects:
   `y_tmw = a_tm + d_tw + beta_t * GB_m * Post_w + e`.
   Post = from 1 Oct 2025 (main); 5 Jan 2026 (alternative); event study by
   4-week bins from -52 to +48 weeks.
2. **Pooled triple difference**: treated terms vs placebo terms, GB vs donors,
   pre vs post. Primary estimand `delta = mean(beta | treated) - mean(beta | placebo food)`.
3. **Synthetic control per treated term** (donor-country weights fitted on the
   pre-period, 2022-01 to 2025-09; augmented with ridge, Ben-Michael et al. 2021),
   with in-space placebos (each donor treated in turn).

**Inference**
- Clustered SEs by term (pooled) and Newey-West (per term).
- **Placebo-in-time** (main calibration): the same estimator applied to fake ban
  dates every 4 weeks from 2023-01 to 2024-12, using only data before each fake
  post-window ends and never after 2025-09. Its distribution gives the false-positive
  rate and the minimum detectable effect (MDE) of the design.
- Permutation across terms: randomly relabel which terms are "treated" (1,000 draws).

## Hypotheses
- **H1 (primary)**: delta < 0 (HFSS brand searches fall in GB relative to donors
  and to placebo brands), with the placebo-in-time p < 0.05.
- **H2**: the effect is larger for brands whose UK advertising is product-led
  (snacks/confectionery/drinks) than for fast-food chains that can switch to
  brand-only creative.
- **H3**: placebo non-food brands show no GB-specific break (|delta| < MDE).
- **H4 (anticipation)**: no break at 5 Jan 2026 beyond the Oct 2025 break.
- Report the MDE whatever happens: if the design cannot detect a 5 % change, a
  null is uninformative and the paper is not viable.

## Verdict rule for the pilot
**GO** if H1 holds and H3 passes; **INFORMATIVE-NULL** if delta is near zero and
the MDE is at most 5 %; **NO-GO** if the MDE is above 10 % (design too noisy) or
Google Trends cannot be collected reliably.

## Threats
January diet season (absorbed by term x week effects and donor markets with the
same calendar); Irish viewers see UK channels (sensitivity: drop IE); brand-level
global shocks (absorbed by term x week); Google Trends sampling noise (two pulls,
log scale); possible substitution towards brand-only ads (H2).
