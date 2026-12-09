# Pre-registration: Small swaps for a healthy pregnancy. The fewest and cheapest food changes that let women of reproductive age meet pre-conception nutrient targets

Status: written **before** any optimisation was run on the real data. Inspected so
far: file lists, variable names and the price file layout. Later changes go to
`DEVIATIONS.md`.

## Question
Diets of women aged 18-44 fall short on several nutrients that matter before and in
early pregnancy (folate, iron, choline, vitamin D, B12, omega-3 fats, calcium). Advice
usually lists foods to eat, not how far a woman's *own* diet is from the targets. For
every woman in a nationally representative US sample we ask:
1. Which targets does her current diet already meet?
2. What is the **smallest change to her own diet** (measured in portions moved) that meets
   all targets, and which foods does it use?
3. What does that change **cost** per day at national average retail prices?
4. Which nutrients cannot be met from realistic foods (so a supplement is the right advice)?

## Data
NHANES 2013-14 (H), 2015-16 (I), 2017-18 (J): women aged 18-44, not pregnant
(`RHD143`, `RIDEXPRG`) and not breastfeeding (`RHQ200`), with a reliable day-1 recall.
Current diet = mean of available recall days (grams per food code per day).
Nutrient density per food code is computed from the individual foods files (nutrient /
grams, pooled over all records of that code in the cycle). Prices: USDA ERS Purchase to
Plate National Average Prices (PP-NAP) for the matching cycle (price per 100 g as eaten).

## Targets (RDA or AI for women 19-50; folate from food in DFE)
folate 400 ug DFE, iron 18 mg, calcium 1,000 mg, vitamin D 15 ug, B12 2.4 ug, choline
425 mg, zinc 8 mg, vitamin A 700 ug RAE, vitamin C 75 mg, magnesium 310/320 mg (by age),
potassium 2,600 mg, fibre 25 g, EPA+DHA 250 mg.
Guard-rails: energy within 95-105 % of current intake; sodium and saturated fat not above
max(current, 2,300 mg) and max(current, 10 % energy).
(Folic acid supplements are recommended before conception regardless; the paper reports
food-only folate and says so.)

## Optimisation (one linear programme per woman)
- Foods allowed: her own foods plus a candidate list = the 200 foods most often eaten by
  women 18-44 in that cycle (excluding alcohol, infant formula, supplements recorded as
  foods and anything without a price).
- Units: portions, where a portion = the median gram amount per eating occasion among
  consumers of that food.
- Objective: minimise total portions moved, sum |new - current| / portion.
- Bounds: new intake of a food <= max(current, 95th percentile of daily intake among
  consumers).
- If infeasible: goal-programming version minimising total % shortfall (weight 100)
  plus portions moved; the nutrients left short are recorded.
- A "swap" = a food whose amount changes by >= 0.25 portion.

## Pre-registered outputs and hypotheses
Survey-weighted (dietary day-1 weights, 3 cycles pooled):
- **H1** Fewer than 15 % of women currently meet all 13 targets.
- **H2** At least 80 % can meet all targets *except vitamin D* with at most 5 swaps.
- **H3** The median extra cost of the minimal-change diet is at most $1.00/day (2018 $).
- **H4** Vitamin D and choline are the targets most often unreachable from food.
- **H5** Women in low-income households (PIR < 1.3) need no more swaps than others
  (difference in median <= 1).

## Robustness (pre-specified)
1. EAR instead of RDA targets. 2. Exclude fortified ready-to-eat cereals and fortified
milks from the candidate list. 3. Candidate list of 100 and 400 foods. 4. Objective =
cost (cheapest diet within 10 portions moved). 5. Day-1 only. 6. 2017-18 only (prices and
foods from the same year). 7. Swaps capped at 3: share of targets met.

## Verdict rule
**GO** if the programme solves for >= 95 % of women and H2/H3 conclusions do not reverse
under robustness checks 1-3; **WEAK** otherwise.
