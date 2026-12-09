# Pre-registration: Did universal primary free school meals in Wales change obesity at school entry?

Status: written **before** any Wales-vs-England comparison. Data are downloaded by
`fetch_cmp.py`; before freezing `analyse.py` only file layouts, years and local-authority
(LA) coverage may be inspected. Later changes go to `DEVIATIONS.md`.

## Policy and contrast
Wales extended free school meals to all primary pupils, starting with Reception from
September 2022 and completing the rollout by September 2024. In England, Reception pupils
have had universal infant free school meals since September 2014, so English
Reception children had no change in 2022-2025. Comparing Reception-age (4-5 y) obesity in
Wales with England, before and after 2022/23, isolates the Welsh change.

## Data
- Wales: Child Measurement Programme (CMP), Reception, by LA and year (2012/13-2024/25;
  2019/20-2020/21 disrupted by COVID and excluded from the main analysis).
- England: National Child Measurement Programme (NCMP) via OHID Fingertips, Reception, by
  upper-tier LA and year.
- Outcomes: prevalence of obesity (main; BMI >= 95th centile UK90), overweight including
  obesity, healthy weight.

## Estimation
1. **Two-way fixed effects DiD** at LA-year level, weighted by number measured:
   `prev_lt = a_l + d_t + beta * Wales_l * Post_t + e`, Post = 2022/23 onwards.
2. **Event study** with leads 2012/13-2018/19 and lags 2022/23-2024/25 (2021/22 = reference).
3. **Dose**: Post split into 2022/23 (first year, partial exposure) and 2023/24-2024/25.
4. Inference: SEs clustered by LA; wild cluster bootstrap (Rademacher, 9,999 draws) and
   randomisation inference over placebo "treated nations" (random sets of 22 English LAs
   assigned as treated; 2,000 draws).
5. **Synthetic control** for Wales as a whole using English regions as donors
   (pre-period 2012/13-2018/19).

## Hypotheses
- **H1** beta < 0 for obesity (Welsh Reception obesity falls relative to England).
- **H2** Pre-trends: joint test of leads p > 0.10.
- **H3** The effect is larger in 2023/24-2024/25 than in 2022/23.
- **H4** Healthy-weight prevalence rises (beta > 0).
- Report the minimum detectable effect (80 % power) from the randomisation distribution.

## Robustness
Include COVID years; drop 2021/22 (post-COVID rebound); England restricted to LAs outside
London (London universal primary meals from 2023/24 affect older siblings and household
budgets); unweighted; LA-specific linear trends; levels vs log-odds.

## Verdict rule
**GO** if H2 passes and the MDE is <= 1 percentage point (an effect of the size found for
London would then be detectable); **INFORMATIVE-NULL** if H2 passes, beta ~ 0 and the MDE is
<= 1 pp; **NO-GO** if pre-trends fail or the data cannot be assembled at LA level.
