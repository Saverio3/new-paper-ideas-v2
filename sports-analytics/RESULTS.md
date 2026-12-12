# Sports analytics — three econometric pilots (2026-12-12)

All three are **ground-truth simulations**: the true value is set by us, so we can
measure which estimator recovers it. Each proves a standard naive sports stat is
biased and an econometric method fixes it. For a paper, swap the simulated data
for open play-by-play / results data (StatsBomb open data, NBA play-by-play,
World Aquatics / World Athletics results).

## Pilot 1 — Women's volleyball: small-sample player ranking
300 simulated seasons, 230 players, bench players 4–45 attempts.

| method | Spearman→truth | top-20 recall | RMSE(rate) | flukes in top-20 |
|---|---|---|---|---|
| naive kill% | 0.685 | 0.44 | 0.079 | **4.28** |
| Laplace | 0.682 | 0.44 | 0.069 | 4.14 |
| EB credibility | 0.719 | 0.59 | 0.048 | **0.11** |
| partial pool (by role) | **0.769** | 0.58 | **0.043** | 0.65 |

Naive top-20 contains ~4 below-median players who got lucky in a small sample;
empirical-Bayes credibility removes almost all of them and halves the error.

## Pilot 2 — Basketball: causal effect of a strategy under confounding
400 simulated seasons. TRUE effect = +0.060 pts/possession.

| method | est effect | bias | |bias|/true |
|---|---|---|---|
| naive diff | 0.457 | +0.397 | **6.6×** |
| OLS adjust | 0.060 | +0.000 | 0.0× |
| IPW | 0.060 | 0.000 | 0.0× |
| AIPW (doubly robust) | 0.060 | −0.000 | 0.0× |

Naive comparison overstates the tactic ~6.6× because better teams use it more.
All three causal estimators recover the true effect.

## Pilot 3 — Olympic individual sport: ability under uneven conditions
15 simulated seasons, 120 athletes, 40 meets; athletes enter a biased subset of meets.

| method | |Spearman|→truth | top-15 recall |
|---|---|---|
| naive season-best | 0.602 | 0.43 |
| naive mean mark | 0.783 | 0.64 |
| mixed-effects (athlete RE + meet FE) | **0.987** | **0.89** |
| Bradley-Terry (head-to-head) | 0.982 | 0.87 |

Ranking by best time rewards athletes who raced in fast meets / weak fields.
Adjusting for conditions nearly perfectly recovers true ability.

## Honest status
- These show the **methods** work. They are not yet a paper — a paper needs one of
  them run on a real open dataset, plus ideally a domain co-author.
- Strongest paper candidate: **Pilot 1** (small-sample shrinkage in women's / lower-
  division volleyball) — least picked-over, and uniquely suited to an econometrician.
- Pilots 2 and 3 use methods already appearing in the sports-analytics literature
  (causal inference, mixed models), so their novelty is fragile without a genuinely
  untested question.
