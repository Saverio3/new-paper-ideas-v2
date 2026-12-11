# Frontier "measurement-layer" pilots — results

Thesis: the autonomous-AI waves (agents, robots) are built by engineers who are
weak at exactly what an econometrician is strong at — **measurement, causal
inference, and risk under scarce data**. Each pilot shows a widely-used naive
method failing, and a rigorous method fixing it. All are ground-truth
simulations (we set the truth, then test which method recovers it — the standard
way to validate a method before a real-data study).

Run: `python pilot_a_agenteval.py` / `pilot_b_interference.py` / `pilot_c_risk_scarcity.py`
(needs `numpy pandas scipy scikit-learn statsmodels`).

---

## Pilot A (#1) — Rigorous agent / LLM evaluation
Naive leaderboards average success rates, confounding model **ability** with task
**difficulty** (stronger models get harder tasks). Recovering the TRUE ranking,
averaged over 60 simulated eval runs:

| method | Spearman → truth | picks #1 right |
|---|---|---|
| Naive accuracy | **0.285** | **33%** |
| Bradley-Terry / Elo | 0.808 | 65% |
| Bayesian hierarchical | 0.656 | 55% |

And the naive #1 isn't even stable: across 400 bootstraps the top model changes,
holding #1 only **46%** of the time (8 different models reach #1).

**Takeaway:** naive leaderboards barely beat chance at ranking agents; a
difficulty-adjusted model roughly triples ranking fidelity. (BT edged the Bayesian
version here because its structure matches this data; the Bayesian method adds
calibrated uncertainty BT lacks — in a paper you'd report both.)

## Pilot B (#3) — A/B testing on interacting agent fleets
Agents sharing a resource interfere (congestion), so a standard A/B test
estimates only the *direct* effect and misses the *spillover*. True effect of
rolling a change out to the whole fleet = **+0.020**:

| method | estimate | bias |
|---|---|---|
| Naive A/B (diff-in-means) | **+0.097** | **+0.077** |
| Cluster-randomised | +0.020 | ~0 |
| Exposure-adjusted regression | +0.017 | −0.003 |

**Takeaway:** the naive test says "+0.10, clear win" — ~5× the real fleet-wide
effect. Trusting it means shipping changes that compete their own gains away.
Cluster-randomisation / exposure-adjustment recover the truth.

## Pilot C (#2) — Pricing autonomous-system risk under data scarcity
25 operators, incidents rare, exposure wildly unequal; **11 of 25 have zero
recorded crashes** (not safe — just low mileage). Error vs the TRUE rate:

| method | RMSE(log) all | RMSE(log) scarce half |
|---|---|---|
| Naive empirical rate | **9.88** | **12.99** |
| Laplace-smoothed | 1.01 | 1.32 |
| Empirical-Bayes credibility | **0.39** | **0.40** |

Example new entrant — 0 crashes in 0.017M miles (true rate 3.7/M): naive says
**0.00/M** ("perfectly safe", unusable); empirical-Bayes credibility says
**3.13/M**, shrunk toward the fitted fleet mean (3.16/M) with wide uncertainty.

**Takeaway:** naive/empirical rates are unusable when exposure is tiny and events
are rare; a Gamma-Poisson credibility model (classic actuarial partial pooling)
cuts error ~25× and gives sane, uncertainty-aware prices — the exact method the
robot-insurance land-grab needs and mostly lacks.

---

## Verdict
All three show the same thing: in the autonomous-AI era, **naive quantitative
methods fail in characteristic ways, and standard econometric/actuarial fixes
work** — a wedge that rewards statistical rigor over engineering muscle.

- **Paper-ability:** each is a genuine methods contribution (agent-eval rigor;
  causal inference under interference for agent fleets; risk pricing under
  scarcity). A, B, C could each anchor a short methods paper or workshop piece.
- **Build-ability:** A and B are the natural products (an eval/experimentation
  layer for teams deploying agents); C is the risk-model IP under the insurance
  layer.
- Next real step for a paper: swap the simulation for a public dataset (open
  agent-benchmark logs for A/B; California DMV AV disengagement/collision reports
  for C) and add a clinician/insurer or ML co-author for credibility.
