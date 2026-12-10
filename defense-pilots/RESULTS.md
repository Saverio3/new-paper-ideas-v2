# Three defense-adjacent pilots — results & honest verdicts

All on open data. Pilots 1 & 2 were run end-to-end; Pilot 3 is ready to run (VitalDB
is open but must be fetched over the internet — see RUNME.md). Each uses **multiple
methods compared + an ensemble**, not a single model.

---

## Pilot 1 — Predictive maintenance / Remaining-Useful-Life (NASA C-MAPSS)
Predict how many cycles an engine has left, from sensor trends. Test = held-out engines.
Metric: RMSE (cycles) and the NASA asymmetric score (late predictions cost more).

**FD001 (easy — 1 condition, 1 fault):**

| model | RMSE | NASA score |
|---|---|---|
| Ridge (linear) | 21.67 | 1288 |
| Random Forest | 18.28 | 974 |
| HistGradientBoost | 17.91 | 916 |
| XGBoost | 17.89 | 940 |
| MLP | 18.21 | 918 |
| **Ensemble** | 17.92 | 925 |

**FD004 (hard — 6 conditions, 2 faults):** best MLP 29.74 RMSE; ensemble 30.19.

*Reference: strong deep-learning papers reach ~12 RMSE (FD001) / ~20 (FD004).*

**Verdict — mostly STARTUP, not paper.** Classic ML gives a working model fast, but
it's clearly behind sequence models (LSTM/CNN on sensor windows) — so no novelty for a
paper. The *market* is real (industrial predictive maintenance), but it's crowded (C3.ai,
Augury, primes). Feasibility: proven. Next step to be competitive: windowed deep models.

---

## Pilot 2 — Cyber defence / network intrusion detection (NSL-KDD)
Train on KDDTrain+, test on KDDTest+ — the realistic split where the **test set contains
attack types not seen in training** (a genuine distribution shift). That's why honest
accuracy is ~80%, not the inflated ~99% people quote on random splits.

**Binary (attack vs normal):** best XGBoost **0.798 acc / 0.798 macro-F1**; ensemble 0.792.

**5-class:** best HistGB 0.780 acc, but **macro-F1 only ~0.59** — because the rare, novel
classes barely detect:

| class | recall |
|---|---|
| normal | 0.97 |
| DoS | 0.84 |
| Probe | 0.64 |
| **R2L** | **0.07** |
| **U2R** | **0.18** |

**Verdict — WEAK for both.** Startup: crowded (every SIEM/EDR vendor does this) and these
benchmarks are dated/criticised. Paper: saturated. *But* the R2L/U2R collapse is the one
honest, still-open thread — detecting rare/novel attacks is genuinely unsolved. If anything
here became a paper, it'd be a novelty-detection / few-shot angle on those classes, not
another classifier on the whole set.

---

## Pilot 3 — Trauma/shock early-warning (VitalDB) — ready to run
Predict intra-operative **hypotension (MAP < 65 mmHg) 5 minutes ahead** from vital-sign
trends. Patient-level split. Multiple models + ensemble, scored by AUROC/AUPRC.
VitalDB is open (no credentialing) but downloads over the internet — run it on your
machine or Colab (RUNME.md).

**Verdict — the most promising, leans STARTUP (clinical tool) with a paper angle.**
Shock/deterioration prediction ports straight to civilian ER/ambulance, which is the real
market. It's regulated (clinical decision support = medical-device territory), so it's a
slow build — but it's the one with genuine value *and* a possible publication if you find a
novel feature or an under-studied outcome, ideally with a clinician co-author.

---

## Bottom line
- **Feasibility proven** for predictive maintenance and intrusion detection; trauma is ready.
- As **papers**: all three are weak on their own (studied benchmarks). The only real paper
  threads are *rare/novel-attack detection* (Pilot 2) and *a novel clinical outcome* (Pilot 3).
- As **startups**: predictive maintenance and trauma/clinical have real markets but are
  enterprise/regulated (hard solo); intrusion detection is saturated.
- None of these beats Anshin for your stated goal (income/grants, solo, fast).
