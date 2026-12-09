# Paper: Low-data paediatric chest X-ray via adult-model transfer

**One-line idea:** when you have very few child chest X-rays, does a model built on *adult* chest X-rays beat a general image model?

## Key result (strongest, cleanest of the batch)
5,232 child X-rays (pneumonia vs normal), test set 624. AUC: 0.5 = coin flip.

| Child X-rays / class | General image model | Adult chest X-ray model | Gain |
|---|---|---|---|
| 5 | 0.835 | **0.920** | +0.085 |
| 25 | 0.883 | 0.931 | +0.048 |
| 100 | 0.917 | 0.950 | +0.033 |
| all 5,232 | 0.953 | 0.964 | +0.011 |

Adult model, zero child training: 0.583. → With ~10 child X-rays, an adult-X-ray model ≈ a general model trained on ~200.

## Secondary: "what changed since last scan" (change.py) — negative
NIH repeat X-rays, 18,414 before/after pairs. Adding the previous scan did **not** help (0.640 today-only vs 0.621 with prior). Labels are text-mined/noisy; a proper test needs radiologist-labelled change data (MIMIC, credentialed).

## Honest publication read
The transfer-learning result is clean and real but novelty is only medium (transfer learning is known). Realistic home: a mid-tier medical-imaging / informatics journal, ideally **with a paediatric radiologist co-author**.

## Data
Public paediatric pneumonia chest X-ray dataset (Kermany et al. / "chest-xray-pneumonia"); NIH ChestX-ray14 for the change experiment. Raw images not committed — see `code/*.py` fetchers.

## Provenance
From `Saverio3/agent-context` (branch `archive-2026-11-06`): `pilots/imaging/{kids,change}.py`, `results/imaging/{KIDS,CHANGE}.md`.

## v2 — external validation (next step to make it publishable)
`code/xray_pilot_v2.py` extends the pilot with the missing ingredient for a paper:
cross-dataset **external validation** (Kermany ↔ VinDr-PCXR), bootstrap 95% CIs,
and a significance test on the adult-vs-ImageNet gap. See `code/RUNME.md` for how
to get the data (Kaggle key for Kermany; PhysioNet credentialing for VinDr-PCXR)
and run it on a free GPU. Not runnable in Claude's sandbox (gated data + GPU).
