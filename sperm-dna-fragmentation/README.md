# Paper: Do sperm swim-paths predict DNA fragmentation?

**One-line idea:** from video tracks of swimming sperm, can movement features predict sperm **DNA fragmentation (DFI)** — a signal no one has linked before?

## Key result (novel but underpowered)
VISEM-Tracking: 20 men, 920 sperm tracked ≥1s, vs each man's lab tests.

| Lab result | Best path feature | Correlation | p (adj, 8 tries) | Leave-one-man-out |
|---|---|---|---|---|
| Progressive motility (sanity) | share fast & straight | +0.64 | 0.03 | +0.45 |
| Immotile (sanity) | share barely moving | +0.72 | 0.01 | +0.41 |
| **DNA fragmentation (new)** | median speed | **-0.48** | 0.29 | -0.19 |
| Normal shape | median speed | +0.40 | 0.72 | fails |

The tracks are good (they recover the lab's motility). The new signal — slower swimmers carry more DNA damage — is a **hint, not significant at n=20**.

## Honest publication read
Novelty is high (no prior swim-path→DFI link found); evidence is the weakest of the batch. Not publishable at n=20. Needs ~85–100+ men. Path to more data: VISEM (original, ~85 participants) has videos + DFI but no tracking — run the CASA/YOLO tracker on it yourself; beyond that needs an IVF-clinic collaboration (ethics/IRB + clinician co-author).

## Data
- Current: **VISEM-Tracking** — free, Zenodo record 7293726 (~6.3 GB), 20 videos + expert sperm characteristics. See `code/fetch_visem*.py`.
- `results/video_features*.csv` = extracted per-video kinematic features.

## Provenance
From `Saverio3/agent-context` (branch `archive-2026-11-06`): `pilots/sperm/*.py`, `results/sperm/*`.
