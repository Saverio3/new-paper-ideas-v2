# How to run the three pilots

```bash
pip install scikit-learn xgboost pandas numpy vitaldb
```

## Pilot 1 — C-MAPSS predictive maintenance (runs anywhere)
Get the data (any mirror), then:
```bash
# data: CMAPSSData/ with train_FD00X.txt, test_FD00X.txt, RUL_FD00X.txt
python pilot1_cmapss_rul.py
```
Already run here — see RESULTS.md. (Edit the `DATA` path at the top if your folder differs.)

## Pilot 2 — NSL-KDD intrusion detection (runs anywhere)
```bash
# data: nslkdd/KDDTrain+.txt and nslkdd/KDDTest+.txt
python pilot2_nslkdd_ids.py
```
Already run here — see RESULTS.md.

## Pilot 3 — VitalDB trauma/shock (needs internet; NOT runnable in Claude's sandbox)
VitalDB is **open — no PhysioNet credentialing**. The `vitaldb` package downloads cases
directly. Run on your laptop or a free Google Colab:
```bash
python pilot3_vitaldb_shock.py --n_cases 400
```
- First run downloads ~400 surgical cases' vital tracks (a few minutes).
- Start with `--n_cases 100` to smoke-test, then scale to 1000+ for a solid result.
- Output: AUROC / AUPRC per model + ensemble, for predicting hypotension 5 min ahead.
- To push higher than the trend-only baseline, add arterial-waveform features (the
  published hypotension-prediction work uses the raw ART waveform, reaching ~0.90+ AUROC).

### If you want me to run Pilot 3 for you in-sandbox
Stage the data to somewhere this environment can reach (a GitHub repo, or a connected
cloud bucket). Easiest: run `pilot3_vitaldb_shock.py` locally once with a `--save`
step to dump the built feature table to CSV, push that CSV to GitHub, and I'll train/compare
on it here.
