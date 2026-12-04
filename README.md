# Prediction and counterfactual lift

This pilot screens a research mechanism with synthetic data. Report estimates by scenario and use paired Monte Carlo uncertainty when comparing methods.

## Design

* Machine learning: 8 cells, observed demand driver, varying confounding, noise and spend interventions. Chronological training/test split. Compare raw ridge, ridge supplied the true Hill form (favourable reference), random forest and histogram boosting. Primary: test prediction RMSE and counterfactual lift RMSE. The demand driver is observed; no causal claim under unobserved confounding. Full study needs unknown response shapes, adaptive tuning, time dependence, multiple channels and intervention validation.

## Run

```sh
python -m pip install -r requirements.txt
python pilots.py --pilot machine-learning --reps 100 --seed 20261204 --out results/machine-learning
```

GitHub Actions runs the pilot on branch pushes and exposes a manual rerun with configurable seed and replications. Download the run's artifact to get `raw.csv`, `summary.csv`, `paired.csv` and `config.json`. The latter records the seed and software versions.
