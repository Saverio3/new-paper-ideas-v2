# Allocation under uncertainty

This pilot screens a research mechanism with synthetic data. Report estimates by scenario and use paired Monte Carlo uncertainty when comparing methods.

## Design

* Optimizer: 12 cells, 5/30/100 units, two coefficient noise and heterogeneity levels. Compare equal allocation, plug-in, empirical normal shrinkage (known noise variance) and oracle. Fixed total budget, bounds 0.5–1.5 times equal allocation; known Hill curve. Primary: regret and forecast gain optimism per unit. Full study needs estimated covariance, unknown curves, correlated errors and robust decision rules.

## Run

```sh
python -m pip install -r requirements.txt
python pilots.py --pilot optimizer --reps 100 --seed 20261204 --out results/optimizer
```

GitHub Actions runs the pilot on branch pushes and exposes a manual rerun with configurable seed and replications. Download the run's artifact to get `raw.csv`, `summary.csv`, `paired.csv` and `config.json`. The latter records the seed and software versions.
