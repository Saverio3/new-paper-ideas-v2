# Spatial regularisation

This pilot screens a research mechanism with synthetic data. Report estimates by scenario and use paired Monte Carlo uncertainty when comparing methods.

## Design

* Spatial: 36 geos on a grid; 16 cells, four coefficient geometries, two panel lengths and noise levels. Compare independent estimates, complete pooling, exchangeable ridge and spatial ridge, with fixed penalties. Primary: coefficient RMSE and constrained allocation regret (% of oracle media response). Correct Hill transformation supplied. A full study needs tuning on independent data, correlated errors, irregular real networks and interval coverage.

## Run

```sh
python -m pip install -r requirements.txt
python pilots.py --pilot spatial --reps 100 --seed 20261204 --out results/spatial
```

GitHub Actions runs the pilot on branch pushes and exposes a manual rerun with configurable seed and replications. Download the run's artifact to get `raw.csv`, `summary.csv`, `paired.csv` and `config.json`. The latter records the seed and software versions.
