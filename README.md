# Geographic spend imputation

This pilot screens a research mechanism with synthetic data. Report estimates by scenario and use paired Monte Carlo uncertainty when comparing methods.

## Design

* Imputation: 12 cells, 36 geos, three levels of time-varying allocation weights, two panel lengths and two heterogeneity levels. Compare true geo exposure, fixed population shares preserving national totals, and national estimates. Primary: absolute contribution error, coefficient RMSE and allocation regret. Known Hill shape, no adstock, no separate population/outcome scale and simplified future allocation. A full study needs uncertainty-aware imputation, richer measurement-error and endogeneity designs, and appropriate national decision benchmarks. National allocation is equal by construction, not a fitted geo decision.

## Run

```sh
python -m pip install -r requirements.txt
python pilots.py --pilot imputation --reps 100 --seed 20261204 --out results/imputation
```

GitHub Actions runs the pilot on branch pushes and exposes a manual rerun with configurable seed and replications. Download the run's artifact to get `raw.csv`, `summary.csv`, `paired.csv` and `config.json`. The latter records the seed and software versions.

## Public-data audit

`public_data.py` requests public Figshare API metadata for Anderson (2024), *Multi-Region Marketing Mix Modeling (MMM) Dataset for Several eCommerce Brands*, version 2, DOI 10.6084/m9.figshare.25314841.v2. It downloads supported files under the size limit, records SHA-256, audits fields and attempts a chronological fixed historical-share spend reconstruction within brands, only when schema and sufficient complete overlapping weeks are detected. Review the data dictionary, currency and channel units before interpreting results. This is a descriptive audit, not a causal ROI benchmark. The actual online file could not be accessed in the development environment, so this job remains untested on the live source. No automatic fallback silently substitutes synthetic data for real data. Meridian examples are a potential further synthetic benchmark, not real market observations.

Run `python public_data.py` or use the separate audit job in Actions. This job is independent of the simulation.
