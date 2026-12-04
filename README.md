# Geographic spillovers

This pilot screens a research mechanism with synthetic data. Report estimates by scenario and use paired Monte Carlo uncertainty when comparing methods.

## Design

* Spillovers: 12 cells, 36 geos, varying spillover strength, exposure similarity and panel length. Compare local-only, correct network and deliberately relabelled network. Primary: local and total coefficient absolute errors. Correct network is an oracle benchmark. No endogenous targeting or causal experiment in this pilot. Full study needs network uncertainty, real mobility or audience data, and experimental designs.

## Run

```sh
python -m pip install -r requirements.txt
python pilots.py --pilot spillovers --reps 100 --seed 20261204 --out results/spillovers
```

GitHub Actions runs the pilot on branch pushes and exposes a manual rerun with configurable seed and replications. Download the run's artifact to get `raw.csv`, `summary.csv`, `paired.csv` and `config.json`. The latter records the seed and software versions.

The correct-network arm uses the same adjacency matrix that generates exposure. Its results are a benchmark for a correctly measured network. The relabelled network is a deliberately misspecified comparator. The pilot has no experimental assignment, so it cannot quantify bias in a real geo-experiment.
