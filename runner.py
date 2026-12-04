"""Chunked Monte Carlo runner shared by all pilots.
Seeds: every (scenario, replication) uses SeedSequence([seed, scenario, rep]), so results
are identical however the work is split into chunks."""
import argparse, itertools, json, platform, time
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn


def grid(spec):
    return [dict(zip(spec, v)) for v in itertools.product(*spec.values())]


def run_chunk(name, fn, spec, reps, seed, out, chunk, nchunks):
    G = grid(spec); tasks = [(i, rep) for i in range(len(G)) for rep in range(reps)]
    rows = []; t0 = time.time()
    for i, rep in tasks[chunk::nchunks]:
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, rep]))
        res = fn(rng, **G[i])
        for method, metrics in res.items():
            vals = np.array([v for v in metrics.values() if isinstance(v, (int, float, np.floating, np.integer))], float)
            assert not np.isinf(vals).any(), (name, G[i], method, metrics)
            rows.append(dict(pilot=name, scenario=i, rep=rep, method=method, **G[i], **metrics))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"raw_chunk{chunk:03d}.csv", index=False)
    print(name, "chunk", chunk, "tasks", len(tasks[chunk::nchunks]), "rows", len(rows), "sec", round(time.time() - t0, 1))


def combine(name, spec, reference, src, out, reps, seed):
    df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in sorted(Path(src).glob("raw_chunk*.csv"))], ignore_index=True)
    df = df.sort_values(["scenario", "rep", "method"]).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "raw.csv", index=False)
    num = pd.api.types.is_numeric_dtype
    keys = list(spec) + [c for c in df.columns if not num(df[c]) and c not in ("pilot", "method")]
    metrics = [c for c in df.columns if c not in ["pilot", "scenario", "rep", "method", *keys] and num(df[c])]
    agg = df.groupby(["scenario", *keys, "method"], dropna=False)[metrics].agg(["mean", "std", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]; agg = agg.reset_index()
    for m in metrics:
        agg[f"{m}_mcse"] = agg[f"{m}_std"] / np.sqrt(agg[f"{m}_count"].clip(lower=1))
    agg.to_csv(out / "summary.csv", index=False)
    con = []
    base = df[df.method == reference].set_index(["scenario", "rep"])
    for meth, g in df[df.method != reference].groupby("method"):
        g = g.set_index(["scenario", "rep"])
        for m in metrics:
            dd = (g[m] - base[m].reindex(g.index)).dropna()
            if len(dd) == 0: continue
            for sc, s in dd.groupby(level=0):
                if len(s) < 2: continue
                con.append(dict(scenario=sc, method=meth, reference=reference, metric=m,
                                mean_difference=s.mean(), mcse=s.std(ddof=1) / np.sqrt(len(s)), n=len(s)))
    pd.DataFrame(con).to_csv(out / "paired.csv", index=False)
    (out / "config.json").write_text(json.dumps(dict(
        pilot=name, reps=reps, seed=seed, scenarios=spec, reference=reference, rows=len(df),
        expected_rows_per_method=len(grid(spec)) * reps, python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__), indent=2))
    print(name, "combined rows", len(df))


def main(name, fn, spec, reference):
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200); p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/chunks"))
    p.add_argument("--combine", type=Path, default=None, help="combine chunk CSVs in --out into this folder")
    p.add_argument("--only", type=str, default=None, help="comma list scenario indices (smoke tests)")
    a = p.parse_args()
    if a.only:
        idx = [int(x) for x in a.only.split(",")]; full = grid(spec)
        def fn2(rng, **kw): return fn(rng, **kw)
        sub = {k: sorted({full[i][k] for i in idx}, key=lambda v: list(spec[k]).index(v)) for k in spec}
        spec = sub
    if a.combine:
        combine(name, spec, reference, a.out, a.combine, a.reps, a.seed)
    else:
        run_chunk(name, fn, spec, a.reps, a.seed, a.out, a.chunk, a.nchunks)
