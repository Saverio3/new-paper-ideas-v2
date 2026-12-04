"""Helpers for the pre-registered decision rules (written before the full runs)."""
import numpy as np, pandas as pd


def load(path):
    # keep_default_na=False: the scenario label "null" must not be read as missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def paired(df, a, b, metric, where=None):
    """Mean of (a - b) over matched (scenario, rep) with Monte Carlo SE."""
    d = df if where is None else df.query(where)
    A = d[d.method == a].set_index(["scenario", "rep"])[metric]
    B = d[d.method == b].set_index(["scenario", "rep"])[metric]
    x = (A - B.reindex(A.index)).dropna()
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(max(len(x), 1))), len(x)


def stat(df, method, metric, where=None, how="mean"):
    d = df if where is None else df.query(where)
    v = d.loc[d.method == method, metric].dropna()
    return float(getattr(v, how)()) if len(v) else np.nan


def rule(name, ok, detail):
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {name}: {detail}")
    return bool(ok)


def table(df, keys, metrics, how="mean"):
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 50):
        for m in metrics:
            if m not in df: continue
            print(f"\n--- {m} ({how}) ---")
            print(df.pivot_table(index=keys, columns="method", values=m, aggfunc=how).round(2).to_string())
