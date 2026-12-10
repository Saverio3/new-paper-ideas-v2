"""
NDNS second-day study: ethnic group for Table 2 (JAND requires race/ethnicity reporting).

Uses exactly the same analysed adults as the main run (ndns_second_day.load_block).
Finds every column in the individual files whose name contains "eth" and tabulates it.
Writes ONLY aggregate counts and weighted percentages to ./ndns_results_ethnicity/.
Cells with fewer than 10 people are shown as "<10" (disclosure control).

Usage:
    python ndns_ethnicity.py "C:\\path\\to\\UKDA-6533-tab"
"""
import os, json
import numpy as np
import pandas as pd
import ndns_second_day as V1

OUT = "ndns_results_ethnicity"
os.makedirs(OUT, exist_ok=True)
MIN_CELL = 10


def eth_columns(fname):
    hdr = list(pd.read_csv(os.path.join(V1.TAB, fname), sep="\t", nrows=0, encoding="latin-1").columns)
    return [h for h in hdr if "eth" in h.lower()]


def table(I, col):
    v = I[col]
    rows = []
    for code in sorted(v.dropna().unique(), key=lambda x: str(x)):
        m = (v == code).values
        n = int(m.sum())
        rows.append({"code": str(code), "n": n if n >= MIN_CELL else "<10",
                     "weighted_pct": round(100 * I.w[m].sum() / I.w.sum(), 1) if n >= MIN_CELL else "suppressed"})
    miss = v.isna().values
    rows.append({"code": "missing", "n": int(miss.sum()) if miss.sum() >= MIN_CELL or miss.sum() == 0 else "<10",
                 "weighted_pct": round(100 * I.w[miss].sum() / I.w.sum(), 1) if miss.sum() >= MIN_CELL else
                 (0.0 if miss.sum() == 0 else "suppressed")})
    return rows


def main():
    V1.log(f"NDNS ethnicity for Table 2 | TAB: {V1.TAB}")
    res = {}
    for B in [V1.RECALL, V1.DIARY]:
        V1.log(f"\n=== {B['label']}")
        I, Arr, DOW, flow = V1.load_block(B)
        parts = []
        cols_seen = {}
        for P in B["parts"]:
            ec = eth_columns(P["indiv"])
            cols_seen[P["wave"]] = ec
            d = V1.rd(P["indiv"], ["seriali"] + ec)
            d["id"] = V1.sid(d["seriali"])
            parts.append(d.drop(columns="seriali"))
        V1.log(f"  ethnicity columns found per wave: {cols_seen}")
        E = pd.concat(parts, ignore_index=True).drop_duplicates("id")
        J = I[["id", "w"]].merge(E, on="id", how="left")
        J["w"] = J.w / J.w.mean()
        out = {"n_analysed": int(len(J)), "columns_found_per_wave": cols_seen, "tables": {}}
        common = [c for c in J.columns if c not in ("id", "w")]
        for c in common:
            out["tables"][c] = table(J, c)
            V1.log(f"\n  {c}:")
            for r in out["tables"][c]:
                V1.log(f"    code {r['code']:>8}: n={r['n']}, weighted {r['weighted_pct']}%")
        res[B["name"]] = out
    json.dump(res, open(f"{OUT}/ethnicity_summary.json", "w"), indent=1, default=str)
    V1.log(f"\nDone. Results in {os.path.abspath(OUT)} (aggregate only, safe to share).")


if __name__ == "__main__":
    main()
