"""Calibration of regional media-share variation from the public 26-region sample media
dataset (Kaggle 'Sample Media Spend Data', also in the frequency-trap replication repo).
Reports, per channel, the sd of log deviations of each region's weekly share from its average
share, the cross-region correlation of log activity, and the dispersion of region sizes."""
import sys; from pathlib import Path
import numpy as np, pandas as pd
d = pd.read_csv(Path(__file__).resolve().parent / "data" / "sample_media_spend_geo.csv")
d["w"] = pd.to_datetime(d.Calendar_Week, format="%m/%d/%Y")
for c in ["Paid_Views", "Google_Impressions", "Facebook_Impressions", "Affiliate_Impressions", "Email_Impressions", "Sales"]:
    p = d.pivot_table(index="w", columns="Division", values=c).fillna(0)
    sh = p.div(p.sum(axis=1), axis=0); avg = sh.mean()
    dev = np.log((sh + 1e-9) / avg).replace([np.inf, -np.inf], np.nan)
    lc = np.log(p + 1); r = lc.sub(lc.mean()).corr().values; off = r[np.triu_indices(r.shape[0], 1)]
    print(f"{c:22s} weeks={len(p)} regions={p.shape[1]} sd(log share dev)={np.nanstd(dev.values):.2f} "
          f"median|dev|={np.nanmedian(np.abs(dev.values)):.2f} cross-region corr={off.mean():.2f} size CV={avg.std()/avg.mean():.2f}")
