"""Pull weekly Google Trends series for the pre-registered brand list.

One request per (term, geo) so every series has its own 0-100 scale; the scale is
a multiplicative constant that the log-scale design absorbs with a series fixed
effect. Each series is pulled PULLS times (Google samples searches, so repeated
pulls differ); the analysis averages pulls.

Usage: python fetch_trends.py --geo GB   -> data/trends/GB.csv
"""
import argparse, json, os, random, time, datetime as dt
import pandas as pd
from terms import TERMS, GEOS, TIMEFRAME

ap = argparse.ArgumentParser()
ap.add_argument("--geo", required=True)
ap.add_argument("--pulls", type=int, default=2)
a = ap.parse_args()

from pytrends.request import TrendReq

os.makedirs("data/trends", exist_ok=True)
out = f"data/trends/{a.geo}.csv"
done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["term", "date", "value", "pull", "geo"])
rows, failures = [done], []
py = TrendReq(hl="en-GB", tz=0, timeout=(10, 30), retries=2, backoff_factor=2)

for pull in range(a.pulls):
    for term in TERMS:
        if ((done["term"] == term) & (done["pull"] == pull)).any():
            continue
        ok = False
        for attempt in range(6):
            try:
                py.build_payload([term], timeframe=TIMEFRAME, geo=a.geo)
                d = py.interest_over_time()
                if d is None or d.empty:
                    d = pd.DataFrame({"date": [], "value": []})
                else:
                    d = d.reset_index().rename(columns={term: "value"})[["date", "value"]]
                d["term"], d["pull"], d["geo"] = term, pull, a.geo
                rows.append(d)
                ok = True
                break
            except Exception as e:  # 429 etc.
                wait = 30 * (2 ** attempt) + random.uniform(0, 20)
                print(f"{a.geo} {term} pull{pull} attempt{attempt}: {type(e).__name__} {e}; sleep {wait:.0f}", flush=True)
                time.sleep(wait)
                py = TrendReq(hl="en-GB", tz=0, timeout=(10, 30))
        if not ok:
            failures.append((term, pull))
        pd.concat(rows, ignore_index=True).to_csv(out, index=False)
        print(a.geo, pull, term, "ok" if ok else "FAILED", flush=True)
        time.sleep(random.uniform(8, 16))

json.dump({"geo": a.geo, "finished_utc": dt.datetime.utcnow().isoformat(), "failures": failures},
          open(f"data/trends/{a.geo}_log.json", "w"))
