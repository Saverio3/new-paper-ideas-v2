"""Download the public NHANES 2013-2014 (H), 2015-2016 (I) and 2017-March 2020
pre-pandemic (P) files needed for the diet-infertility multiverse, plus the
USDA Food Patterns Equivalents Database (FPED) day-1/day-2 totals.

Output: data/nhanes/<FILE>.parquet, data/fetch_log.json. Nothing is analysed here.
"""
import io, json, os, subprocess, zipfile, datetime as dt, glob, shutil
import pandas as pd
import requests

CYCLES = {"H": ("2013-2014", "2013"), "I": ("2015-2016", "2015"), "P": ("2017-2020", "2017"),
          "J": ("2017-2018", "2017")}  # J added for exact replication of 2013-2018 papers
COMPONENTS = ["DEMO", "RHQ", "DR1TOT", "DR2TOT", "DR1IFF", "DR2IFF", "DRXFCD", "BMX", "SMQ",
              "ALQ", "PAQ", "DIQ", "BPQ", "MCQ", "DPQ", "COT", "OCQ", "SLQ", "HIQ", "DS1TOT", "DS2TOT"]
FPED = {"H": "1314", "I": "1516", "P": "1720", "J": "1718"}
FPED_BASE = "https://www.ars.usda.gov/ARSUserFiles/80400530/apps/"
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}
os.makedirs("data/nhanes", exist_ok=True)
log = {"downloaded_utc": dt.datetime.utcnow().isoformat(), "files": {}, "failed": []}


def nhanes_urls(comp, suf):
    years, start = CYCLES[suf]
    name = f"P_{comp}" if suf == "P" else f"{comp}_{suf}"
    return name, [
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start}/DataFiles/{name}.xpt",
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start}/DataFiles/{name}.XPT",
        f"https://wwwn.cdc.gov/Nchs/Nhanes/{years}/{name}.XPT",
    ]


def get(urls):
    for u in urls:
        try:
            r = requests.get(u, headers=UA, timeout=300)
            if r.status_code == 200 and len(r.content) > 1000 and not r.content[:15].lower().startswith(b"<!doctype"):
                return u, r.content
        except Exception as e:  # noqa
            print("err", u, e)
    return None, None


import sys
ONLY = sys.argv[1:] or list(CYCLES)
for suf in ONLY:
    for comp in COMPONENTS:
        name, urls = nhanes_urls(comp, suf)
        u, b = get(urls)
        if b is None:
            log["failed"].append(name); print("FAILED", name, flush=True); continue
        df = pd.read_sas(io.BytesIO(b), format="xport", encoding="latin-1")
        df.to_parquet(f"data/nhanes/{name}.parquet", compression="zstd", index=False)
        log["files"][name] = {"url": u, "rows": len(df), "cols": len(df.columns)}
        print(name, df.shape, flush=True)

    for day in ("DR1TOT", "DR2TOT"):
        stem = f"FPED_{day}_{FPED[suf]}_sas"
        u, b = get([FPED_BASE + stem + ext for ext in (".exe", ".EXE")])
        if b is None:
            log["failed"].append(stem); print("FAILED", stem, flush=True); continue
        tmp = f"/tmp/{stem}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        open(tmp + "/f.exe", "wb").write(b)
        try:
            zipfile.ZipFile(tmp + "/f.exe").extractall(tmp)
        except Exception:
            subprocess.run(["7z", "x", "-y", f"-o{tmp}", tmp + "/f.exe"], check=False, capture_output=True)
        sas = glob.glob(tmp + "/**/*.sas7bdat", recursive=True)
        if not sas:
            log["failed"].append(stem + " (extract)"); print("EXTRACT FAILED", stem); continue
        df = pd.read_sas(sas[0], format="sas7bdat", encoding="latin-1")
        out = f"FPED_{day}_{suf}"
        df.to_parquet(f"data/nhanes/{out}.parquet", compression="zstd", index=False)
        log["files"][out] = {"url": u, "rows": len(df), "cols": len(df.columns)}
        print(out, df.shape, flush=True)

json.dump(log, open(f"data/fetch_log_{''.join(ONLY)}.json", "w"), indent=1)
print("failed:", log["failed"])
