"""Download NHANES 2017-March 2020 pre-pandemic (P) and August 2021-August 2023 (L)
files for the GLP-1 nutrition study, plus USDA FPED day-1/day-2 totals.
Missing components (not every file exists in every cycle) are logged, not fatal.

Output: data/nhanes/<FILE>.parquet, data/fetch_log.json. Nothing is analysed here.
"""
import io, json, os, subprocess, zipfile, datetime as dt, glob, shutil
import pandas as pd
import requests

CYCLES = {"P": ("2017-2020", "2017"), "L": ("2021-2023", "2021"), "F": ("2009-2010", "2009"),
          "G": ("2011-2012", "2011"), "H": ("2013-2014", "2013"), "I": ("2015-2016", "2015")}
# L (2021-23) has no drug names (not collected); F-I added so GLP-1 users can be pooled 2009-2020
COMPONENTS = ["DEMO", "RXQ_RX", "DR1TOT", "DR2TOT", "DR1IFF", "DR2IFF", "DRXFCD", "BMX", "SMQ", "ALQ", "PAQ",
              "DIQ", "BPQ", "MCQ", "DPQ", "HIQ", "INQ", "WHQ", "DBQ", "GHB", "DSQTOT", "DS1TOT", "DS2TOT",
              "FSQ", "HUQ", "BIOPRO", "INS", "GLU", "TCHOL", "HDL", "ALB_CR", "CBC", "FERTIN", "VID"]
FPED = {"P": "1720", "L": "2123", "F": "0910", "G": "1112", "H": "1314", "I": "1516"}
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
        cands = [FPED_BASE + stem + ext for ext in (".exe", ".EXE", ".zip")]
        cands += [FPED_BASE.replace("/apps/", "/apps/fped/") + stem + ext for ext in (".exe", ".zip")]
        cands += [FPED_BASE + f"{FPED[suf]}/" + stem + ext for ext in (".exe", ".zip")]
        u, b = get(cands)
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
    # per-100 g FPED table (fallback for building food-group totals from the individual foods file)
    for nm in (f"FPED_{FPED[suf]}.xls", f"FPED_{FPED[suf]}.xlsx"):
        u, b = get([FPED_BASE + nm])
        if b is not None:
            open(f"data/nhanes/{nm}", "wb").write(b); log["files"][nm] = {"url": u}; print("got", nm); break

json.dump(log, open(f"data/fetch_log_{''.join(ONLY)}.json", "w"), indent=1)
print("failed:", log["failed"])
