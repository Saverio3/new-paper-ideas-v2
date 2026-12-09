"""Download the Open Food Facts CSV export and keep the products needed for the
HFSS bunching study: everything tagged as sold in the UK, plus control products
sold in comparable European markets (FR, DE, ES, IT, BE, NL, IE).

Output: data/off_products_part*.parquet (one row per product, nutrient + metadata cols)
        data/off_fetch_log.json      (download date, row counts, column list)
The export is a moving target; the download timestamp is recorded so the
snapshot can be cited. Nothing is analysed here.
"""
import csv, gzip, io, json, sys, time, datetime as dt
import pandas as pd
import requests

URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
TARGET = {
    "en:united-kingdom": "uk", "en:france": "fr", "en:germany": "de", "en:spain": "es",
    "en:italy": "it", "en:belgium": "be", "en:netherlands": "nl", "en:ireland": "ie",
}
WANT = [
    "code", "product_name", "brands", "brands_tags", "categories_tags", "main_category",
    "food_groups_tags", "pnns_groups_1", "pnns_groups_2", "countries_tags", "stores",
    "created_t", "last_modified_t", "unique_scans_n", "completeness", "states_tags",
    "data_quality_errors_tags", "nutrition_data_per", "quantity", "serving_size",
    "nutriscore_score", "nutriscore_grade", "nutrition-score-fr_100g", "nutrition-score-uk_100g",
    "nova_group", "energy-kj_100g", "energy-kcal_100g", "energy_100g", "fat_100g",
    "saturated-fat_100g", "sugars_100g", "added-sugars_100g", "salt_100g", "sodium_100g",
    "fiber_100g", "proteins_100g", "carbohydrates_100g", "fruits-vegetables-nuts_100g",
    "fruits-vegetables-nuts-dried_100g", "fruits-vegetables-nuts-estimate_100g",
    "fruits-vegetables-nuts-estimate-from-ingredients_100g",
    "fruits-vegetables-legumes-estimate-from-ingredients_100g",
]


def main():
    t0 = time.time()
    path = "/tmp/off.csv.gz"
    # OFF asks bulk users to identify themselves; plain python-requests gets 403
    hdr = {"User-Agent": "HFSS-bunching-research/1.0 (academic; github.com/Saverio3)"}
    for url in (URL, URL.replace("static.openfoodfacts.org", "world.openfoodfacts.org")):
        try:
            with requests.get(url, stream=True, timeout=600, headers=hdr) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            break
        except Exception as e:
            print("download failed", url, e, flush=True)
    else:
        import subprocess
        subprocess.run(["curl", "-L", "-A", hdr["User-Agent"], "-o", path, URL], check=True)
    print("downloaded", round(time.time() - t0), "s", flush=True)
    csv.field_size_limit(sys.maxsize)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    cols = [c for c in WANT if c in header]
    missing = [c for c in WANT if c not in header]
    print("missing columns:", missing, flush=True)
    keep, n_total = [], 0
    reader = pd.read_csv(path, sep="\t", usecols=cols, dtype=str, chunksize=200_000,
                         quoting=csv.QUOTE_NONE, on_bad_lines="skip", encoding="utf-8",
                         encoding_errors="replace", low_memory=True)
    for ch in reader:
        n_total += len(ch)
        ct = ch["countries_tags"].fillna("")
        mask = pd.Series(False, index=ch.index)
        for tag in TARGET:
            mask |= ct.str.contains(tag, regex=False)
        ch = ch[mask & ch["energy_100g"].notna()]
        keep.append(ch)
        print(n_total, sum(len(k) for k in keep), flush=True)
    df = pd.concat(keep, ignore_index=True)
    for tag, short in TARGET.items():
        df["in_" + short] = df["countries_tags"].fillna("").str.contains(tag, regex=False)
    num = [c for c in cols if c.endswith("_100g") or c in
           ("created_t", "last_modified_t", "unique_scans_n", "completeness", "nutriscore_score", "nova_group")]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates("code")
    # GitHub refuses files over 100 MB, so write parts of 250k rows
    for i, s0 in enumerate(range(0, len(df), 250_000)):
        df.iloc[s0:s0 + 250_000].to_parquet(f"data/off_products_part{i}.parquet",
                                            compression="zstd", index=False)
    log = {"url": URL, "downloaded_utc": dt.datetime.utcnow().isoformat(), "rows_scanned": n_total,
           "rows_kept": len(df), "columns": cols, "missing_columns": missing,
           "by_country": {s: int(df["in_" + s].sum()) for s in TARGET.values()}}
    json.dump(log, open("data/off_fetch_log.json", "w"), indent=1)
    print(log)


if __name__ == "__main__":
    main()
