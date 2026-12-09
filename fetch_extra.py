import requests, json
H = {"User-Agent": "Mozilla/5.0 (academic research)"}
B = "https://www.ons.gov.uk/explore-local-statistics/api/v1/data/"
log = {}
for slug in ["overweight-children-reception", "healthy-weight-children-reception", "obesity-children-reception",
             "obese-children-reception", "obesity-in-children-reception", "underweight-children-reception"]:
    for q in ["csv?time=all", "csv?geo=ltla&time=all"]:
        u = B + slug + "." + q
        try:
            r = requests.get(u, headers=H, timeout=120)
            log[u] = [r.status_code, len(r.content)]
            if r.status_code == 200 and len(r.content) > 1000:
                open(f"data/raw/ons_{slug}_{q.split('?')[1].replace('=','-').replace('&','_')}.csv", "wb").write(r.content)
        except Exception as e:
            log[u] = str(e)
for u in ["https://phw.nhs.wales/app/uploads/sites/2/2026/02/Child-Measurement-Programme-data-tables-2015-16.xlsx",
          "https://phw.nhs.wales/app/uploads/sites/2/2026/02/Child-Measurement-Programme-data-tables-2015-to-2016.xlsx",
          "https://phw.nhs.wales/app/uploads/sites/2/2026/02/Child-Measurement-Programme-data-tables-2019-20.xlsx",
          "https://phw.nhs.wales/app/uploads/sites/2/2026/02/Child-Measurement-Programme-data-tables-2019-to-2020.xlsx"]:
    r = requests.get(u, headers=H, timeout=120); log[u] = [r.status_code, len(r.content)]
    if r.status_code == 200 and r.content[:2] == b"PK":
        open("data/raw/phw_extra_" + u.split("tables-")[1], "wb").write(r.content)
json.dump(log, open("data/fetch_log_extra.json", "w"), indent=1); print(json.dumps(log, indent=1))
