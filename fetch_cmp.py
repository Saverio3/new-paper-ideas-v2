"""Reception-age (4-5 y) BMI data.
England: OHID Fingertips API, local-authority annual NCMP indicators.
Wales: Public Health Wales CMP data-table workbooks (one per year, links scraped from
the PHW pages) and the StatsWales local-authority dataset; plus ONS Explore Local
Statistics downloads (England and Wales LAs) as a cross-check. -> data/raw/*"""
import json, os, re, requests
os.makedirs("data/raw", exist_ok=True)
H = {"User-Agent": "Mozilla/5.0 (academic research; github.com/Saverio3)"}
log = {}


def save(url, name):
    try:
        r = requests.get(url, headers=H, timeout=180)
        log[name] = [url, r.status_code, len(r.content)]
        if r.status_code == 200 and len(r.content) > 500:
            open(f"data/raw/{name}", "wb").write(r.content)
            return r
    except Exception as e:
        log[name] = [url, str(e)]
    return None


# England, Fingertips: reception obesity, overweight incl. obesity, healthy weight, severe obesity
FT = "https://fingertips.phe.org.uk/api/all_data/csv/by_indicator_id?indicator_ids="
for ind in [20601, 20602, 90316, 90319, 92026, 93102, 93103, 93104, 93105, 93106, 93107]:
    save(FT + str(ind), f"fingertips_{ind}.csv")
r = save("https://fingertips.phe.org.uk/api/indicator_metadata/csv/by_profile_id?profile_id=95", "fingertips_meta_95.csv")

# Wales, PHW data tables per year
years = ["2012-to-2013", "2013-to-2014", "2014-to-2015", "2015-to-2016", "2016-to-2017", "2017-to-2018",
         "2018-to-2019", "2019-to-2020", "2020-to-2021", "2021-to-2022", "2022-to-2023", "2023-to-2024",
         "2024-to-2025"]
for y in years:
    for base in ["https://phw.nhs.wales/data/child-measurement-programme-data-tables-",
                 "https://phw.nhs.wales/services-and-teams/child-measurement-programme/cmp-" + y.replace("-to-", "-")[:4] + "-" + y[-2:] + "/"]:
        try:
            page = requests.get(base + (y + "/" if "data-tables" in base else ""), headers=H, timeout=60)
            links = set(re.findall(r'href="([^"]+\.(?:xlsx|xls|csv|ods))"', page.text, re.I))
            log[f"page_{y}"] = [page.url, page.status_code, sorted(links)]
            for i, l in enumerate(sorted(links)):
                if l.startswith("/"):
                    l = "https://phw.nhs.wales" + l
                save(l, f"phw_{y}_{i}{os.path.splitext(l.split('?')[0])[1]}")
        except Exception as e:
            log[f"page_{y}"] = str(e)

# StatsWales LA dataset (new site) and ONS explore local statistics
for u, n in [("https://stats.gov.wales/en-GB/4da5ddfb-f57c-42f3-954c-4dd31353f598", "statswales_page.html"),
             ("https://ons.gov.uk/explore-local-statistics/indicators/overweight-children-reception", "ons_overweight_page.html"),
             ("https://ons.gov.uk/explore-local-statistics/indicators/healthy-weight-children-reception", "ons_healthy_page.html")]:
    r = save(u, n)
    if r is not None:
        links = set(re.findall(r'href="([^"]+(?:download|\.csv|\.xlsx)[^"]*)"', r.text, re.I))
        log[n + "_links"] = sorted(links)
        for i, l in enumerate(sorted(links)[:12]):
            if l.startswith("/"):
                l = ("https://stats.gov.wales" if "statswales" in n else "https://www.ons.gov.uk") + l
            save(l.replace("&amp;", "&"), f"{n.split('_page')[0]}_{i}.dat")
json.dump(log, open("data/fetch_log.json", "w"), indent=1)
print(json.dumps(log, indent=1)[:6000])
