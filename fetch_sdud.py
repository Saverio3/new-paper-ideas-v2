"""Medicaid State Drug Utilization Data (SDUD), 2019-2025: keep GLP-1 products and
total prescriptions per state-quarter (denominator). -> data/sdud_glp1.csv,
data/sdud_totals.csv, data/fetch_log.json"""
import io, json, datetime as dt
import pandas as pd, requests

B = "https://download.medicaid.gov/data/"
CANDS = {
    2019: ["StateDrugUtilizationData-2019.csv", "sdud2019_updatedJuly2026.csv"],
    2020: ["sdud2020_updatedJuly2026.csv", "StateDrugUtilizationData-2020.csv"],
    2021: ["sdud2021_updatedJuly2026.csv", "StateDrugUtilizationData2021.csv", "StateDrugUtilizationData-2021.csv"],
    2022: ["sdud2022_updatedJuly2026.csv", "StateDrugUtilizationData2022.csv"],
    2023: ["sdud2023_updatedJuly2026.csv", "StateDrugUtilizationData2023.csv"],
    2024: ["sdud2024_updatedJuly2026.csv"],
    2025: ["sdud2025_updatedjuly2026.csv", "sdud-2025-updated-dec2025.csv"],
}
GLP1 = ["OZEMPIC", "WEGOVY", "RYBELSUS", "MOUNJARO", "ZEPBOUND", "SAXENDA", "VICTOZA", "TRULICITY",
        "BYDUREON", "BYETTA", "ADLYXIN", "SOLIQUA", "XULTOPHY", "TANZEUM", "LIRAGLUTIDE", "EXENATIDE"]
OBESITY_LABELED = ["WEGOVY", "ZEPBOUND", "SAXENDA"]
log, g_rows, t_rows = {"downloaded_utc": dt.datetime.utcnow().isoformat(), "files": {}, "failed": []}, [], []
for y, names in CANDS.items():
    ok = False
    for nm in names:
        try:
            r = requests.get(B + nm, timeout=900, stream=True, headers={"User-Agent": "research"})
            if r.status_code != 200:
                continue
            path = f"/tmp/sdud{y}.csv"
            with open(path, "wb") as f:
                for ch in r.iter_content(1 << 22):
                    f.write(ch)
            for ch in pd.read_csv(path, chunksize=500_000, dtype=str, low_memory=False):
                ch.columns = [c.strip() for c in ch.columns]
                pn = ch["Product Name"].fillna("").str.upper()
                n = pd.to_numeric(ch["Number of Prescriptions"], errors="coerce")
                ch = ch.assign(n_rx=n, pn=pn)
                t_rows.append(ch[ch["State"] != "XX"].groupby(["State", "Year", "Quarter", "Utilization Type"])["n_rx"].sum().reset_index())
                m = pd.Series(False, index=ch.index)
                for p in GLP1:
                    m |= pn.str.startswith(p)
                g = ch[m].copy()
                g["product"] = g["pn"].str.split().str[0]
                g["obesity_labeled"] = g["product"].isin(OBESITY_LABELED)
                g["amount"] = pd.to_numeric(g["Total Amount Reimbursed"], errors="coerce")
                g_rows.append(g.groupby(["State", "Year", "Quarter", "Utilization Type", "product", "obesity_labeled"])
                              [["n_rx", "amount"]].sum().reset_index())
            log["files"][y] = B + nm
            ok = True
            print(y, nm, "ok", flush=True)
            break
        except Exception as e:
            print(y, nm, e, flush=True)
    if not ok:
        log["failed"].append(y)
pd.concat(g_rows).groupby(["State", "Year", "Quarter", "Utilization Type", "product", "obesity_labeled"], as_index=False).sum().to_csv("data/sdud_glp1.csv", index=False)
pd.concat(t_rows).groupby(["State", "Year", "Quarter", "Utilization Type"], as_index=False).sum().to_csv("data/sdud_totals.csv", index=False)
json.dump(log, open("data/fetch_log.json", "w"), indent=1)
print(log)
