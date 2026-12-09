"""USDA ERS Purchase to Plate National Average Prices (PP-NAP) for NHANES food codes
(2011-12 ... 2017-18). -> data/ppnap/*"""
import io, os, zipfile, requests
os.makedirs("data/ppnap", exist_ok=True)
U = {"csv": "https://www.ers.usda.gov/media/6557/purchase-to-plate-national-average-prices-for-nhanes-csv-format.zip?v=35547",
     "xlsx": "https://www.ers.usda.gov/media/6558/purchase-to-plate-national-average-prices-for-nhanes-excel-format.xlsx?v=86789"}
h = {"User-Agent": "Mozilla/5.0 (academic research)"}
r = requests.get(U["csv"], headers=h, timeout=300)
print(r.status_code, len(r.content))
if r.status_code == 200 and r.content[:2] == b"PK":
    zipfile.ZipFile(io.BytesIO(r.content)).extractall("data/ppnap")
r = requests.get(U["xlsx"], headers=h, timeout=300)
print(r.status_code, len(r.content))
if r.status_code == 200:
    open("data/ppnap/ppnap.xlsx", "wb").write(r.content)
print(os.listdir("data/ppnap"))

# FPED per-100 g food tables (added sugars, food groups) for each cycle
B = "https://www.ars.usda.gov/ARSUserFiles/80400530/apps/"
for nm in ["FPED_1314.xls", "FPED_1516.xls", "FPED_1718.xls"]:
    r = requests.get(B + nm, headers=h, timeout=300)
    print(nm, r.status_code, len(r.content))
    if r.status_code == 200 and len(r.content) > 10000:
        open("data/ppnap/" + nm, "wb").write(r.content)
