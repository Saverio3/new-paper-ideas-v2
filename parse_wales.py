"""Parse Public Health Wales CMP workbooks (one per school year) into an LA x year table
of Reception obesity prevalence. -> data/wales_la.csv, data/wales_parse_log.json

Two layouts:
* old (2012/13-2020/21): sheet 'Prevalence all'; per row six (n, %, CI) triples:
  healthy-or-under, overweight-or-obese, underweight, healthy, overweight, obese.
* new (2021/22+): labelled columns ('Obese (%)' / 'With obesity (%)', counts).
Checked against published all-Wales totals (2022/23 11.4 %, 2023/24 11.8 %, 2024/25 12.8 %)."""
import glob, json, re
import numpy as np
import pandas as pd

LAS = ["Isle of Anglesey", "Gwynedd", "Conwy", "Denbighshire", "Flintshire", "Wrexham", "Powys", "Ceredigion",
       "Pembrokeshire", "Carmarthenshire", "Swansea", "Neath Port Talbot", "Bridgend", "Vale of Glamorgan",
       "Cardiff", "Rhondda Cynon Taf", "Merthyr Tydfil", "Caerphilly", "Blaenau Gwent", "Torfaen", "Monmouthshire",
       "Newport"]


def norm(s):
    s = str(s).lower().replace("&", "and").replace("taff", "taf")
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.startswith("powys"):  # Powys LA and Powys Teaching HB cover the same area
        return "powys"
    return {"anglesey": "isle of anglesey", "the vale of glamorgan": "vale of glamorgan"}.get(s, s)


NL = {norm(x): x for x in LAS}
NL["wales"] = "Wales"


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except Exception:
        return np.nan


def rows_with_names(df):
    found = {}
    for c in range(min(3, df.shape[1])):
        for r in range(df.shape[0]):
            k = norm(df.iat[r, c])
            if k in NL and NL[k] not in found:
                found[NL[k]] = (r, c)
    return found


def parse_old(df, found):
    out = []
    for la, (r, c) in found.items():
        vals = [v for v in df.iloc[r, c + 1:].tolist() if pd.notna(v)]
        if len(vals) < 18:
            continue
        hw_u_n, ow_ob_n, ow_ob_p = num(vals[0]), num(vals[3]), num(vals[4])
        ob_n, ob_p = num(vals[-3]), num(vals[-2])
        out.append({"la": la, "obesity": ob_p, "obese_n": ob_n, "overweight_incl_obesity": ow_ob_p,
                    "measured": hw_u_n + ow_ob_n})
    return out


def parse_new(df, found):
    r0 = min(r for r, c in found.values())
    hdr_row = None
    for r in range(r0 - 1, max(-1, r0 - 8), -1):
        if any("obes" in str(v).lower() for v in df.iloc[r].tolist()):
            hdr_row = r
            break
    if hdr_row is None:
        return []
    H = {i: re.sub(r"\s+", " ", str(v).lower()) for i, v in enumerate(df.iloc[hdr_row].tolist())}
    bad = ("lcl", "ucl", "lower", "upper", "confidence")

    def col(*must, not_=()):
        for i, t in H.items():
            if all(m in t for m in must) and not any(b in t for b in bad + not_):
                return i
        return None
    ob_p = col("obes", "%", not_=("overweight",))
    ob_n = col("obes", not_=("overweight", "%"))
    ow_p = col("overweight", "obes", "%", not_=("not",))
    a = col("healthy weight or underweight", not_=("%",))
    b = col("overweight or obes", not_=("%", "not"))
    out = []
    for la, (r, c) in found.items():
        out.append({"la": la, "obesity": num(df.iat[r, ob_p]) if ob_p is not None else np.nan,
                    "obese_n": num(df.iat[r, ob_n]) if ob_n is not None else np.nan,
                    "overweight_incl_obesity": num(df.iat[r, ow_p]) if ow_p is not None else np.nan,
                    "measured": (num(df.iat[r, a]) + num(df.iat[r, b])) if (a is not None and b is not None) else np.nan})
    return out


def main():
    frames, log = [], []
    for f in sorted(glob.glob("data/raw/phw_*.xlsx")):
        y = int(re.search(r"(20\d\d)", f.split("/")[-1]).group(1))
        try:
            xl = pd.ExcelFile(f)
        except Exception:
            log.append({"file": f, "error": "not a workbook"}); continue
        got = None
        for sh in xl.sheet_names:
            s = sh.lower()
            if any(w in s for w in ("boy", "girl", "ethnic", "depriv", "rural", "clinical", "height", "particip",
                                    "cluster", "opt", "1a", "1b", "1c")):
                continue
            df = pd.read_excel(xl, sheet_name=sh, header=None)
            found = rows_with_names(df)
            if len([k for k in found if k != "Wales"]) < 20:
                continue
            recs = parse_old(df, found) if "prevalence" in s else parse_new(df, found)
            recs = [x for x in recs if pd.notna(x["obesity"])]
            if len(recs) >= 18:
                got = (sh, recs)
                break
        if got is None:
            log.append({"file": f, "year": y, "status": "no LA table"}); continue
        d = pd.DataFrame(got[1]); d["year"] = y
        frames.append(d)
        log.append({"file": f, "year": y, "sheet": got[0], "n_la": int((d.la != "Wales").sum())})
    W = pd.concat(frames).drop_duplicates(["la", "year"])
    W.to_csv("data/wales_la.csv", index=False)
    json.dump(log, open("data/wales_parse_log.json", "w"), indent=1)
    for l in log:
        print(l)
    la = W[W.la != "Wales"].copy()
    la["ob_n_calc"] = la.obesity / 100 * la.measured
    chk = la.groupby("year").apply(lambda g: pd.Series({"n_la": len(g), "wales_from_las": 100 * g.ob_n_calc.sum() / g.measured.sum(),
                                                        "measured": g.measured.sum()}))
    tot = W[W.la == "Wales"].set_index("year")["obesity"].rename("wales_published_row")
    print(pd.concat([chk, tot], axis=1).round(2))


if __name__ == "__main__":
    main()
