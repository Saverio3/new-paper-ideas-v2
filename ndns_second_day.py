"""
NDNS validation of the "second day's food record" study (see DESIGN_NDNS.md).

Runs LOCALLY on the NDNS TAB files (UKDS SN 6533). Writes ONLY aggregate results to
./ndns_results/ (safe to share). No row-level data is written anywhere.

Usage (from any folder):
    python ndns_second_day.py "C:\\path\\to\\UKDA-6533-tab"            # full run (~5-15 min)
    python ndns_second_day.py "C:\\path\\to\\UKDA-6533-tab" --quick    # fast check (~1-2 min)
"""
import os, sys, json, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 20261210
QUICK = "--quick" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = ARGS[0] if ARGS else "."
TAB = os.path.join(ROOT, "tab") if os.path.isdir(os.path.join(ROOT, "tab")) else ROOT
OUT = "ndns_results"
os.makedirs(OUT, exist_ok=True)
B_REPS = 60 if QUICK else 500
SIM_REPS = 5 if QUICK else 20
DRAWS = 40 if QUICK else 100
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------- reading
def rd(name, want):
    """read only the wanted columns (case-insensitive); returns df with the names in `want`"""
    p = os.path.join(TAB, name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"missing file: {p}")
    hdr = list(pd.read_csv(p, sep="\t", nrows=0, encoding="latin-1").columns)
    low = {h.lower(): h for h in hdr}
    use, ren = [], {}
    for w in want:
        h = low.get(w.lower())
        if h is not None and h not in use:
            use.append(h)
            ren[h] = w
    df = pd.read_csv(p, sep="\t", usecols=use, encoding="latin-1", low_memory=False).rename(columns=ren)
    return df


def sid(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def num(s):
    x = pd.to_numeric(s, errors="coerce")
    return x


def first(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


NUT = ["Energykcal", "AOACFibreg", "FreeSugarsg", "Saturatedfattyacidsg", "Sodiummg", "Proteing",
       "Calciummg", "Ironmg", "Alcoholg", "Fruitg", "Driedfruitx3", "fruitjuicemax", "smoothiefruitmax",
       "Tomatoesg", "Tompureex5", "Brassicaceaeg", "YellowRedGreeng", "beansmax", "OtherVegg",
       "Beefg", "Lambg", "Porkg", "ProcessedRedMeatg", "OtherRedMeatg", "Burgersg", "Sausagesg", "Offalg"]
ATOMS = ["kcal", "fibre", "freesug", "satfat", "sodium", "protein", "calcium", "iron", "alcohol", "fv", "redmeat"]

RECALL = dict(name="recall24", label="Intake24 24-h recalls, Years 12-15 (2019-2023)",
              parts=[dict(wave="Y12-15", day="ndns_yr12-15a_dayleveldietarydata_nutrients.tab", food=[],
                          indiv="ndns_yr12-15a_indiv.tab", wt=["wtd_Y1215", "wti_Y1215"], age=["AgeR"],
                          bw=["wtval", "WeightSR_Kg"], psu=["Area"], inc=["eqv3"], train=None)])
DIARY = dict(name="diary4d", label="4-day food diaries, Years 1-11 (2008-2019)",
             parts=[dict(wave="Y1-4", day="ndns_rp_yr1-4a_dayleveldietarydata_nutrients_uk_v2.tab",
                         food=["ndns_rp_yr1-4a_foodleveldietarydata_uk_v2.tab"], indiv="ndns_rp_yr1-4a_indiv_uk.tab",
                         wt=["wti_UKY1234"], age=["age"], bw=["wtval"], psu=["area"], inc=["eqv3"], train=True),
                    dict(wave="Y5-6", day="ndns_rp_yr5-6a_dayleveldietarydata_nutrients_v2.tab",
                         food=["ndns_rp_yr5-6a_foodleveldietarydata_v2.tab"], indiv="ndns_rp_yr5-6a_indiv.tab",
                         wt=["wti_Y56"], age=["age"], bw=["wtval"], psu=["area"], inc=["eqv3"], train=True),
                    dict(wave="Y7-8", day="ndns_rp_yr7-8a_dayleveldietarydata_nutrients.tab",
                         food=["ndns_rp_yr7-8a_foodleveldietarydata.tab"], indiv="ndns_rp_yr7-8a_indiv.tab",
                         wt=["wti_Y78"], age=["age"], bw=["wtval"], psu=["area"], inc=["eqv3"], train=True),
                    dict(wave="Y9-11", day="ndns_rp_yr9-11a_dayleveldietarydata_nutrients_uk_20210831.tab",
                         food=["ndns_rp_yr9a_foodleveldietarydata_uk_20210831.tab",
                               "ndns_rp_yr10a_foodleveldietarydata_uk_20210831.tab",
                               "ndns_rp_yr11a_foodleveldietarydata_uk_20210831.tab"],
                         indiv="ndns_rp_yr9-11a_indiv_20211020.tab", wt=["wti_Y911"], age=["AgeR"],
                         bw=["wtval2", "wtval"], psu=["Area"], inc=["eqv3"], train=False)])


def atoms_from_days(d):
    z = lambda c: num(d[c]).fillna(0).clip(lower=0) if c in d.columns else 0.0
    fv = (z("Fruitg") + z("Driedfruitx3") + z("Tomatoesg") + z("Tompureex5") + z("Brassicaceaeg") +
          z("YellowRedGreeng") + np.minimum(z("beansmax"), 80) + z("OtherVegg")) / 80 + \
        np.minimum(z("fruitjuicemax") + z("smoothiefruitmax"), 150) / 150
    red = z("Beefg") + z("Lambg") + z("Porkg") + z("ProcessedRedMeatg") + z("OtherRedMeatg") + \
        z("Burgersg") + z("Sausagesg") + z("Offalg")
    return pd.DataFrame({"kcal": num(d["Energykcal"]), "fibre": z("AOACFibreg"), "freesug": z("FreeSugarsg"),
                         "satfat": z("Saturatedfattyacidsg"), "sodium": z("Sodiummg"), "protein": z("Proteing"),
                         "calcium": z("Calciummg"), "iron": z("Ironmg"), "alcohol": z("Alcoholg"), "fv": fv,
                         "redmeat": red}, index=d.index)


def load_block(B):
    flow = {}
    people = []
    for P in B["parts"]:
        t0 = time.time()
        d = rd(P["day"], ["seriali", "SurveyYear", "RecallNo", "DayofWeek"] + NUT)
        d["id"] = sid(d["seriali"])
        miss = [c for c in NUT if c not in d.columns]
        if miss:
            log(f"  WARNING {P['wave']}: day file lacks {miss} (treated as 0)")
        if "RecallNo" in d.columns:
            d["dayno"] = num(d["RecallNo"])
        else:  # diaries: DayNo from food-level files via (person, day of week)
            maps = []
            for f in P["food"]:
                fm = rd(f, ["seriali", "DayNo", "DayofWeek"])
                fm["id"] = sid(fm["seriali"])
                fm["dw"] = fm["DayofWeek"].astype(str).str.strip().str.lower()
                maps.append(fm.groupby(["id", "dw"], as_index=False)["DayNo"].first())
            mp = pd.concat(maps)
            d["dw"] = d["DayofWeek"].astype(str).str.strip().str.lower()
            d = d.merge(mp, on=["id", "dw"], how="left")
            d["dayno"] = num(d["DayNo"])
            bad = d["dayno"].isna().mean()
            if bad > 0.02:
                log(f"  WARNING {P['wave']}: {bad:.1%} days without DayNo; falling back to file order")
                d["dayno"] = d.groupby("id").cumcount() + 1
        d["dow"] = d["DayofWeek"].astype(str).str.strip().str.lower()
        A = atoms_from_days(d)
        d = pd.concat([d[["id", "dayno", "dow"] + (["SurveyYear"] if "SurveyYear" in d.columns else [])], A], axis=1)
        n_days0 = len(d)
        d = d[(d.kcal >= 250) & (d.kcal <= 8000) & d.dayno.between(1, 4)]
        d = d.drop_duplicates(["id", "dayno"])
        flow[f"{P['wave']}_days_read"] = int(n_days0)
        flow[f"{P['wave']}_days_valid_energy"] = int(len(d))
        ind = rd(P["indiv"], ["seriali", "Sex", "PregNTJ", "SurveyYr", "surveyyr"] + P["wt"] + P["age"] + P["bw"] +
                 P["psu"] + P["inc"])
        ind["id"] = sid(ind["seriali"])
        wc = first(ind, P["wt"]); ac = first(ind, P["age"]); pc = first(ind, P["psu"]); ic = first(ind, P["inc"])
        log(f"  {P['wave']}: weight={wc} age={ac} psu={pc} income={ic}")
        I = pd.DataFrame({"id": ind["id"], "male": num(ind["Sex"]) == 1, "age": num(ind[ac]),
                          "w": num(ind[wc]) if wc else 1.0,
                          "psu": P["wave"] + "_" + (ind[pc].astype(str) if pc else ind["id"]),
                          "inc": num(ind[ic]) if ic else np.nan,
                          "preg": num(ind["PregNTJ"]) == 1 if "PregNTJ" in ind.columns else False})
        bw = pd.Series(np.nan, index=ind.index)
        for b in P["bw"]:
            if b in ind.columns:
                v = num(ind[b]).where(lambda x: (x >= 30) & (x <= 250))
                bw = bw.fillna(v)
        I["bw"] = bw
        cnt = d.groupby("id").dayno.nunique()
        full = cnt[cnt == 4].index
        I = I[I.id.isin(full)]
        flow[f"{P['wave']}_people_4days"] = int(len(I))
        I = I[I.age >= 19]
        flow[f"{P['wave']}_adults19_4days"] = int(len(I))
        flow[f"{P['wave']}_excluded_pregnant"] = int(I.preg.sum())
        I = I[~I.preg]
        flow[f"{P['wave']}_excluded_no_bodyweight"] = int(I.bw.isna().sum())
        I = I[I.bw.notna() & (I.w > 0)]
        I["w"] = I.w / I.w.mean()
        I["wave"] = P["wave"]
        if P["train"] is None:  # recall block: split by survey year
            yr = d.groupby("id")["SurveyYear"].first().pipe(num)
            I["year"] = I.id.map(yr)
            I["train"] = I.year.isin([12, 13])
        else:
            I["train"] = P["train"]
            I["year"] = np.nan
        dd = d[d.id.isin(I.id)].sort_values(["id", "dayno"])
        people.append((I.reset_index(drop=True), dd))
        flow[f"{P['wave']}_analysed"] = int(len(I))
        log(f"  {P['wave']}: analysed {len(I)} adults with 4 days ({time.time() - t0:.0f}s)")
    I = pd.concat([p[0] for p in people], ignore_index=True)
    D = pd.concat([p[1] for p in people], ignore_index=True)
    I = I.drop_duplicates("id").reset_index(drop=True)
    pos = {k: i for i, k in enumerate(I.id)}
    D = D[D.id.isin(pos)]
    n = len(I)
    Arr = np.full((n, 4, len(ATOMS)), np.nan)
    Arr[D.id.map(pos).values, D.dayno.astype(int).values - 1, :] = D[ATOMS].values
    DOW = np.full((n, 4), "", dtype=object)
    DOW[D.id.map(pos).values, D.dayno.astype(int).values - 1] = D.dow.values
    ok = np.isfinite(Arr).all((1, 2))
    I, Arr, DOW = I[ok].reset_index(drop=True), Arr[ok], DOW[ok]
    flow["analysed_total"] = int(len(I))
    return I, Arr, DOW, flow


# ----------------------------------------------------------------------------- flags
DER = ["fibre_g", "fibre_per1000", "fv_portions", "redmeat_g", "freesug_pct", "satfat_pct", "sodium_mg",
       "protein_gkg", "calcium_mg", "iron_mg", "alcohol_g"]


def derive(a, bw):
    """a: (n, n_atoms) mean atoms over the chosen days -> derived variables"""
    k = np.clip(a[:, 0], 1, None)
    g = lambda nm: a[:, ATOMS.index(nm)]
    return np.column_stack([g("fibre"), g("fibre") / (k / 1000), g("fv"), g("redmeat"), 100 * g("freesug") * 3.75 / k,
                            100 * g("satfat") * 9 / k, g("sodium"), g("protein") / bw, g("calcium"), g("iron"),
                            g("alcohol")])


SCHEMES = {
    "uk_equal": [("fibre_low", "fibre_g", "low", 30, 1), ("fruitveg_low", "fv_portions", "low", 5, 1),
                 ("redmeat_high", "redmeat_g", "high", 70, 1), ("freesug_high", "freesug_pct", "high", 5, 1),
                 ("satfat_high", "satfat_pct", "high", 10, 1), ("sodium_high", "sodium_mg", "high", 2400, 1),
                 ("protein_low", "protein_gkg", "low", 0.75, 1), ("calcium_low", "calcium_mg", "low", "UKCA", 1),
                 ("iron_low", "iron_mg", "low", "UKFE", 1), ("alcohol_high", "alcohol_g", "high", 16, 1)],
}
_EV = {"fibre_low": 2, "fruitveg_low": 3, "redmeat_high": 2, "freesug_high": 2, "satfat_high": 2, "sodium_high": 3,
       "protein_low": 1, "calcium_low": 1, "iron_low": 1, "alcohol_high": 2}
SCHEMES["uk_evidence"] = [(f, v, d, t, _EV[f]) for f, v, d, t, _ in SCHEMES["uk_equal"]]
SCHEMES["us_style_equal"] = [("fibre_low", "fibre_per1000", "low", 14, 1), ("fruitveg_low", "fv_portions", "low", 5, 1),
                             ("addsugar_high", "freesug_pct", "high", 10, 1), ("satfat_high", "satfat_pct", "high", 10, 1),
                             ("sodium_high", "sodium_mg", "high", 2300, 1), ("protein_low", "protein_gkg", "low", 0.8, 1),
                             ("calcium_low", "calcium_mg", "low", "USCA", 1), ("iron_low", "iron_mg", "low", "USFE", 1),
                             ("alcohol_high", "alcohol_g", "high", 16, 1)]


def thr(t, age, male):
    if t == "UKCA":
        return np.full(len(age), 525.0)
    if t == "UKFE":
        return np.where(male, 6.7, np.where(age <= 50, 11.4, 6.7))
    if t == "USCA":
        return np.where(male, np.where(age > 70, 1000, 800), np.where(age > 50, 1000, 800)).astype(float)
    if t == "USFE":
        return np.where(male, 6.0, np.where(age > 50, 5.0, 8.1))
    return np.full(len(age), float(t))


class Scorer:
    def __init__(self, scheme, age, male):
        self.fl = SCHEMES[scheme]
        self.idx = [DER.index(v) for _, v, _, _, _ in self.fl]
        self.T = np.column_stack([thr(t, age, male) for _, _, _, t, _ in self.fl])
        self.lowm = np.array([d == "low" for _, _, d, _, _ in self.fl])
        self.wt = np.array([w for *_, w in self.fl], float)
        self.names = [f for f, *_ in self.fl]

    def sev(self, V, rows=None):
        T = self.T if rows is None else self.T[rows]
        X = V[:, self.idx]
        s = np.where(self.lowm, (T - X) / T, (X - T) / T)
        return np.clip(s, 0, None) * self.wt

    def top(self, V, rows=None):
        S = self.sev(V, rows)
        t = S.argmax(1)
        t[S.max(1) <= 0] = -1
        return t


def wavg(x, w):
    return float(np.average(np.asarray(x, float), weights=w))


def kappa(a, b, w):
    po = wavg(a == b, w)
    cats = np.union1d(a, b)
    pe = sum(wavg(a == c, w) * wavg(b == c, w) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def cluster_boot(fn, psu, rng, reps):
    groups = pd.Series(np.arange(len(psu))).groupby(np.asarray(psu)).apply(lambda s: s.values).to_dict()
    keys = list(groups)
    vals = []
    for _ in range(reps):
        ch = rng.integers(0, len(keys), len(keys))
        i = np.concatenate([groups[keys[c]] for c in ch])
        vals.append(fn(i))
    vals = np.array(vals)
    return np.percentile(vals, 2.5, axis=0).tolist(), np.percentile(vals, 97.5, axis=0).tolist()


# ----------------------------------------------------------------------------- analysis
def analyse(I, Arr, DOW, B, scheme, rng):
    n = len(I)
    age, male, w, bw = I.age.values, I.male.values, I.w.values, I.bw.values
    sc = Scorer(scheme, age, male)
    der = lambda a: derive(a, bw)
    top = lambda a: sc.top(der(a))
    out = {"block": B["name"], "scheme": scheme, "n": n}
    # ---------- 1. real holdout
    T1, T2 = top(Arr[:, 0]), top(Arr[:, 1])
    T12 = top(Arr[:, :2].mean(1))
    R34 = top(Arr[:, 2:].mean(1))
    S1 = sc.sev(der(Arr[:, 0]))
    top3 = np.argsort(-S1, 1)[:, :3]
    top3pos = np.take_along_axis(S1, top3, 1) > 0
    in3 = ((top3 == R34[:, None]) & top3pos).any(1) | ((R34 == -1) & (T1 == -1))
    out["holdout_day1_vs_ref34"] = wavg(T1 == R34, w)
    out["holdout_day2_vs_ref34"] = wavg(T2 == R34, w)
    out["holdout_days12_vs_ref34"] = wavg(T12 == R34, w)
    out["holdout_gain_2days"] = out["holdout_days12_vs_ref34"] - out["holdout_day1_vs_ref34"]
    out["holdout_top3_coverage_day1"] = wavg(in3, w)
    out["real_day1_vs_day2"] = wavg(T1 == T2, w)
    out["kappa_day1_day2"] = kappa(T1, T2, w)
    out["reliability_2day_vs_2day(12 vs 34)"] = wavg(T12 == R34, w)

    def bfun(i):
        a = wavg((T1 == R34)[i], w[i]); b = wavg((T12 == R34)[i], w[i])
        return [a, b, b - a, wavg((T1 == T2)[i], w[i]), wavg(in3[i], w[i])]
    lo, hi = cluster_boot(bfun, I.psu.values, rng, B_REPS)
    out["CI95_[day1,days12,gain,day1vsday2,top3]"] = [[round(l, 4), round(h, 4)] for l, h in zip(lo, hi)]
    # all 6 splits (order-free)
    sp = []
    for ref in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        tst = tuple(k for k in range(4) if k not in ref)
        R = top(Arr[:, list(ref)].mean(1))
        one = np.mean([wavg(top(Arr[:, k]) == R, w) for k in tst])
        two = wavg(top(Arr[:, list(tst)].mean(1)) == R, w)
        sp.append((one, two))
    sp = np.array(sp)
    out["allsplits_1day_vs_ref"] = float(sp[:, 0].mean())
    out["allsplits_2days_vs_ref"] = float(sp[:, 1].mean())
    out["true_ref_distribution"] = {nm: round(wavg(R34 == j, w), 3) for j, nm in enumerate(sc.names)}
    out["true_ref_distribution"]["none"] = round(wavg(R34 == -1, w), 3)
    # ---------- 2. simulation truth from 4 days (log scale)
    L = np.log1p(np.clip(np.stack([der(Arr[:, k]) for k in range(4)], 1), 0, None))  # n,4,p
    mean_i = L.mean(1)
    dev = (L - mean_i[:, None, :]) * np.sqrt(4 / 3)
    pool = dev.reshape(-1, L.shape[2])

    def comps(m):
        sw2 = (dev[m] ** 2).reshape(-1, L.shape[2]).mean(0)
        mu = mean_i[m].mean(0)
        sb2 = np.maximum(mean_i[m].var(0) - sw2 / 4, 1e-9)
        return mu, sb2, sw2
    mu, sb2, sw2 = comps(np.ones(n, bool))
    out["variance_ratio_within_between"] = dict(zip(DER, np.round(sw2 / sb2, 2).tolist()))
    U = mu + sb2 / (sb2 + sw2 / 4) * (mean_i - mu)
    TU = sc.top(np.expm1(U))
    out["holdout_day1_vs_usual_BLUP4"] = wavg(T1 == TU, w)
    sim = lambda: U + rng.choice([-1.0, 1.0], n)[:, None] * pool[rng.integers(0, len(pool), n)]
    curve = {k: [] for k in (1, 2, 3, 4)}
    cov3 = []
    for _ in range(SIM_REPS):
        days = [sim() for _ in range(4)]
        for k in (1, 2, 3, 4):
            Tk = sc.top(np.expm1(np.mean(days[:k], 0)))
            curve[k].append(wavg(Tk == TU, w))
        Ss = sc.sev(np.expm1(days[0]))
        t3 = np.argsort(-Ss, 1)[:, :3]
        cov3.append(wavg((t3 == TU[:, None]).any(1), w))
    out["sim_agreement_with_truth_1to4days"] = {k: round(float(np.mean(v)), 4) for k, v in curve.items()}
    out["sim_top3_coverage_1day"] = float(np.mean(cov3))
    pd.DataFrame(curve).to_csv(f"{OUT}/{B['name']}_{scheme}_sim_curve.csv", index=False)
    # ---------- 3. confidence rule (train -> test)
    tr = I.train.values.astype(bool)
    te = ~tr
    out["n_train_test"] = [int(tr.sum()), int(te.sum())]
    mu_t, sb2_t, sw2_t = comps(tr)
    lam1 = sb2_t / (sb2_t + sw2_t)
    psd = np.sqrt(sb2_t * sw2_t / (sb2_t + sw2_t))

    def confidence(L1, T1x):
        pm = mu_t + lam1 * (L1 - mu_t)
        c = np.zeros(len(L1))
        for _ in range(DRAWS):
            c += sc.top(np.expm1(pm + rng.normal(size=pm.shape) * psd)) == T1x
        return c / DRAWS
    conf = confidence(L[:, 0], T1) + rng.uniform(0, 1e-6, n)       # jitter = random tie-break
    srt = np.sort(S1, 1)
    margin = srt[:, -1] - srt[:, -2] + rng.uniform(0, 1e-9, n)
    rows = []
    for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        ask = conf < np.quantile(conf[tr], q)
        askm = margin < np.quantile(margin[tr], q)
        share = wavg(ask[te], w[te])
        dec = np.where(ask, T12, T1); decm = np.where(askm, T12, T1)
        rnd = np.mean([wavg((np.where(rng.random(n) < share, T12, T1) == R34)[te], w[te]) for _ in range(100)])
        rows.append({"target_share": q, "share_asked_test": share,
                     "nobody": wavg((T1 == R34)[te], w[te]), "everyone": wavg((T12 == R34)[te], w[te]),
                     "confidence_rule": wavg((dec == R34)[te], w[te]), "margin_rule": wavg((decm == R34)[te], w[te]),
                     "random_same_share": rnd})
    RC = pd.DataFrame(rows)
    RC.to_csv(f"{OUT}/{B['name']}_{scheme}_rule_curve_real_holdout.csv", index=False)
    r30 = RC[RC.target_share == 0.3].iloc[0].to_dict()
    out["rule_30pct_real_holdout_test"] = {k: round(float(v), 4) for k, v in r30.items()}
    gain = r30["everyone"] - r30["nobody"]
    out["rule_30pct_share_of_full_gain"] = round((r30["confidence_rule"] - r30["nobody"]) / gain, 3) if gain > 0 else None
    # rule in simulation (test people)
    sres = {k: [] for k in ["nobody", "everyone", "confidence_rule", "random_same_share", "share"]}
    for _ in range(max(2, SIM_REPS // 4)):
        d1, d2 = sim(), sim()
        t1 = sc.top(np.expm1(d1)); tm = sc.top(np.expm1((d1 + d2) / 2))
        cf = confidence(d1, t1) + rng.uniform(0, 1e-6, n)
        ask = cf < np.quantile(cf[tr], 0.3)
        sh = wavg(ask[te], w[te])
        sres["nobody"].append(wavg((t1 == TU)[te], w[te])); sres["everyone"].append(wavg((tm == TU)[te], w[te]))
        sres["confidence_rule"].append(wavg((np.where(ask, tm, t1) == TU)[te], w[te]))
        sres["random_same_share"].append(np.mean([wavg((np.where(rng.random(n) < sh, tm, t1) == TU)[te], w[te])
                                                  for _ in range(50)]))
        sres["share"].append(sh)
    out["rule_30pct_simulation_test"] = {k: round(float(np.mean(v)), 4) for k, v in sres.items()}
    # calibration
    q = pd.qcut(conf, 5, labels=False, duplicates="drop")
    cal = pd.DataFrame({"q": q, "conf": conf, "ok": (T1 == R34).astype(float), "w": w}).groupby("q").apply(
        lambda g: pd.Series({"mean_conf": np.average(g.conf, weights=g.w), "share_day1_matches_ref": np.average(g.ok, weights=g.w),
                             "n": len(g)}))
    cal.to_csv(f"{OUT}/{B['name']}_{scheme}_confidence_calibration.csv")
    # ---------- 4. subgroups
    wk = DOW[:, 0]
    weekend = np.isin(wk, ["friday", "saturday", "sunday"])
    groups = {"all": np.ones(n, bool), "women": ~male, "men": male, "women 19-44": (~male) & (age <= 44),
              "adults 19-64": age < 65, "adults 65+": age >= 65}
    if weekend.any():
        groups["day 1 Fri-Sun"] = weekend
        groups["day 1 Mon-Thu"] = ~weekend
    for v in sorted(pd.unique(wk)):
        groups[f"day 1 dow={v}"] = wk == v
    for v in sorted(pd.Series(I.inc).dropna().unique()):
        if v > 0:
            groups[f"income code {int(v)}"] = I.inc.values == v
    if B["name"] == "diary4d":
        for wv in I.wave.unique():
            groups[f"wave {wv}"] = I.wave.values == wv
    else:
        for y in sorted(I.year.dropna().unique()):
            groups[f"survey year {int(y)}"] = I.year.values == y
    rows = []
    for g, m in groups.items():
        if m.sum() < 30:
            continue
        rows.append({"group": g, "n": int(m.sum()), "day1_vs_ref34": wavg((T1 == R34)[m], w[m]),
                     "days12_vs_ref34": wavg((T12 == R34)[m], w[m]), "day1_vs_day2": wavg((T1 == T2)[m], w[m]),
                     "top3_coverage": wavg(in3[m], w[m])})
    pd.DataFrame(rows).to_csv(f"{OUT}/{B['name']}_{scheme}_subgroups.csv", index=False)
    out["subgroups"] = pd.DataFrame(rows).round(3).to_dict(orient="records")
    # per-flag prevalence: day 1 vs 4-day mean
    Sd1 = sc.sev(der(Arr[:, 0])) > 0
    S4 = sc.sev(der(Arr.mean(1))) > 0
    out["flag_prevalence_day1_vs_4daymean"] = {nm: [round(wavg(Sd1[:, j], w), 3), round(wavg(S4[:, j], w), 3)]
                                              for j, nm in enumerate(sc.names)}
    # hypotheses
    out["U1_day1<60%_and_gain>=5pts"] = bool(out["holdout_day1_vs_ref34"] < 0.60 and out["holdout_gain_2days"] >= 0.05)
    s = out["sim_agreement_with_truth_1to4days"]
    out["U2_sim_1day<60%_and_gain>=5pts"] = bool(s[1] < 0.60 and s[2] - s[1] >= 0.05)
    out["U3_rule_half_gain_and_beats_random"] = bool(out["rule_30pct_share_of_full_gain"] is not None and
                                                     out["rule_30pct_share_of_full_gain"] >= 0.5 and
                                                     r30["confidence_rule"] > r30["random_same_share"])
    out["U4_top3_coverage>=75%"] = bool(out["holdout_top3_coverage_day1"] >= 0.75)
    return out


def order_effects(I, Arr, B):
    w = I.w.values
    rows = []
    for k in range(4):
        V = derive(Arr[:, k], I.bw.values)
        r = {"day": k + 1, "kcal": wavg(Arr[:, k, 0], w)}
        r.update({d: wavg(V[:, j], w) for j, d in enumerate(DER)})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/{B['name']}_recall_order_means.csv", index=False)
    return df.round(2).to_dict(orient="records")


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    log(f"NDNS second-day validation | TAB folder: {TAB} | quick={QUICK}")
    allres = {}
    for B in [RECALL, DIARY]:
        log(f"\n=== {B['label']}")
        try:
            I, Arr, DOW, flow = load_block(B)
        except Exception as e:
            log(f"  FAILED to load {B['name']}: {type(e).__name__}: {e}")
            continue
        log(f"  flow: {flow}")
        res = {"flow": flow, "label": B["label"], "recall_order_means": order_effects(I, Arr, B)}
        for sch in SCHEMES:
            log(f"  -> scheme {sch} ...")
            r = analyse(I, Arr, DOW, B, sch, rng)
            res[sch] = r
            log(f"     day1 vs ref(3+4) {r['holdout_day1_vs_ref34']:.3f} | days1+2 vs ref {r['holdout_days12_vs_ref34']:.3f}"
                f" | gain {r['holdout_gain_2days']:+.3f} | sim 1-4 days {r['sim_agreement_with_truth_1to4days']}"
                f" | rule30 {r['rule_30pct_real_holdout_test']['confidence_rule']:.3f} vs everyone "
                f"{r['rule_30pct_real_holdout_test']['everyone']:.3f} (asked {r['rule_30pct_real_holdout_test']['share_asked_test']:.2f})")
        json.dump(res, open(f"{OUT}/summary_{B['name']}.json", "w"), indent=1, default=float)
        allres[B["name"]] = res
    # headline
    H = []
    for b, res in allres.items():
        for sch in SCHEMES:
            if sch in res:
                r = res[sch]
                H.append({"data": b, "scheme": sch, "n": r["n"], "day1_vs_ref34": r["holdout_day1_vs_ref34"],
                          "days12_vs_ref34": r["holdout_days12_vs_ref34"], "gain": r["holdout_gain_2days"],
                          "allsplits_1day": r["allsplits_1day_vs_ref"], "allsplits_2days": r["allsplits_2days_vs_ref"],
                          "sim_1day": r["sim_agreement_with_truth_1to4days"][1],
                          "sim_2days": r["sim_agreement_with_truth_1to4days"][2],
                          "sim_4days": r["sim_agreement_with_truth_1to4days"][4],
                          "rule_asked": r["rule_30pct_real_holdout_test"]["share_asked_test"],
                          "rule_acc": r["rule_30pct_real_holdout_test"]["confidence_rule"],
                          "everyone_acc": r["rule_30pct_real_holdout_test"]["everyone"],
                          "random_acc": r["rule_30pct_real_holdout_test"]["random_same_share"],
                          "top3_cov": r["holdout_top3_coverage_day1"], "day1_vs_day2": r["real_day1_vs_day2"],
                          "U1": r["U1_day1<60%_and_gain>=5pts"], "U2": r["U2_sim_1day<60%_and_gain>=5pts"],
                          "U3": r["U3_rule_half_gain_and_beats_random"], "U4": r["U4_top3_coverage>=75%"]})
    HD = pd.DataFrame(H)
    HD.round(3).to_csv(f"{OUT}/HEADLINE.csv", index=False)
    log("\n================ HEADLINE ================")
    log(HD.round(3).to_string(index=False))
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results in folder: {os.path.abspath(OUT)}")
    log("Only aggregate numbers are saved there - safe to share/attach.")
    open(f"{OUT}/run_log.txt", "w", encoding="utf-8").write("\n".join(LOG))


if __name__ == "__main__":
    main()
