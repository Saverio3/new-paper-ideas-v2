"""Geography Trap - simulation engine (full study).

Population-imputed national media in geo-level MMMs.  Plain numpy/scipy so every step can be
audited.  Conventions
  * per-capita data (Meridian divides KPI and media by population)
  * adstock: geometric (estimators) / geometric or delayed Weibull-lag (truth)
  * Hill saturation with estimated slope:  h(a) = a^s / (a^s + ec^s)
  * contribution = beta * h(adstock(x)); beta >= 0 in every estimator (NNLS)
Real-data inputs (data/):
  * robyn_dt_simulated_weekly.csv  - weekly spend paths (real flighting) + competitor sales
  * oecd_uk_consumer_confidence.csv - UK composite consumer confidence (OECD, monthly)
  * sample_media_spend_geo.csv     - 26-region public sample media dataset (regional delivery
                                      patterns used in the 'real delivery' condition and in the
                                      empirical application)
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.optimize import minimize, nnls
from scipy.spatial import Delaunay

DATA = Path(__file__).resolve().parent / "data"
CH = ["tv", "ooh", "social", "search"]
ROBYN_COL = {"tv": "tv_S", "ooh": "ooh_S", "social": "facebook_S", "search": "search_S"}
DECAY = {"tv": (0.5, 0.8), "ooh": (0.3, 0.6), "social": (0.05, 0.35), "search": (0.0, 0.2)}
SAT = {"normal": (0.5, 2.0), "shallow": (2.0, 4.0), "deep": (0.2, 0.5)}   # half-saturation / mean adstock


# ======================================================================= data
@lru_cache(None)
def robyn():
    return pd.read_csv(DATA / "robyn_dt_simulated_weekly.csv")


@lru_cache(None)
def uk_confidence_weekly():
    d = pd.read_csv(DATA / "oecd_uk_consumer_confidence.csv")
    s = d[["TIME_PERIOD", "OBS_VALUE"]].dropna()
    s = s.assign(t=pd.to_datetime(s.TIME_PERIOD)).sort_values("t").set_index("t").OBS_VALUE.astype(float)
    w = s.resample("W-MON").interpolate("linear")
    return w.dropna().values


@lru_cache(None)
def kaggle_devs():
    """Real regional log-share deviation patterns (region x week) per channel."""
    d = pd.read_csv(DATA / "sample_media_spend_geo.csv")
    d["w"] = pd.to_datetime(d.Calendar_Week, format="%m/%d/%Y")
    out = {}
    for c in ["Paid_Views", "Google_Impressions", "Facebook_Impressions", "Affiliate_Impressions"]:
        p = d.pivot_table(index="w", columns="Division", values=c).fillna(0).sort_index()
        sh = p.div(p.sum(axis=1), axis=0); avg = sh.mean()
        dev = np.log((sh + 1e-6) / avg).clip(-3, 3).values.T          # (regions, weeks)
        out[c] = dev - dev.mean(1, keepdims=True)
    return out


def fourier(T, n=3, period=52.18):
    t = np.arange(T)
    return np.column_stack([f(2 * np.pi * k * t / period) for k in range(1, n + 1) for f in (np.sin, np.cos)])


def ar1(r, shape, phi, sd):
    e = r.normal(0, sd * np.sqrt(1 - phi ** 2), shape)
    return lfilter([1.0], [1.0, -phi], e, axis=-1)


def hat_basis(T, every):
    knots = np.arange(0, T + every, every)
    t = np.arange(T)[:, None]
    B = np.maximum(0, 1 - np.abs(t - knots[None, :]) / every)
    return B[:, B.sum(0) > 0]


def events(T, start_week):
    """Three recurring national retail events (Black Friday, Christmas, Easter-like)."""
    wk = (start_week + np.arange(T)) % 52
    return np.column_stack([(wk == 47), (wk >= 50) | (wk == 0), (wk == 13) | (wk == 14)]).astype(float)


# ======================================================================= transforms
def adstock(x, d):
    return lfilter([1.0], [1.0, -float(d)], x, axis=-1)


def adstock_delayed(x, shape, scale, L=13):
    lags = np.arange(L) + 0.5
    w = (shape / scale) * (lags / scale) ** (shape - 1) * np.exp(-(lags / scale) ** shape)
    w = 2.5 * w / w.sum()                                    # same total carry-over as geometric d=0.6
    out = np.zeros_like(x)
    for l in range(L):
        out[..., l:] += w[l] * x[..., :x.shape[-1] - l]
    return out


def hill(a, ec, s=1.0):
    a = np.maximum(a, 0)
    return a ** s / (a ** s + ec ** s)


# ======================================================================= geography
def geo_map(r, G=40, max_edge=None):
    max_edge = max_edge or 2.4 / np.sqrt(G)
    pts = [r.uniform(0, 1, 2)]
    while len(pts) < G:
        cand = r.uniform(0, 1, (12, 2)); P = np.array(pts)
        pts.append(cand[np.argmax(np.min(np.linalg.norm(cand[:, None] - P[None], axis=2), axis=1))])
    P = np.array(pts); D = np.linalg.norm(P[:, None] - P[None], axis=2)
    A = np.zeros((G, G))
    for s in Delaunay(P).simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = s[i], s[j]
                if D[a, b] <= max_edge: A[a, b] = A[b, a] = 1
    pop = r.lognormal(0, 0.8, G); pop = pop / pop.mean()
    return dict(P=P, D=D, A=A, pop=pop, G=G)


# ======================================================================= world (DGP)
DEFAULT = dict(G=40, T=156, tv_dev=0.4, ooh_dev=0.1, dig_dev=0.4, hetero=0.3, noise=0.05, tv_shape="concave",
               tv_adstock="geometric", demand_timed=0.0, tv_drift=0.0, sat="normal", shock_sd=0.02,
               n_national=1, delivery="synthetic", search_endog=0.3)


def world(r, **kw):
    c = dict(DEFAULT, **kw); G, T = c["G"], c["T"]; K = len(CH)
    M = geo_map(r, G); pop = M["pop"]
    # ---- national spend paths (real Robyn flighting), budget shares, controls
    df = robyn(); start = int(r.integers(0, len(df) - T + 1))
    Xn = np.vstack([df[ROBYN_COL[ch]].values[start:start + T] for ch in CH]).astype(float)
    Xn = Xn * np.exp(r.normal(0, 0.15, Xn.shape))
    tt = np.arange(T) / 52.0; F = fourier(T, 2)
    season = 1 + 0.04 * tt + F @ np.array([0.08, 0.04, 0.03, -0.02])
    latent = ar1(r, T, 0.7, 1.0)
    if c["demand_timed"] > 0:                                  # TV flighting follows seasonal demand
        z = (season - season.mean()) / season.std(); f = np.exp(c["demand_timed"] * z); Xn[0] *= f / f.mean()
    if c["search_endog"] > 0:                                  # search spend chases (latent) demand
        f = np.exp(c["search_endog"] * latent); Xn[3] *= f / f.mean()
    share = r.dirichlet(np.full(K, 4.0))
    Xn = Xn / Xn.mean(1, keepdims=True) * share[:, None]       # mean total weekly spend = 1 (rescaled below)
    comp = df["competitor_sales_B"].values[start:start + T].astype(float); comp = (comp - comp.mean()) / comp.std()
    cc = uk_confidence_weekly(); s0 = int(r.integers(0, len(cc) - T + 1)); macro = cc[s0:s0 + T]
    macro = (macro - macro.mean()) / macro.std()
    EV = events(T, int(r.integers(0, 52))); ev_eff = np.array([0.08, 0.12, 0.05]) * r.uniform(0.5, 1.5, 3)
    # ---- regional delivery: per-capita x_gkt with log-share deviations
    devsd = [c["tv_dev"], c["ooh_dev"], c["dig_dev"], c["dig_dev"]]
    Xpc = np.empty((K, G, T))
    for k in range(K):
        sd = devsd[k]
        if sd <= 0:
            dev = np.zeros((G, T))
        elif c["delivery"] == "real" and k in (0, 1):
            src = kaggle_devs()[["Paid_Views", "Affiliate_Impressions"][k]]
            rows = r.integers(0, src.shape[0], G); t0 = int(r.integers(0, src.shape[1]))
            idx = (t0 + np.arange(T)) % src.shape[1]
            dev = src[rows][:, idx]; dev = sd * dev / max(dev.std(), 1e-9)
        else:
            dev = sd * (np.sqrt(0.5) * r.normal(size=(G, 1)) + np.sqrt(0.5) * ar1(r, (G, T), 0.8, 1.0))
        w = pop[:, None] * np.exp(dev); w = w / w.sum(0, keepdims=True)
        Xpc[k] = w * Xn[k][None, :] * G / pop[:, None]
    # ---- media response
    d = np.array([r.uniform(*DECAY[ch]) for ch in CH])
    slope = r.uniform(0.8, 1.3, K)
    if c["tv_shape"] == "s_shaped": slope[0] = r.uniform(1.8, 3.0)
    A = np.stack([adstock(Xpc[k], d[k]) for k in range(K)])
    if c["tv_adstock"] == "delayed":
        wsh, wsc = r.uniform(2, 3), r.uniform(2, 4); A[0] = adstock_delayed(Xpc[0], wsh, wsc)
    ecr = r.uniform(*SAT[c["sat"]], K); ec = ecr * A.reshape(K, -1).mean(1)
    H = np.stack([hill(A[k], ec[k], slope[k]) for k in range(K)])
    mult = np.ones((K, G))
    if c["hetero"] > 0:
        m = np.exp(r.normal(0, c["hetero"], G)); mult[0] = m / np.average(m, weights=pop)
    drift = 1 + c["tv_drift"] * (tt / tt.max() - 0.5)          # time-varying TV effectiveness
    media_share = r.uniform(0.15, 0.30)
    target = r.dirichlet(np.full(K, 4.0)) * media_share / (1 - media_share)
    Hm = H.copy(); Hm[0] = H[0] * drift[None, :]
    beta = target / np.array([np.average((mult[k][:, None] * Hm[k]).mean(1), weights=pop) for k in range(K)])
    Bgk = beta[:, None] * mult
    Mc = np.einsum("kg,kgt->gt", Bgk, Hm)
    # ---- baseline with price, promotion, distribution, events, macro, competitor, shocks
    promo = (r.uniform(size=(G, T)) < 0.06).astype(float)
    logp = ar1(r, (G, T), 0.9, 0.04) - 0.15 * promo
    elas = -r.uniform(1.5, 2.5)
    t_mid = r.uniform(0.2, 0.8, G)[:, None] * T; d0 = r.uniform(0.6, 0.9, G)[:, None]
    dist = d0 + (1 - d0) / (1 + np.exp(-(np.arange(T)[None, :] - t_mid) / 8))
    alpha = r.lognormal(0, 0.15, G); amp = 1 + 0.3 * r.normal(size=G)
    seas_g = 1 + amp[:, None] * (season - 1)[None, :]
    base = (alpha[:, None] * seas_g * (1 + EV @ ev_eff)[None, :] * np.exp(elas * logp) * dist ** 0.8 *
            (1 + 0.02 * macro - 0.02 * comp)[None, :] + 0.08 * promo)
    base = base + c["shock_sd"] * latent[None, :]
    # spend level: total media spend U(4%,10%) of revenue
    rev_pc = (base + Mc).mean()
    spend_ratio = r.uniform(0.04, 0.10); scale = spend_ratio * rev_pc / Xn.sum(0).mean()
    Xpc = Xpc * scale; ec = ec * scale
    sd_e = c["noise"] * rev_pc / np.sqrt(pop)
    Y = base + Mc + r.normal(size=(G, T)) * sd_e[:, None]
    roi_true = np.array([np.sum(pop[:, None] * Bgk[k][:, None] * Hm[k]) / np.sum(pop[:, None] * Xpc[k]) for k in range(K)])
    Zgeo = np.stack([logp, promo, np.log(dist)])               # observed geo-varying controls
    Znat = np.column_stack([macro, comp, EV])                  # observed national controls
    return dict(cfg=c, M=M, pop=pop, Xpc=Xpc, Y=Y, Zgeo=Zgeo, Znat=Znat, d=d, ec=ec, slope=slope, ecr=ecr,
                Bgk=Bgk, beta=beta, drift=drift, roi_true=roi_true, tv_adstock=c["tv_adstock"],
                delayed=(wsh, wsc) if c["tv_adstock"] == "delayed" else None, mult=mult, T=T, G=G)


def true_value(w, m, weeks=52):
    """True media contribution (last `weeks`, actual history) if channel k's spend is scaled by m_k."""
    K = len(CH); out = 0.0; pop = w["pop"]
    for k in range(K):
        x = w["Xpc"][k] * m[k]
        a = adstock_delayed(x, *w["delayed"]) if (k == 0 and w["delayed"] is not None) else adstock(x, w["d"][k])
        h = hill(a, w["ec"][k], w["slope"][k]) * (w["drift"][None, :] if k == 0 else 1.0)
        out += np.sum(pop[:, None] * w["Bgk"][k][:, None] * h[:, -weeks:])
    return out


def impute(w, channels=(0,)):
    X = w["Xpc"].copy(); pop = w["pop"]
    for k in channels:
        X[k] = (np.sum(pop[:, None] * X[k], 0) / pop.sum())[None, :].repeat(w["G"], 0)
    return X


# ======================================================================= estimation
def orth(A, rtol=1e-10):
    """Orthonormal basis of the column space of A, dropping numerically null directions."""
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > rtol * max(s[0], 1e-300)] if s.size else U[:, :0]


def identified(X, R, k, rtol=1e-9):
    """True if channel k keeps residual variation after the projection (same check for every arm)."""
    v = adstock(X[k], 0.5); r = R(v)
    return np.linalg.norm(r) > rtol * max(np.linalg.norm(v - v.mean()), 1e-300)


def resid_op(G, T, basis, Zgeo):
    """Projection off geo fixed effects, a common time basis (None = week fixed effects) and
    geo-varying controls.  Exact for a balanced panel (Frisch-Waugh)."""
    if basis is None:
        def f0(V):
            Vd = V - V.mean(-1, keepdims=True); return Vd - Vd.mean(-2, keepdims=True)
    else:
        # rank-aware orthonormal basis (v2 fix): a demeaned hat basis is rank deficient by one,
        # and a plain QR then returned an arbitrary extra direction that was also projected out
        Bc = basis - basis.mean(0, keepdims=True); Qb = orth(Bc)

        def f0(V):
            Vd = V - V.mean(-1, keepdims=True); vbar = Vd.mean(-2)
            return Vd - (vbar @ Qb @ Qb.T)[..., None, :]
    if Zgeo is None or len(Zgeo) == 0:
        return f0
    Zr = np.column_stack([f0(z).ravel() for z in Zgeo]); Qz = orth(Zr)

    def f(V):
        R = f0(V); flat = R.reshape(*R.shape[:-2], -1)
        flat = flat - (flat @ Qz) @ Qz.T
        return flat.reshape(R.shape)
    return f


def transform(X, th, K):
    d, lr, ls = th[:K], th[K:2 * K], th[2 * K:3 * K]
    H = np.empty_like(X); ec = np.empty(K)
    for k in range(K):
        a = adstock(X[k], d[k]); ec[k] = np.exp(lr[k]) * max(a.mean(), 1e-12); H[k] = hill(a, ec[k], np.exp(ls[k]))
    return H, ec


BOUNDS1 = [(0.0, 0.9), (np.log(0.1), np.log(10.0)), (np.log(0.5), np.log(3.0))]


def fit(X, Y, R, r, starts=3, init=None, maxiter=200):
    """Robyn-style estimator: multi-start L-BFGS-B over decay, half-saturation and Hill slope per
    channel; controls/time/geo profiled out; media coefficients by NNLS."""
    K = X.shape[0]; yr = R(Y).ravel()
    bounds = [BOUNDS1[0]] * K + [BOUNDS1[1]] * K + [BOUNDS1[2]] * K

    def obj(th):
        H, _ = transform(X, th, K); Hr = np.column_stack([R(H[k]).ravel() for k in range(K)])
        _, rn = nnls(Hr, yr); return rn ** 2
    x0s = [] if init is None else [np.asarray(init)]
    while len(x0s) < starts:
        x0s.append(np.array([r.uniform(lo, hi) for lo, hi in bounds]))
    best = None
    for x0 in x0s:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter))
        if best is None or res.fun < best.fun: best = res
    H, ec = transform(X, best.x, K)
    Hr = np.column_stack([R(H[k]).ravel() for k in range(K)]); beta, _ = nnls(Hr, yr)
    e = yr - Hr @ beta; n = len(yr); G, T = Y.shape
    XtXi = np.linalg.pinv(Hr.T @ Hr)
    se_ols = np.sqrt(np.diag(XtXi) * (e @ e) / max(n - K, 1))
    # week-clustered (common shocks hit every region in the same week)
    S = (Hr * e[:, None]).reshape(G, T, K).sum(0)               # (T, K) week scores
    se_cl = np.sqrt(np.maximum(np.diag(XtXi @ (S.T @ S) @ XtXi), 0))
    return dict(theta=best.x, d=best.x[:K], ec=ec, slope=np.exp(best.x[2 * K:]), beta=beta, H=H,
                se_ols=se_ols, se_cl=se_cl, sse=best.fun)


def roi_of(f, X, pop):
    K = X.shape[0]
    k_ = np.array([np.sum(pop[:, None] * f["H"][k]) / np.sum(pop[:, None] * X[k]) for k in range(K)])
    return f["beta"] * k_, f["se_ols"] * k_, f["se_cl"] * k_


def model_value(f, X, pop, m, weeks=52):
    out = 0.0
    for k in range(X.shape[0]):
        h = hill(adstock(X[k] * m[k], f["d"][k]), f["ec"][k], f["slope"][k])
        out += f["beta"][k] * np.sum(pop[:, None] * h[:, -weeks:])
    return out


def best_mix(value, w_k, lo=0.7, hi=1.3):
    K = len(w_k); cons = [{"type": "eq", "fun": lambda m: np.sum(m * w_k) - np.sum(w_k)}]
    best = None
    for x0 in (np.ones(K), np.clip(1 + 0.2 * np.sign(np.arange(K) - 1.5), lo, hi)):
        x0 = x0 * np.sum(w_k) / np.sum(x0 * w_k)
        res = minimize(lambda m: -value(m), x0, method="SLSQP", bounds=[(lo, hi)] * K, constraints=cons,
                       options=dict(maxiter=200, ftol=1e-10))
        if best is None or res.fun < best.fun: best = res
    return best.x
