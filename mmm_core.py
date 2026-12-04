"""Shared engine for the five pilot studies (new-paper-ideas-v2).

Everything here is deliberately plain numpy/scipy so each pilot can be audited.
Conventions
  * geometric adstock (un-normalised, as in Robyn): a_t = x_t + d * a_{t-1}
  * Hill saturation with slope 1:  h(a) = a / (a + ec)
  * steady-state response to a constant weekly spend s:  beta * h(s / (1 - d))
  * channel contribution = beta * h(adstock(x)); beta >= 0 in every estimator
Real-data inputs (data/):
  * robyn_dt_simulated_weekly.csv  - Robyn's public demo data; its weekly spend paths
    (with realistic flighting: TV/OOH/print are dark in >50% of weeks) drive every DGP.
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
CHANNELS = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
# plausible carry-over ranges by channel type (weekly geometric decay)
DECAY_RANGE = {"tv_S": (0.5, 0.8), "ooh_S": (0.3, 0.6), "print_S": (0.2, 0.5),
               "facebook_S": (0.05, 0.35), "search_S": (0.0, 0.2)}


# ----------------------------------------------------------------- transforms
def adstock(x, d):
    """Geometric adstock along the last axis; d scalar."""
    return lfilter([1.0], [1.0, -float(d)], x, axis=-1)


def hill(a, ec):
    return a / (a + ec)


def steady(s, d, ec, beta):
    """Weekly steady-state contribution of constant weekly spend s (vectorised)."""
    return beta * hill(s / (1.0 - d), ec)


# ----------------------------------------------------------------- real data
@lru_cache(None)
def robyn():
    return pd.read_csv(DATA / "robyn_dt_simulated_weekly.csv")


def real_paths(r, T, channels=CHANNELS, jitter=0.15, budget_conc=4.0):
    """A random T-week window of Robyn's real spend paths, with mild weekly jitter so
    replications differ.  Each channel keeps its real flighting pattern but is rescaled
    to a budget share drawn from Dirichlet(budget_conc) (total mean weekly spend = 1 per
    channel on average), avoiding the 20x raw spend imbalance of the demo data.
    Returns (K x T spend, T competitor-sales control)."""
    df = robyn()
    start = int(r.integers(0, len(df) - T + 1))
    X = df[list(channels)].values[start:start + T].T.astype(float)
    X = X * np.exp(r.normal(0, jitter, X.shape))
    share = r.dirichlet(np.full(len(channels), budget_conc))
    X = X / X.mean(1, keepdims=True) * share[:, None] * len(channels)
    comp = df["competitor_sales_B"].values[start:start + T].astype(float)
    return X, comp


def fourier(T, n=2, period=52.18):
    t = np.arange(T)
    return np.column_stack([f(2 * np.pi * k * t / period) for k in range(1, n + 1) for f in (np.sin, np.cos)])


def ar1(r, T, phi, sd):
    e = r.normal(0, sd * np.sqrt(1 - phi ** 2), T)
    return lfilter([1.0], [1.0, -phi], e)


# ----------------------------------------------------------------- allocator
def allocate(beta, d, ec, cur, budget=None, lo=0.5, hi=1.5, w=None):
    """Maximise sum_k w_k * beta_k * h(s_k/(1-d_k), ec_k) s.t. sum_k w_k s_k = budget,
    lo*cur_k <= s_k <= hi*cur_k.  Exact water-filling on the Lagrange multiplier
    (the slope-1 Hill curve is concave, so the KKT solution is the optimum)."""
    beta = np.maximum(np.asarray(beta, float), 0); d = np.broadcast_to(np.asarray(d, float), beta.shape)
    ec = np.broadcast_to(np.asarray(ec, float), beta.shape); cur = np.asarray(cur, float)
    w = np.ones_like(cur) if w is None else np.asarray(w, float)
    budget = float(np.sum(w * cur)) if budget is None else budget
    L, H = lo * cur, hi * cur

    def s_of(lam):
        u = np.sqrt(np.maximum(beta * ec / ((1 - d) * lam), 0)) - ec
        return np.clip(u * (1 - d), L, H)

    a, b = 1e-14, 1e6
    for _ in range(200):
        m = np.sqrt(a * b)
        if np.sum(w * s_of(m)) > budget: a = m
        else: b = m
    s = s_of(np.sqrt(a * b))
    gap = budget - np.sum(w * s)                      # tiny residual: spread proportionally to slack
    slack = (H - s) if gap > 0 else (s - L)
    if abs(gap) > 1e-12 and np.sum(w * slack) > 0:
        s = s + np.sign(gap) * slack * abs(gap) / np.sum(w * slack)
    return s


# ----------------------------------------------------------------- national DGP
def national_dgp(r, T=156, noise_cv=0.05, roi_sd=0.5, endog=0.0, complex_base=False, latent_sd=0.02):
    """Weekly national MMM with real spend flighting.
    truth: decay, ec, beta per channel; baseline with trend, yearly seasonality,
    competitor control, latent demand AR(1) (unobserved). endog>0 makes facebook &
    search spend follow latent demand (spend chases sales). complex_base adds a
    non-linear control effect and a season x control interaction that a standard
    MMM baseline cannot represent."""
    X, comp = real_paths(r, T)
    K = len(CHANNELS)
    latent = ar1(r, T, 0.7, 1.0)
    if endog > 0:
        for k in (3, 4):
            f = np.exp(endog * latent); X[k] = X[k] * f / f.mean()
    d = np.array([r.uniform(*DECAY_RANGE[c]) for c in CHANNELS])
    A = np.vstack([adstock(X[k], d[k]) for k in range(K)])
    ec = r.uniform(0.5, 1.5, K) * A.mean(1)
    H = hill(A, ec[:, None])
    rbar = r.uniform(1.5, 3.0)                         # average revenue per unit spend
    roi = rbar * np.exp(r.normal(0, roi_sd, K) - roi_sd ** 2 / 2) if roi_sd > 0 else np.full(K, rbar)
    beta = roi * X.sum(1) / H.sum(1)
    M = beta @ H
    share = r.uniform(0.15, 0.30)                      # media share of revenue
    B0 = M.mean() * (1 - share) / share
    t = np.arange(T) / 52.0
    F = fourier(T)
    cz = (comp - comp.mean()) / comp.std()
    base = 1 + 0.05 * t + F @ np.array([0.08, 0.04, 0.03, -0.02]) - 0.04 * cz + latent_sd * latent
    if complex_base:
        base = base + 0.06 * np.tanh(2 * cz) * F[:, 0] + 0.05 * (cz > 0.8) - 0.04 * np.exp(-((t - t.mean()) / 0.3) ** 2)
    y = B0 * base + M + r.normal(0, noise_cv * (B0 + M.mean()), T)
    C = np.column_stack([np.ones(T), t, F, cz])        # what a modeller observes as controls
    cur = X[:, -52:].mean(1)
    return dict(X=X, y=y, C=C, comp=cz, d=d, ec=ec, beta=beta, roi=roi, cur=cur, M=M, B0=B0, latent=latent)


# ----------------------------------------------------------------- national estimator
def _resid_op(C):
    Q, _ = np.linalg.qr(C)
    return lambda v: v - Q @ (Q.T @ v)


def fit_mmm(X, y, C, r=None, starts=8, init=None, ec_bounds=(0.1, 5.0), d_hi=0.9, maxiter=200):
    """Robyn-style estimator: search decay & half-saturation per channel; given those,
    controls are profiled out (Frisch-Waugh) and media betas solved by NNLS.
    Multi-start L-BFGS-B over the 2K transformation hyper-parameters."""
    K, T = X.shape
    R = _resid_op(C); yr = R(y)
    bounds = [(0.0, d_hi)] * K + [(np.log(ec_bounds[0]), np.log(ec_bounds[1]))] * K

    def build(th):
        d = th[:K]; H = np.empty_like(X); ec = np.empty(K)
        for k in range(K):
            a = adstock(X[k], d[k]); ec[k] = np.exp(th[K + k]) * max(a.mean(), 1e-12); H[k] = hill(a, ec[k])
        return H, ec

    def obj(th):
        H, _ = build(th); Hr = np.column_stack([R(h) for h in H]); _, rn = nnls(Hr, yr); return rn ** 2

    rr = r if r is not None else np.random.default_rng(0)
    x0s = [] if init is None else [np.asarray(init)]
    for _ in range(starts - len(x0s)):
        x0s.append(np.array([rr.uniform(lo, hi) for lo, hi in bounds]))
    best = None
    for x0 in x0s:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter))
        if best is None or res.fun < best.fun: best = res
    H, ec = build(best.x)
    Hr = np.column_stack([R(h) for h in H]); beta, _ = nnls(Hr, yr)
    gamma = np.linalg.lstsq(C, y - beta @ H, rcond=None)[0]
    fitted = C @ gamma + beta @ H
    return dict(theta=best.x, d=best.x[:K], ec=ec, beta=beta, gamma=gamma, fitted=fitted, H=H, sse=best.fun)


def block_bootstrap_y(r, fit, y, block=8):
    """Residual moving-block bootstrap replicate of y."""
    e = y - fit["fitted"]; T = len(y); out = np.empty(T); i = 0
    while i < T:
        s = int(r.integers(0, T - block + 1)); n = min(block, T - i); out[i:i + n] = e[s:s + n]; i += n
    return fit["fitted"] + out


# ----------------------------------------------------------------- geography
def geo_map(r, G=40, max_edge=0.38):
    """Irregular map: best-candidate points in the unit square, Delaunay adjacency
    (long hull edges removed), log-normal populations (CV ~0.9, calibrated to the
    26-region public sample media dataset)."""
    pts = [r.uniform(0, 1, 2)]
    while len(pts) < G:
        cand = r.uniform(0, 1, (12, 2)); P = np.array(pts)
        dmin = np.min(np.linalg.norm(cand[:, None] - P[None], axis=2), axis=1); pts.append(cand[np.argmax(dmin)])
    P = np.array(pts); D = np.linalg.norm(P[:, None] - P[None], axis=2)
    A = np.zeros((G, G)); tri = Delaunay(P)
    for s in tri.simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = s[i], s[j]
                if D[a, b] <= max_edge: A[a, b] = A[b, a] = 1
    for g in range(G):                                 # never leave an island
        if A[g].sum() == 0:
            j = np.argsort(D[g])[1]; A[g, j] = A[j, g] = 1
    pop = r.lognormal(0, 0.8, G); pop = pop / pop.mean()
    return dict(P=P, D=D, A=A, pop=pop, G=G)


def gp_field(r, P, length=0.35, n=1):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    Kc = np.exp(-(D / length) ** 2 / 2) + 1e-8 * np.eye(len(P))
    Lc = np.linalg.cholesky(Kc)
    z = Lc @ r.normal(size=(len(P), n))
    return z / z.std(axis=0, keepdims=True)


# ----------------------------------------------------------------- geo panel helpers
def hat_basis(T, every):
    """Piecewise-linear (hat) time basis with knots every `every` weeks (common to all geos)."""
    knots = np.arange(0, T + every, every); knots = knots[knots <= T - 1 + every]
    t = np.arange(T)[:, None]; k = knots[None, :]
    B = np.maximum(0, 1 - np.abs(t - k) / every)
    B = B[:, B.sum(0) > 0]
    return B


def panel_resid_op(T, basis=None):
    """Returns f(V) that projects V (..., G, T) off geo fixed effects and a common time
    basis.  basis=None means full time fixed effects (two-way within transform).
    Exact for a balanced panel because demeaned common-time columns are orthogonal to
    the geo dummies."""
    if basis is None:
        def f(V):
            Vd = V - V.mean(-1, keepdims=True); return Vd - Vd.mean(-2, keepdims=True)
        return f
    Bc = basis - basis.mean(0, keepdims=True)
    Q, _ = np.linalg.qr(Bc)

    def f(V):
        Vd = V - V.mean(-1, keepdims=True); vbar = Vd.mean(-2)
        return Vd - (vbar @ Q @ Q.T)[..., None, :]
    return f


def geo_transform(Xpc, d, lr):
    """Xpc: (K, G, T) per-capita media; d, lr arrays of length K -> (H, ec)."""
    K = Xpc.shape[0]; H = np.empty_like(Xpc); ec = np.empty(K)
    for k in range(K):
        a = adstock(Xpc[k], d[k]); ec[k] = np.exp(lr[k]) * max(a.mean(), 1e-12); H[k] = hill(a, ec[k])
    return H, ec


def fit_geo_pooled(Xpc, Ypc, resid, r, starts=6, extra=None, maxiter=150, ec_bounds=(0.1, 5.0)):
    """Shared-transform, pooled-beta geo model (Meridian-like structure, least squares).
    extra: optional dict(n=..., bounds=[...], apply=fn(Xpc, params)->Xpc) for additional
    non-linear parameters inside the exposure (used for spillovers)."""
    K = Xpc.shape[0]; yr = resid(Ypc).ravel()
    nb = [(0.0, 0.9)] * K + [(np.log(ec_bounds[0]), np.log(ec_bounds[1]))] * K
    if extra: nb = nb + extra["bounds"]

    def build(th):
        Xe = extra["apply"](Xpc, th[2 * K:]) if extra else Xpc
        return geo_transform(Xe, th[:K], th[K:2 * K])

    def obj(th):
        H, _ = build(th); Hr = np.column_stack([resid(H[k]).ravel() for k in range(K)])
        _, rn = nnls(Hr, yr); return rn ** 2

    best = None
    for _ in range(starts):
        x0 = np.array([r.uniform(lo, hi) for lo, hi in nb])
        res = minimize(obj, x0, method="L-BFGS-B", bounds=nb, options=dict(maxiter=maxiter))
        if best is None or res.fun < best.fun: best = res
    H, ec = build(best.x)
    Hr = np.column_stack([resid(H[k]).ravel() for k in range(K)])
    beta, _ = nnls(Hr, yr)
    e = yr - Hr @ beta
    n, p = Hr.shape
    XtX = np.linalg.pinv(Hr.T @ Hr)
    se = np.sqrt(np.diag(XtX) * (e @ e) / max(n - p, 1))
    return dict(theta=best.x, d=best.x[:K], ec=ec, beta=beta, se=se, H=H, sse=best.fun, extra=best.x[2 * K:])


# ----------------------------------------------------------------- geo panel DGP
def geo_panel(r, M, T, channels, dev_sd, beta_mult=None, noise=0.05, media_share=0.20,
              spatial_dev=0.0, dev_rho=0.8, static_frac=0.5, shock_sd=0.02, amp_sd=0.3, expose=None):
    """Regional weekly panel driven by real national spend paths.
    Per-capita media x_gkt = N_kt * share_gkt / pop_g where regional shares deviate from
    population shares by log-deviations with sd dev_sd[k] (half static, half AR(1)
    dynamic; optionally spatially correlated).  Calibration: in the 26-region public sample
    media dataset the sd of log regional-share deviations ranges from ~0 (email) through
    0.17 (social/affiliate) to 0.8 (paid video).
    Outcome per capita: y_gt = alpha_g * s_t + shock_t + sum_k beta_gk h(adstock(x_gkt)) + e_gt,
    e_gt ~ N(0, (noise*(1+media))^2 / pop_g)."""
    G, pop = M["G"], M["pop"]; K = len(channels)
    Xn, _ = real_paths(r, T, channels)
    Lgp = None
    if spatial_dev > 0:
        Dm = M["D"]; Kc = np.exp(-(Dm / 0.35) ** 2 / 2) + 1e-6 * np.eye(G); Lgp = np.linalg.cholesky(Kc)

    def field(n):
        z = r.normal(size=(G, n))
        if Lgp is not None:
            z = np.sqrt(spatial_dev) * (Lgp @ r.normal(size=(G, n))) / np.sqrt(np.mean(np.diag(Lgp @ Lgp.T))) + np.sqrt(1 - spatial_dev) * z
        return z

    Xpc = np.empty((K, G, T))
    for k in range(K):
        sd = dev_sd[k]
        if sd > 0:
            stat = np.sqrt(static_frac) * field(1)
            innov = field(T) * np.sqrt(1 - dev_rho ** 2)
            dyn = lfilter([1.0], [1.0, -dev_rho], innov, axis=1)
            dev = sd * (stat + np.sqrt(1 - static_frac) * dyn)
        else:
            dev = np.zeros((G, T))
        w = pop[:, None] * np.exp(dev); w = w / w.sum(0, keepdims=True)
        Xpc[k] = w * Xn[k][None, :] * G / pop[:, None]        # sum_g pop_g x_gkt = G * N_kt
    d = np.array([r.uniform(*DECAY_RANGE[c]) for c in channels])
    Xexp = Xpc if expose is None else expose(Xpc)                # e.g. cross-region spillover of exposure
    A = np.stack([adstock(Xexp[k], d[k]) for k in range(K)])
    ec = r.uniform(0.5, 1.5, K) * A.reshape(K, -1).mean(1)
    H = hill(A, ec[:, None, None])
    mult = np.ones((K, G)) if beta_mult is None else np.asarray(beta_mult)
    target = r.dirichlet(np.full(K, 4.0)) * media_share / (1 - media_share)
    beta = target / np.array([np.average((mult[k][:, None] * H[k]).mean(1), weights=pop) for k in range(K)])
    Bgk = beta[:, None] * mult
    Mc = np.einsum("kg,kgt->gt", Bgk, H)
    T_ = np.arange(T) / 52.0; F = fourier(T)
    season = 1 + 0.04 * T_ + F @ np.array([0.08, 0.04, 0.03, -0.02])
    shock = ar1(r, T, 0.7, shock_sd)
    alpha = r.lognormal(0, 0.15, G)
    amp = 1 + amp_sd * r.normal(size=G)                            # regional seasonal amplitude
    base = alpha[:, None] * (1 + amp[:, None] * (season - 1)[None, :]) + shock[None, :]
    sd_e = noise * (1 + media_share / (1 - media_share)) / np.sqrt(pop)
    Y = base + Mc + r.normal(size=(G, T)) * sd_e[:, None]
    cur = Xpc[:, :, -52:].mean(2)                               # (K, G) current per-capita weekly spend
    return dict(Xpc=Xpc, Xn=Xn, Y=Y, d=d, ec=ec, beta=beta, Bgk=Bgk, cur=cur, pop=pop, Mc=Mc, sd_e=sd_e,
                season=season, shock=shock)
