"""Pilot 1 - When geography misleads: spatial pooling of regional media effects.
See DESIGN.md (pre-registered).  Run: python pilots.py --reps 200 --chunk i --nchunks n"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
import mmm_core as mc
from runner import main

CH = ["tv_S", "facebook_S", "search_S"]; FOCUS = 1          # regional digital channel is the decision channel
SPEC = {"pattern": ["null", "smooth", "cluster", "scattered", "mixed"], "hetero": [0.25, 0.5],
        "T": [104, 156], "noise": [0.05, 0.10]}


def pattern_field(r, M, pattern):
    P, G = M["P"], M["G"]
    if pattern == "null": return np.zeros(G)
    if pattern == "smooth": z = mc.gp_field(r, P, 0.35)[:, 0]
    elif pattern == "scattered": z = r.normal(size=G)
    elif pattern == "mixed": z = (mc.gp_field(r, P, 0.35)[:, 0] + r.normal(size=G)) / np.sqrt(2)
    else:                                                    # 2 hot clusters
        z = np.zeros(G)
        for _ in range(2):
            c = r.uniform(0.15, 0.85, 2); z += (np.linalg.norm(P - c, axis=1) < 0.22)
        z = (z > 0).astype(float)
        if z.std() == 0: z[r.integers(G)] = 1
    return (z - z.mean()) / z.std()


def geo_slopes(f, g, R):
    """Per-geo focus-channel slopes at the estimated (shared) transforms; other channels
    pooled; geo & week fixed effects; heteroskedastic (geo-specific variance) sandwich."""
    H = f["H"]; K, G, T = H.shape
    cols = [R(H[k]).ravel() for k in range(K) if k != FOCUS]
    for j in range(G):
        V = np.zeros((G, T)); V[j] = H[FOCUS, j]; cols.append(R(V).ravel())
    Z = np.column_stack(cols); y = R(g["Y"]).ravel()
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None); e = (y - Z @ coef).reshape(G, T)
    s2 = (e ** 2).sum(1) / (T - 1 - 1)                       # per-geo residual variance
    ZtZi = np.linalg.pinv(Z.T @ Z); w = np.repeat(s2, T)
    cov = ZtZi @ (Z.T * w) @ Z @ ZtZi
    p = K - 1
    return coef[p:], cov[p:, p:]


def leroux(b, V, A, rho_fixed=None):
    """Empirical-Bayes (REML) Leroux CAR prior b ~ N(mu, tau^2 Q(rho)^-1),
    Q = rho (D - A) + (1 - rho) I.  rho_fixed=0 gives the exchangeable model."""
    G = len(b); Dm = np.diag(A.sum(1)); one = np.ones(G)
    Q = lambda rho: rho * (Dm - A) + (1 - rho) * np.eye(G)

    def unpack(p):
        tau2 = np.exp(p[0]); rho = rho_fixed if rho_fixed is not None else 1 / (1 + np.exp(-p[1])); return tau2, rho

    def nll(p):
        tau2, rho = unpack(p)
        S = V + tau2 * np.linalg.inv(Q(rho)); sign, ld = np.linalg.slogdet(S)
        Si = np.linalg.inv(S); a = one @ Si @ one; mu = (one @ Si @ b) / a; e = b - mu
        return 0.5 * (ld + e @ Si @ e + np.log(a))
    v0 = np.var(b)
    starts = [[np.log(max(v0 * f, 1e-10)), l] for f in (0.05, 0.5) for l in ([0.0] if rho_fixed is not None else (-2.0, 2.0))]
    best = min((minimize(nll, s, method="L-BFGS-B", bounds=[(np.log(v0 * 1e-6 + 1e-12), np.log(v0 * 10 + 1e-12)), (-6, 6)][:len(s)])
                for s in starts), key=lambda r_: r_.fun)
    tau2, rho = unpack(best.x)
    Vi = np.linalg.inv(V); P = Q(rho) / tau2
    S = V + tau2 * np.linalg.inv(Q(rho)); Si = np.linalg.inv(S); mu = (one @ Si @ b) / (one @ Si @ one)
    post_cov = np.linalg.inv(Vi + P); post = post_cov @ (Vi @ b + P @ (mu * one))
    return post, np.sqrt(np.diag(post_cov)), tau2, rho


def spatial(r, pattern, hetero, T, noise):
    M = mc.geo_map(r, 40); G, pop, A = M["G"], M["pop"], M["A"]
    z = pattern_field(r, M, pattern)
    m = np.exp(hetero * z); m = m / np.average(m, weights=pop)
    mult = np.ones((len(CH), G)); mult[FOCUS] = m
    g = mc.geo_panel(r, M, T, CH, [0.4, 0.4, 0.4], beta_mult=mult, noise=noise)
    R = mc.panel_resid_op(T)
    f = mc.fit_geo_pooled(g["Xpc"], g["Y"], R, r, starts=4)
    b, V = geo_slopes(f, g, R)
    Vd = np.diag(np.diag(V)); sd = np.sqrt(np.diag(V)); one = np.ones(G)
    Vi = np.linalg.inv(V)
    est = {"independent": (b, sd)}
    mu = (one @ Vi @ b) / (one @ Vi @ one); est["global_pool"] = (mu * one, np.full(G, np.sqrt(1 / (one @ Vi @ one))))
    pe, se_e, *_ = leroux(b, V, A, rho_fixed=0.0); est["exchangeable_eb"] = (pe, se_e)
    pl, se_l, tau2, rho = leroux(b, V, A); est["leroux_eb"] = (pl, se_l)
    lam = np.median(1 / np.diag(V)); L = np.diag(A.sum(1)) - A                # the original pilot's fixed penalty
    Pc = np.linalg.inv(Vi + lam * L); est["fixed_spatial_ridge"] = (Pc @ Vi @ b, np.sqrt(np.diag(Pc)))
    beta_true = g["Bgk"][FOCUS]
    x = g["Xpc"][FOCUS]
    Htrue = mc.hill(mc.adstock(x, g["d"][FOCUS]), g["ec"][FOCUS])
    roi_true = beta_true * Htrue.sum(1) / x.sum(1)              # geo ROI (scale-free, decision relevant)
    kH = f["H"][FOCUS].sum(1) / x.sum(1)
    dT, ecT = g["d"][FOCUS], g["ec"][FOCUS]; dH, ecH = f["d"][FOCUS], f["ec"][FOCUS]
    cur = g["cur"][FOCUS]
    V_ = lambda s: np.sum(pop * mc.steady(s, dT, ecT, beta_true))
    s_opt = mc.allocate(beta_true, dT, ecT, cur, w=pop); v_opt, v_cur = V_(s_opt), V_(cur)
    out = {}
    for name, (bh, se) in est.items():
        s = mc.allocate(np.maximum(bh, 0), dH, ecH, cur, w=pop); v = V_(s)
        rho_s = spearmanr(bh, beta_true)[0] if pattern != "null" and np.std(bh) > 1e-12 else np.nan
        roi = bh * kH; roi_se = se * kH
        out[name] = dict(roi_rmse_rel=100 * np.sqrt(np.mean((roi - roi_true) ** 2)) / roi_true.mean(),
                         rank_corr=rho_s,
                         cover90=float(np.mean(np.abs(roi - roi_true) <= 1.645 * roi_se)),
                         regret_pct=100 * (v_opt - v) / v_opt,
                         gain_captured_pct=100 * (v - v_cur) / max(v_opt - v_cur, 1e-12),
                         rho_hat=rho if name == "leroux_eb" else np.nan)
    return out


if __name__ == "__main__":
    main("spatial", spatial, SPEC, "independent")
