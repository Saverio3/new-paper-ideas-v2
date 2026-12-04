"""Pilot 2 - The synthetic geography trap: national media imputed to regions by population.
See DESIGN.md (pre-registered).  Run: python pilots.py --reps 200 --chunk i --nchunks n"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize, nnls
import mmm_core as mc
from runner import main

CH = ["tv_S", "facebook_S", "search_S"]; TV = 0
SPEC = {"tv_dev": [0.0, 0.15, 0.4, 0.8], "hetero": [0.0, 0.3], "T": [104, 156], "noise": [0.05]}
LO, HI = 0.5, 1.5


def roi_geo(beta, d, ec, Xpc, pop):
    """National ROI per channel implied by pooled geo coefficients and the given media."""
    K = Xpc.shape[0]; out = np.empty(K)
    for k in range(K):
        h = mc.hill(mc.adstock(Xpc[k], d[k]), ec[k])
        out[k] = beta[k] * np.sum(pop[:, None] * h) / np.sum(pop[:, None] * Xpc[k])
    return out


def mix_value(fn, curK, m):
    return fn(m * curK)


def best_mix(fn, curK, wK):
    """Choose channel multipliers m (budget-neutral, LO<=m<=HI) maximising fn."""
    cons = [{"type": "eq", "fun": lambda m: np.sum(m * wK) - np.sum(wK)}]
    best = None
    for x0 in (np.ones(len(wK)), np.full(len(wK), 0.8) + 0.4 * (np.arange(len(wK)) == 0)):
        res = minimize(lambda m: -fn(m), x0, method="SLSQP", bounds=[(LO, HI)] * len(wK), constraints=cons)
        if best is None or res.fun < best.fun: best = res
    return best.x


def imputation(r, tv_dev, hetero, T, noise):
    M = mc.geo_map(r, 40); G, pop = M["G"], M["pop"]
    mult = np.ones((3, G)); mult[TV] = np.exp(r.normal(0, hetero, G)) if hetero > 0 else 1.0
    mult[TV] /= np.average(mult[TV], weights=pop)
    g = mc.geo_panel(r, M, T, CH, [tv_dev, 0.4, 0.4], beta_mult=mult, noise=noise)
    Xtrue = g["Xpc"]; Ximp = Xtrue.copy()
    Ximp[TV] = (np.sum(pop[:, None] * Xtrue[TV], 0) / pop.sum())[None, :].repeat(G, 0)   # population imputation
    # ------------- truth
    dT, ecT, BT = g["d"], g["ec"], g["Bgk"]
    roi_true = np.array([np.sum(pop[:, None] * BT[k][:, None] * mc.hill(mc.adstock(Xtrue[k], dT[k]), ecT[k])) /
                         np.sum(pop[:, None] * Xtrue[k]) for k in range(3)])
    curGK = g["cur"]                                              # (K, G) per-capita current spend
    wK = np.sum(pop[None, :] * curGK, 1)                          # national weekly spend per channel

    def true_value(m):
        return sum(np.sum(pop * mc.steady(m[k] * curGK[k], dT[k], ecT[k], BT[k])) for k in range(3))
    m_opt = best_mix(true_value, None, wK); v_opt = true_value(m_opt); v_cur = true_value(np.ones(3))

    out = {}
    knots13, knots4 = mc.hat_basis(T, 13), mc.hat_basis(T, 4)

    def record(name, roi, se_tv, value_fn, identified=True):
        if not identified:
            out[name] = dict(tv_identified=0.0, tv_roi_err_pct=np.nan, tv_roi_abs_err_pct=np.nan,
                             dig_roi_abs_err_pct=100 * np.mean(np.abs(roi[1:] / roi_true[1:] - 1)),
                             tv_cover90=np.nan, tv_se_rel_pct=np.nan, regret_pct=np.nan, promise_gap_pct=np.nan)
            return
        m = best_mix(value_fn, None, wK); v = true_value(m)
        promised = value_fn(m) - value_fn(np.ones(3))
        out[name] = dict(tv_identified=1.0, tv_roi_err_pct=100 * (roi[TV] / roi_true[TV] - 1),
                         tv_roi_abs_err_pct=100 * abs(roi[TV] / roi_true[TV] - 1),
                         dig_roi_abs_err_pct=100 * np.mean(np.abs(roi[1:] / roi_true[1:] - 1)),
                         tv_cover90=float(abs(roi[TV] - roi_true[TV]) <= 1.645 * se_tv) if np.isfinite(se_tv) else np.nan,
                         tv_se_rel_pct=100 * se_tv / roi_true[TV] if np.isfinite(se_tv) else np.nan,
                         regret_pct=100 * (v_opt - v) / v_opt,
                         promise_gap_pct=100 * (promised - (v - v_cur)) / v_cur)

    def geo_fit(X, basis):
        R = mc.panel_resid_op(T, basis); f = mc.fit_geo_pooled(X, g["Y"], R, r, starts=4)
        roi = roi_geo(f["beta"], f["d"], f["ec"], X, pop)
        kTV = roi[TV] / max(f["beta"][TV], 1e-12)
        curX = X[:, :, -52:].mean(2)
        vf = lambda m: sum(np.sum(pop * mc.steady(m[k] * curX[k], f["d"][k], f["ec"][k], f["beta"][k])) for k in range(3))
        hv = mc.hill(mc.adstock(X[TV], f["d"][TV]), f["ec"][TV])
        ident = np.linalg.norm(R(hv)) > 1e-6 * np.linalg.norm(hv - hv.mean())   # TV column survives the time effects?
        return f, roi, f["se"][TV] * kTV, vf, ident

    for name, X, basis in [("true_geo_fe", Xtrue, None), ("true_geo_knots13", Xtrue, knots13),
                           ("true_geo_knots4", Xtrue, knots4), ("imputed_fe", Ximp, None),
                           ("imputed_knots13", Ximp, knots13), ("imputed_knots4", Ximp, knots4)]:
        f, roi, se, vf, ident = geo_fit(X, basis); record(name, roi, se, vf, ident)

    # ------------- national aggregate model
    yN = np.sum(pop[:, None] * g["Y"], 0); XN = np.sum(pop[None, :, None] * Xtrue, 1)
    t = np.arange(T) / 52.0; C = np.column_stack([np.ones(T), t, mc.fourier(T)])
    fN = mc.fit_mmm(XN, yN, C, r=r, starts=6)
    roiN = fN["beta"] * fN["H"].sum(1) / XN.sum(1)
    seN = national_se(fN, XN, yN, C)[TV] * fN["H"][TV].sum() / XN[TV].sum()
    curN = XN[:, -52:].mean(1)
    vfN = lambda m: np.sum(mc.steady(m * curN, fN["d"], fN["ec"], fN["beta"]))
    record("national", roiN, seN, vfN)

    # ------------- proposed two-stage: geo model for regional media with week FE (absorbs TV),
    # then TV from the estimated national week effects
    R = mc.panel_resid_op(T)
    f1 = mc.fit_geo_pooled(Xtrue[1:], g["Y"], R, r, starts=4)
    contrib = np.einsum("k,kgt->gt", f1["beta"], f1["H"])
    wk = (np.sum(pop[:, None] * (g["Y"] - contrib), 0)) / pop.sum()   # national per-capita week effects
    xtv = XN[TV:TV + 1] / pop.sum()
    f2 = mc.fit_mmm(xtv, wk, C, r=r, starts=6)
    roi2 = np.empty(3)
    roi2[TV] = f2["beta"][0] * f2["H"][0].sum() / xtv[0].sum()
    roi2[1:] = roi_geo(f1["beta"], f1["d"], f1["ec"], Xtrue[1:], pop)
    se2 = national_se(f2, xtv, wk, C)[0] * f2["H"][0].sum() / xtv[0].sum()
    curX = Xtrue[:, :, -52:].mean(2)
    vf2 = lambda m: (pop.sum() * mc.steady(m[0] * curN[0] / pop.sum(), f2["d"][0], f2["ec"][0], f2["beta"][0]) +
                     sum(np.sum(pop * mc.steady(m[k] * curX[k], f1["d"][k - 1], f1["ec"][k - 1], f1["beta"][k - 1])) for k in (1, 2)))
    record("two_stage", roi2, se2, vf2)
    return out


def national_se(f, X, y, C):
    Q, _ = np.linalg.qr(C); Rf = lambda v: v - Q @ (Q.T @ v)
    Hr = np.column_stack([Rf(h) for h in f["H"]]); e = y - f["fitted"]
    n, p = Hr.shape[0], Hr.shape[1] + C.shape[1]
    return np.sqrt(np.diag(np.linalg.pinv(Hr.T @ Hr)) * (e @ e) / max(n - p, 1))


if __name__ == "__main__":
    main("imputation", imputation, SPEC, "true_geo_knots4")
