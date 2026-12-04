"""Geography Trap - main simulation study (least-squares, Robyn-style estimator).
See DESIGN.md (pre-registered).  Run: python study.py --reps R --chunk i --nchunks n"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import gt_core as gc
from runner import main

# Core grid + one-at-a-time stress conditions (each stress at tv_dev 0.15 and 0.4, T = 156)
CORE = [dict(cond="core", tv_dev=v, T=T) for v in (0.0, 0.15, 0.4, 0.8) for T in (104, 156)]
STRESS = {"s_shaped_tv": dict(tv_shape="s_shaped"), "delayed_adstock_tv": dict(tv_adstock="delayed"),
          "demand_timed_tv": dict(demand_timed=0.8), "time_varying_tv": dict(tv_drift=-0.6),
          "strong_heterogeneity": dict(hetero=0.6), "high_noise": dict(noise=0.10), "few_regions_12": dict(G=12),
          "many_regions_80": dict(G=80), "two_national_channels": dict(n_national=2),
          "real_regional_delivery": dict(delivery="real"), "shallow_saturation": dict(sat="shallow"),
          "deep_saturation": dict(sat="deep"), "no_demand_shock": dict(shock_sd=0.0),
          "strong_search_endogeneity": dict(search_endog=0.8)}
SCEN = CORE + [dict(cond=k, tv_dev=v, T=156, **kw) for k, kw in STRESS.items() for v in (0.15, 0.4)]
SPEC = {"scen": list(range(len(SCEN)))}
TIME = {"fe": None, "k4": 4, "k13": 13, "fourier": "fourier"}


def time_basis(w, spec):
    T = w["T"]; tt = np.arange(T) / 52.0
    if spec is None: return None
    nat = w["Znat"]
    if spec == "fourier":
        return np.column_stack([tt, gc.fourier(T, 3), nat])
    return np.column_stack([gc.hat_basis(T, spec), nat])


def one(r, scen):
    s = dict(SCEN[scen]); cond = s.pop("cond")
    w = gc.world(r, **s); pop, G, T = w["pop"], w["G"], w["T"]
    K = len(gc.CH); nat_idx = (0,) if w["cfg"]["n_national"] == 1 else (0, 1)
    Xobs, Ximp = w["Xpc"], gc.impute(w, nat_idx)
    wk = np.array([np.sum(pop[:, None] * Xobs[k][:, -52:]) for k in range(K)])
    v_cur = gc.true_value(w, np.ones(K))
    m_opt = gc.best_mix(lambda m: gc.true_value(w, m), wk); v_opt = gc.true_value(w, m_opt)
    rt = w["roi_true"]; out = {}

    def record(name, f, X, extra=None):
        if f is None:                                                  # not identified
            out[name] = dict(identified=0.0); return
        roi, se_o, se_c = roi_of_safe(f, X)
        m = gc.best_mix(lambda mm: gc.model_value(f, X, pop, mm), wk)
        v = gc.true_value(w, m); promised = gc.model_value(f, X, pop, m) - gc.model_value(f, X, pop, np.ones(K))
        row = dict(identified=1.0,
                   tv_roi_err_pct=100 * (roi[0] / rt[0] - 1), tv_roi_abs_err_pct=100 * abs(roi[0] / rt[0] - 1),
                   tv_roi_hat=roi[0], tv_roi_true=rt[0],
                   ooh_roi_abs_err_pct=100 * abs(roi[1] / rt[1] - 1),
                   dig_roi_abs_err_pct=100 * np.mean(np.abs(roi[2:] / rt[2:] - 1)),
                   tv_cover90_ols=float(abs(roi[0] - rt[0]) <= 1.645 * se_o[0]),
                   tv_cover90_cluster=float(abs(roi[0] - rt[0]) <= 1.645 * se_c[0]),
                   tv_se_rel_ols=100 * se_o[0] / rt[0], tv_se_rel_cluster=100 * se_c[0] / rt[0],
                   regret_pct=100 * (v_opt - v) / v_cur, true_uplift_pct=100 * (v - v_cur) / v_cur,
                   promise_gap_pct=100 * (promised - (v - v_cur)) / v_cur,
                   tv_decay_err=f["d"][0] - (w["d"][0] if w["delayed"] is None else np.nan),
                   tv_slope_hat=f["slope"][0], tv_slope_true=w["slope"][0])
        if extra: row.update(extra)
        out[name] = row

    def roi_of_safe(f, X):
        return gc.roi_of(f, X, pop)

    fits = {}
    for lab, spec in TIME.items():
        B = time_basis(w, spec); R = gc.resid_op(G, T, B, w["Zgeo"])
        fits[f"observed_{lab}"] = gc.fit(Xobs, w["Y"], R, r)
        record(f"observed_{lab}", fits[f"observed_{lab}"], Xobs)
        hv = np.stack([R(gc.adstock(Ximp[k], 0.5)) for k in nat_idx])
        if np.max(np.abs(hv)) < 1e-9 * max(np.abs(Ximp[0]).max(), 1e-12):   # imputed media absorbed by time effects
            record(f"imputed_{lab}", None, Ximp)
        else:
            fits[f"imputed_{lab}"] = gc.fit(Ximp, w["Y"], R, r)
            record(f"imputed_{lab}", fits[f"imputed_{lab}"], Ximp)
    # stability: imputed_k4 and observed_k4 refit from fresh optimiser starts
    R4 = gc.resid_op(G, T, time_basis(w, 4), w["Zgeo"])
    for lab, X in (("imputed_k4", Ximp), ("observed_k4", Xobs)):
        for j in (2, 3):
            rr = np.random.default_rng(r.integers(2 ** 32)); f = gc.fit(X, w["Y"], R4, rr)
            roi, _, _ = gc.roi_of(f, X, pop)
            out[f"{lab}_seed{j}"] = dict(identified=1.0, tv_roi_err_pct=100 * (roi[0] / rt[0] - 1),
                                         tv_roi_abs_err_pct=100 * abs(roi[0] / rt[0] - 1))
    # national aggregate models with comparably flexible time controls
    yN = (np.sum(pop[:, None] * w["Y"], 0) / pop.sum())[None, :]
    XN = (np.sum(pop[None, :, None] * Xobs, 1) / pop.sum())[:, None, :]
    zN = np.column_stack([np.sum(pop[:, None] * z, 0) / pop.sum() for z in w["Zgeo"]])
    tt = np.arange(T) / 52.0; popN = np.array([pop.sum()])
    for lab, B in (("national_fourier", np.column_stack([tt, gc.fourier(T, 3), w["Znat"], zN])),
                   ("national_k13", np.column_stack([gc.hat_basis(T, 13), w["Znat"], zN]))):
        RN = gc.resid_op(1, T, B, None); f = gc.fit(XN, yN, RN, r)
        # national model evaluated on the regional world: same national-level curves applied per capita
        f_geo = dict(f, H=np.stack([gc.hill(gc.adstock(Xobs[k], f["d"][k]), f["ec"][k], f["slope"][k]) for k in range(K)]))
        roiN = f["beta"] * np.array([f["H"][k].sum() / XN[k].sum() for k in range(K)])
        seo = f["se_ols"] * roiN / np.maximum(f["beta"], 1e-12); sec = f["se_cl"] * roiN / np.maximum(f["beta"], 1e-12)
        m = gc.best_mix(lambda mm: gc.model_value(f_geo, Xobs, pop, mm), wk); v = gc.true_value(w, m)
        promised = gc.model_value(f_geo, Xobs, pop, m) - gc.model_value(f_geo, Xobs, pop, np.ones(K))
        out[lab] = dict(identified=1.0, tv_roi_err_pct=100 * (roiN[0] / rt[0] - 1), tv_roi_abs_err_pct=100 * abs(roiN[0] / rt[0] - 1),
                        tv_roi_hat=roiN[0], tv_roi_true=rt[0], ooh_roi_abs_err_pct=100 * abs(roiN[1] / rt[1] - 1),
                        dig_roi_abs_err_pct=100 * np.mean(np.abs(roiN[2:] / rt[2:] - 1)),
                        tv_cover90_ols=float(abs(roiN[0] - rt[0]) <= 1.645 * seo[0]),
                        tv_cover90_cluster=float(abs(roiN[0] - rt[0]) <= 1.645 * sec[0]),
                        tv_se_rel_ols=100 * seo[0] / rt[0], tv_se_rel_cluster=100 * sec[0] / rt[0],
                        regret_pct=100 * (v_opt - v) / v_cur, true_uplift_pct=100 * (v - v_cur) / v_cur,
                        promise_gap_pct=100 * (promised - (v - v_cur)) / v_cur)
    for row in out.values():
        row["available_gain_pct"] = 100 * (v_opt - v_cur) / v_cur
    return out


def labelled(r, scen):
    res = one(r, scen); c = SCEN[scen]
    for row in res.values():
        row.update(cond=c["cond"], tv_dev=c["tv_dev"], T=c["T"])
    return res


if __name__ == "__main__":
    main("geography-trap", labelled, SPEC, "observed_k4")
