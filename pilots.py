"""Pilot 3 - Prediction vs decision: does better forecasting (ML) give better budget decisions?
See DESIGN.md (pre-registered).  Run: python pilots.py --reps 200 --chunk i --nchunks n"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
import mmm_core as mc
from runner import main

SPEC = {"baseline": ["simple", "complex"], "endog": [0.0, 0.5], "bounds": ["narrow", "wide"], "T": [156]}
BOUNDS = {"narrow": (0.7, 1.3), "wide": (0.3, 2.0)}
HOLD = 26; LAGS = 8; NCAND = 300


def lag_features(X, C):
    K, T = X.shape
    F = [np.vstack([np.r_[np.zeros(l), X[k, :T - l]] for l in range(LAGS + 1)]).T for k in range(K)]
    return np.hstack(F + [C[:, 1:]])                         # spend lags + controls (no constant)


def candidates(r, cur, lo, hi, n):
    out = [np.ones(len(cur))]; B = cur.sum()
    while len(out) < n:
        m = r.uniform(lo, hi, len(cur)); m = m * B / np.sum(m * cur)
        if np.all((m >= lo - 1e-9) & (m <= hi + 1e-9)): out.append(m)
    return np.array(out)


def ml(r, baseline, endog, bounds, T):
    g = mc.national_dgp(r, T=T, noise_cv=0.05, roi_sd=0.5, endog=endog, complex_base=(baseline == "complex"))
    X, y, C = g["X"], g["y"], g["C"]; K = X.shape[0]; tr = np.arange(T - HOLD); te = np.arange(T - HOLD, T)
    lo, hi = BOUNDS[bounds]; cur = g["cur"]
    cand = candidates(np.random.default_rng(r.integers(2**32)), cur, lo, hi, NCAND)
    true_up = np.array([np.sum(mc.steady(m * cur, g["d"], g["ec"], g["beta"])) for m in cand])
    true_up -= true_up[0]; media_now = np.sum(mc.steady(cur, g["d"], g["ec"], g["beta"]))
    Htr = np.vstack([mc.hill(mc.adstock(X[k], g["d"][k]), g["ec"][k]) for k in range(K)])[:, tr]
    roi_true = g["beta"] * Htr.sum(1) / X[:, tr].sum(1)
    out = {}

    def score(name, pred_te, roi_hat, pred_up):
        j = int(np.argmax(pred_up))
        out[name] = dict(holdout_mape=100 * np.mean(np.abs(pred_te - y[te]) / y[te]),
                         roi_abs_err_pct=100 * np.mean(np.abs(roi_hat / roi_true - 1)),
                         regret_pct=100 * (true_up.max() - true_up[j]) / media_now,
                         true_uplift_pct=100 * true_up[j] / media_now,
                         promise_gap_pct=100 * (pred_up[j] - true_up[j]) / media_now)

    # ---------------- MMMs (Robyn-style)
    t = C[:, 1]; cz = C[:, -1]
    Cflex = np.column_stack([C, cz ** 2, cz ** 3, cz * C[:, 2], cz * C[:, 3]])   # generic, not the true form
    for name, CC in [("mmm", C), ("mmm_flex_baseline", Cflex)]:
        f = mc.fit_mmm(X[:, tr], y[tr], CC[tr], r=r, starts=6)
        Hf = np.vstack([mc.hill(mc.adstock(X[k], f["d"][k]), f["ec"][k]) for k in range(K)])
        pred = CC @ f["gamma"] + f["beta"] @ Hf
        roi = f["beta"] * f["H"].sum(1) / X[:, tr].sum(1)
        up = np.array([np.sum(mc.steady(m * cur, f["d"], f["ec"], f["beta"])) for m in cand]); up -= up[0]
        score(name, pred[te], roi, up)

    # ---------------- ML on lagged spend + controls
    Fall = lag_features(X, C)
    mono = [1] * (K * (LAGS + 1)) + [0] * (C.shape[1] - 1)
    models = {"random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=1),
              "gbm": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=5, random_state=0),
              "gbm_monotone": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=5,
                                                            monotonic_cst=mono, random_state=0)}
    ctrl_rows = Fall[-52:, K * (LAGS + 1):]                    # last year's controls for scenario evaluation
    for name, mdl in models.items():
        mdl.fit(Fall[tr], y[tr]); pred_te = mdl.predict(Fall[te])
        base_tr = mdl.predict(Fall[tr]); roi = np.empty(K)
        for k in range(K):
            X0 = X.copy(); X0[k] = 0; roi[k] = (base_tr - mdl.predict(lag_features(X0, C)[tr])).sum() / X[k, tr].sum()
        # steady-state plan value: every lag equals the plan, averaged over last year's controls
        rows = np.vstack([np.hstack([np.repeat(m * cur, LAGS + 1)[None, :].repeat(len(ctrl_rows), 0), ctrl_rows]) for m in cand])
        pv = mdl.predict(rows).reshape(len(cand), -1).mean(1); up = pv - pv[0]
        score(name, pred_te, roi, up)
    return out


if __name__ == "__main__":
    main("machine-learning", ml, SPEC, "mmm")
