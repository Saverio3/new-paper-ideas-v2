"""Pilot 4 - Advertising without borders: cross-region spillovers in geo MMM and geo experiments.
See DESIGN.md (pre-registered).  Run: python pilots.py --reps 200 --chunk i --nchunks n"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize
import mmm_core as mc
from runner import main

CH = ["facebook_S", "tv_S"]; SP = 0                        # regional digital spills; TV does not
SPEC = {"theta": [0.0, 0.3, 0.6], "targeting": ["random", "clustered"], "T": [104, 156], "noise": [0.05]}


def rownorm(W):
    s = W.sum(1, keepdims=True); return np.where(s > 0, W / np.maximum(s, 1e-12), 0)


def weights(M):
    D, A, pop, G = M["D"], M["A"], M["pop"], M["G"]
    grav = np.where((D > 0) & (D < 0.45), pop[None, :] * np.exp(-D / 0.15), 0.0)
    knn = np.zeros((G, G))
    for i in range(G): knn[i, np.argsort(D[i])[1:5]] = 1
    return dict(gravity=rownorm(grav), contiguity=rownorm(A), knn4=rownorm(knn))


def value_and_grad(s, W, theta, d, ec, beta, pop):
    S = np.eye(len(s)) + theta * W
    u = S @ s / (1 - d); v = np.sum(pop * beta * mc.hill(u, ec))
    gr = S.T @ (pop * beta * ec / (u + ec) ** 2) / (1 - d)
    return v, gr


def best_geo_plan(W, theta, d, ec, beta, pop, cur, lo=0.5, hi=1.5):
    cons = [{"type": "eq", "fun": lambda s: np.sum(pop * s) - np.sum(pop * cur), "jac": lambda s: pop}]
    fun = lambda s: tuple(-x for x in value_and_grad(s, W, theta, d, ec, beta, pop))
    res = minimize(fun, cur.copy(), jac=True, method="SLSQP", bounds=list(zip(lo * cur, hi * cur)),
                   constraints=cons, options=dict(maxiter=300, ftol=1e-12))
    return res.x


def contrib(X, W, theta, d, ec, beta, pop):
    e = X + theta * (W @ X); return pop[:, None] * beta * mc.hill(mc.adstock(e, d), ec)


def spill(r, theta, targeting, T, noise):
    M = mc.geo_map(r, 40); G, pop = M["G"], M["pop"]; Ws = weights(M); Wt = Ws["gravity"]

    def expose(X):
        X = X.copy(); X[SP] = X[SP] + theta * (Wt @ X[SP]); return X
    g = mc.geo_panel(r, M, T, CH, [0.5, 0.15], noise=noise, spatial_dev=0.8 if targeting == "clustered" else 0.0,
                     expose=expose)
    x = g["Xpc"][SP][:, -52:]; full = g["Xpc"][SP]
    dT, ecT, bT = g["d"][SP], g["ec"][SP], g["beta"][SP]
    # ---------- truth (last 52 weeks, actual history)
    base_true = contrib(full, Wt, theta, dT, ecT, bT, pop)[:, -52:].sum()
    nat_true = contrib(full * 1.1, Wt, theta, dT, ecT, bT, pop)[:, -52:].sum() - base_true
    e_true = full + theta * (Wt @ full)
    own_true = np.sum(pop[:, None] * bT * (mc.hill(mc.adstock(e_true + 0.1 * full, dT), ecT) - mc.hill(mc.adstock(e_true, dT), ecT))[:, -52:])
    cur = g["cur"][SP]
    s_opt = best_geo_plan(Wt, theta, dT, ecT, bT, pop, cur)
    v_true = lambda s: value_and_grad(s, Wt, theta, dT, ecT, bT, pop)[0]
    v_opt, v_cur = v_true(s_opt), v_true(cur)
    R = mc.panel_resid_op(T)
    fits = {"local_only": mc.fit_geo_pooled(g["Xpc"], g["Y"], R, r, starts=4)}
    for name, W in Ws.items():
        ex = dict(bounds=[(0.0, 2.0)], apply=(lambda W_: (lambda X, p: np.concatenate([(X[SP] + p[0] * (W_ @ X[SP]))[None], X[1:]])))(W))
        fits[f"slx_{name}"] = mc.fit_geo_pooled(g["Xpc"], g["Y"], R, r, starts=4, extra=ex)
    sel = min(["slx_gravity", "slx_contiguity", "slx_knn4"], key=lambda k: fits[k]["sse"])
    fits["slx_selected"] = fits[sel]
    out = {}
    for name, f in fits.items():
        W = np.zeros((G, G)) if name == "local_only" else Ws[{"slx_gravity": "gravity", "slx_contiguity": "contiguity",
                                                            "slx_knn4": "knn4"}[name if name != "slx_selected" else sel]]
        th = 0.0 if name == "local_only" else float(f["extra"][0])
        d, ec, b = f["d"][SP], f["ec"][SP], f["beta"][SP]
        base = contrib(full, W, th, d, ec, b, pop)[:, -52:].sum()
        nat = contrib(full * 1.1, W, th, d, ec, b, pop)[:, -52:].sum() - base
        e = full + th * (W @ full)
        own = np.sum(pop[:, None] * b * (mc.hill(mc.adstock(e + 0.1 * full, d), ec) - mc.hill(mc.adstock(e, d), ec))[:, -52:])
        s = best_geo_plan(W, th, d, ec, b, pop, cur)
        out[name] = dict(nat_effect_err_pct=100 * (nat / nat_true - 1), nat_effect_abs_err_pct=100 * abs(nat / nat_true - 1),
                         own_effect_abs_err_pct=100 * abs(own / own_true - 1), theta_hat=th,
                         regret_pct=100 * (v_opt - v_true(s)) / v_opt,
                         gain_captured_pct=100 * (v_true(s) - v_cur) / max(v_opt - v_cur, 1e-12),
                         picked_true_W=float(name == "slx_selected" and sel == "slx_gravity") if name == "slx_selected" else np.nan)
    # ---------- geo lift tests (noise-free steady state: pure design bias)
    lift_all = v_true(cur * 1.5) - v_cur; iroas_true = lift_all / np.sum(pop * 0.5 * cur)
    for name, treated in [("experiment_random", r.permutation(G) < G // 2),
                          ("experiment_block", M["P"][:, 0] < np.median(M["P"][:, 0]))]:
        s1 = cur * np.where(treated, 1.5, 1.0)
        S = np.eye(G) + theta * Wt
        dy = pop * bT * (mc.hill(S @ s1 / (1 - dT), ecT) - mc.hill(S @ cur / (1 - dT), ecT))
        lt = dy[treated].sum() / pop[treated].sum(); lc = dy[~treated].sum() / pop[~treated].sum()
        iroas = (lt - lc) * pop[treated].sum() / np.sum(pop[treated] * 0.5 * cur[treated])
        out[name] = dict(exp_iroas_bias_pct=100 * (iroas / iroas_true - 1))
    return out


if __name__ == "__main__":
    main("spillovers", spill, SPEC, "local_only")
