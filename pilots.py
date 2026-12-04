"""Pilot 5 - The optimiser's curse in MMM budget allocation, and an honest-uplift correction.
See DESIGN.md (pre-registered).  Run: python pilots.py --reps 200 --chunk i --nchunks n"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import mmm_core as mc
from runner import main

SPEC = {"T": [104, 156], "noise": [0.03, 0.08], "roi_sd": [0.0, 0.5], "bounds": ["30", "70"]}
NBOOT = 20; GATE = 0.9; NCAND = 400


def V(s, P):
    """Steady weekly media contribution of plan s under parameter set P (dict or (B,K) arrays)."""
    return np.sum(mc.steady(s, P["d"], P["ec"], P["beta"]), axis=-1)


def allocate_bag(Pb, cur, lo, hi):
    """Maximise the bootstrap-average response (separable & concave): nested water-filling."""
    L, H = lo * cur, hi * cur; Bud = cur.sum()
    d, ec, b = Pb["d"], Pb["ec"], Pb["beta"]                    # (B, K)

    def deriv(s):                                                # (K,) average marginal return
        u = s / (1 - d); return np.mean(b * ec / ((1 - d) * (u + ec) ** 2), axis=0)

    def s_of(lam):
        lo_, hi_ = L.copy(), H.copy()
        for _ in range(60):
            m = (lo_ + hi_) / 2; up = deriv(m) > lam; lo_ = np.where(up, m, lo_); hi_ = np.where(up, hi_, m)
        return (lo_ + hi_) / 2
    a, z = 1e-12, 1e6
    for _ in range(80):
        m = np.sqrt(a * z)
        if s_of(m).sum() > Bud: a = m
        else: z = m
    s = s_of(np.sqrt(a * z)); gap = Bud - s.sum(); slack = (H - s) if gap > 0 else (s - L)
    if abs(gap) > 1e-12 and slack.sum() > 0: s = s + np.sign(gap) * slack * abs(gap) / slack.sum()
    return s


def optimizer(r, T, noise, roi_sd, bounds):
    lo, hi = {"30": (0.7, 1.3), "70": (0.3, 1.7)}[bounds]
    g = mc.national_dgp(r, T=T, noise_cv=noise, roi_sd=roi_sd)
    X, y, C, cur = g["X"], g["y"], g["C"], g["cur"]
    truth = dict(d=g["d"], ec=g["ec"], beta=g["beta"])
    v_cur = V(cur, truth); s_opt = mc.allocate(truth["beta"], truth["d"], truth["ec"], cur, lo=lo, hi=hi)
    v_opt = V(s_opt, truth)
    f = mc.fit_mmm(X, y, C, r=r, starts=8)
    P = dict(d=f["d"], ec=f["ec"], beta=f["beta"])
    boots = [mc.fit_mmm(X, mc.block_bootstrap_y(r, f, y), C, r=r, starts=2, init=f["theta"]) for _ in range(NBOOT)]
    Pb = {k: np.array([b_[k] for b_ in boots]) for k in ("d", "ec", "beta")}
    plan = {}
    plan["hold"] = cur.copy()
    plan["plugin"] = mc.allocate(P["beta"], P["d"], P["ec"], cur, lo=lo, hi=hi)
    plan["bagged"] = allocate_bag(Pb, cur, lo, hi)
    # shrink marginal ROI at current spend toward the cross-channel mean (James-Stein on logs, bootstrap variances)
    mroi = lambda Q, s: Q["beta"] * Q["ec"] / ((1 - Q["d"]) * (s / (1 - Q["d"]) + Q["ec"]) ** 2)
    lm = np.log(np.maximum(mroi(P, cur), 1e-12)); lb = np.log(np.maximum(mroi(Pb, cur), 1e-12)); v = lb.var(0) + 1e-12
    tau2 = max(np.var(lm, ddof=1) - v.mean(), 0); w = tau2 / (tau2 + v); lms = lm.mean() + w * (lm - lm.mean())
    Ps = dict(P, beta=P["beta"] * np.exp(lms - lm))
    plan["shrinkage"] = mc.allocate(Ps["beta"], Ps["d"], Ps["ec"], cur, lo=lo, hi=hi)
    # robust: best 20th percentile of bootstrap uplift over a candidate set (incl. the other plans)
    rc = np.random.default_rng(r.integers(2**32)); cand = [plan["hold"], plan["plugin"], plan["bagged"], plan["shrinkage"]]
    while len(cand) < NCAND:
        m = rc.uniform(lo, hi, len(cur)); m = m * cur.sum() / np.sum(m * cur)
        if np.all((m >= lo - 1e-9) & (m <= hi + 1e-9)): cand.append(m * cur)
    cand = np.array(cand)
    upb = V(cand[:, None, :], Pb) - V(cur, Pb)[None, :]           # (ncand, B)
    plan["robust_q20"] = cand[int(np.argmax(np.quantile(upb, 0.2, axis=1)))]
    p_gain = np.mean(V(plan["plugin"], Pb) > V(cur, Pb))
    plan["gated"] = plan["plugin"] if p_gain >= GATE else cur.copy()
    # honest-uplift: bootstrap optimism of the plug-in promise (Efron-style)
    opt_b = []
    for b_ in boots:
        Qb = dict(d=b_["d"], ec=b_["ec"], beta=b_["beta"]); sb = mc.allocate(Qb["beta"], Qb["d"], Qb["ec"], cur, lo=lo, hi=hi)
        opt_b.append((V(sb, Qb) - V(cur, Qb)) - (V(sb, P) - V(cur, P)))
    promised_plugin = V(plan["plugin"], P) - V(cur, P)
    out = {}
    for name, s in plan.items():
        true_up = V(s, truth) - v_cur
        model = Pb if name in ("bagged", "robust_q20") else (Ps if name == "shrinkage" else P)
        promised = float(np.mean(V(s, model) - V(cur, model)))
        out[name] = dict(true_uplift_pct=100 * true_up / v_cur, promised_pct=100 * promised / v_cur,
                         promise_gap_pct=100 * (promised - true_up) / v_cur, regret_pct=100 * (v_opt - V(s, truth)) / v_cur,
                         loss=float(true_up < -1e-9 * v_cur), moved=float(np.max(np.abs(s / cur - 1)) > 1e-6),
                         available_gain_pct=100 * (v_opt - v_cur) / v_cur)
    hp = promised_plugin - np.mean(opt_b); tp = V(plan["plugin"], truth) - v_cur
    out["plugin_honest_promise"] = dict(true_uplift_pct=100 * tp / v_cur, promised_pct=100 * hp / v_cur,
                                        promise_gap_pct=100 * (hp - tp) / v_cur, regret_pct=out["plugin"]["regret_pct"],
                                        loss=out["plugin"]["loss"], moved=1.0, available_gain_pct=out["plugin"]["available_gain_pct"])
    out["gated"]["p_gain"] = float(p_gain)
    return out


if __name__ == "__main__":
    main("optimizer", optimizer, SPEC, "plugin")
