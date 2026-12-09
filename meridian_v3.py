"""Geography Trap - Meridian v3 follow-ups (added after the v2 run; see DEVIATIONS.md).
Modes
  converge : refit observed_default (Meridian default knots) on the same 40 datasets with longer, more
             chains (only 18/40 had ROI R-hat < 1.1 in v1/v2).
  high     : 20 new datasets at high regional TV variation (tv_dev 0.80), matched observed vs imputed
             (same priors, controls, knots) + national model + default-knots refusal check.
  realdata : refit the two public-data fits with poor convergence (sales-share proxy: paid views imputed at
             28 knots; observed at default knots) with longer, more chains.
Every fit reports rank-normalised split R-hat, bulk and tail ESS for the ROI parameters, and divergences.
Run: python meridian_v3.py --mode converge|high|realdata --chunk i --nchunks n --out v3chunks"""
import os, sys, time, argparse, warnings
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, arviz as az
import gt_core as gc
import meridian_study as ms
from meridian import backend
from meridian.data import data_frame_input_data_builder as dfb
from meridian.model import model, spec, prior_distribution
from meridian.analysis import analyzer

MCMC_LONG = dict(n_chains=4, n_adapt=1000, n_burnin=1000, n_keep=1000)
MCMC_HIGH = dict(n_chains=4, n_adapt=500, n_burnin=500, n_keep=500)
if os.environ.get("MER_FAST"):
    MCMC_LONG = MCMC_HIGH = dict(n_chains=2, n_adapt=40, n_burnin=40, n_keep=40)
HIGH_DEV, HIGH_N, HIGH_OFFSET = 0.80, 20, 100        # dataset ids 100..119 (new seeds, never used before)


def fit_diag(df, controls, chn, knots=None, national=False, mcmc=MCMC_LONG, controls_ok=True):
    b = dfb.DataFrameInputDataBuilder(kpi_type="revenue").with_kpi(df)
    if not national: b = b.with_population(df)
    if controls and controls_ok: b = b.with_controls(df, control_cols=controls)
    b = b.with_media(df, media_cols=chn, media_spend_cols=[c + "_spend" for c in chn], media_channels=chn)
    prior = prior_distribution.PriorDistribution(roi_m=backend.tfd.LogNormal(np.full(len(chn), 0.2), np.full(len(chn), 0.9), name="roi_m"))
    mm = model.Meridian(input_data=b.build(), model_spec=spec.ModelSpec(prior=prior, knots=knots))
    t0 = time.time(); mm.sample_posterior(seed=1, **mcmc)
    roi = np.asarray(analyzer.Analyzer(mm).roi()).reshape(-1, len(chn))
    idata = mm.inference_data
    rh = az.rhat(idata, var_names=["roi_m"])["roi_m"].values
    eb = az.ess(idata, var_names=["roi_m"], method="bulk")["roi_m"].values
    et = az.ess(idata, var_names=["roi_m"], method="tail")["roi_m"].values
    div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    return dict(mean=roi.mean(0), lo=np.quantile(roi, 0.05, 0), hi=np.quantile(roi, 0.95, 0), rhat=rh, ess_bulk=eb, ess_tail=et,
                divergences=div, draws=int(np.prod(np.asarray(idata.posterior["roi_m"]).shape[:2])), sec=time.time() - t0)


def row_sim(task, dev, name, f, rt, extra=None):
    r = dict(task=task, tv_dev=dev, method=name, ok=1.0, sec=f["sec"], draws=f["draws"], divergences=f["divergences"],
             rhat_max=float(np.max(f["rhat"])), ess_bulk_min=float(np.min(f["ess_bulk"])), ess_tail_min=float(np.min(f["ess_tail"])))
    for k, c in enumerate(ms.CHN):
        r.update({f"{c}_roi_true": rt[k], f"{c}_roi_hat": f["mean"][k], f"{c}_err_pct": 100 * (f["mean"][k] / rt[k] - 1),
                  f"{c}_cover90": float(f["lo"][k] <= rt[k] <= f["hi"][k]), f"{c}_ci_width_rel": 100 * (f["hi"][k] - f["lo"][k]) / rt[k],
                  f"{c}_rhat": f["rhat"][k]})
    if extra: r.update(extra)
    return r


def converge(task):
    dev = ms.DEVS[task // ms.PER_DEV]
    r = np.random.default_rng(np.random.SeedSequence([ms.SEED, task]))      # identical dataset to v1/v2
    w = gc.world(r, G=ms.G, T=ms.T, tv_dev=dev)
    f = fit_diag(ms.frame(w, w["Xpc"]), ms.GEO_CTRL, ms.CHN, knots=None)
    return [row_sim(task, dev, "observed_default_long", f, w["roi_true"])]


def high(i):
    task = HIGH_OFFSET + i
    r = np.random.default_rng(np.random.SeedSequence([ms.SEED, task]))
    w = gc.world(r, G=ms.G, T=ms.T, tv_dev=HIGH_DEV)
    Xi = gc.impute(w); rt = w["roi_true"]
    df_o, df_i, df_n = ms.frame(w, w["Xpc"]), ms.frame(w, Xi), ms.frame(w, w["Xpc"], national=True)
    try:
        fit_diag(df_i, ms.GEO_CTRL, ms.CHN, knots=None, mcmc=dict(n_chains=1, n_adapt=2, n_burnin=2, n_keep=2)); guard = "fitted"
    except ValueError as e:
        guard = "refused" if "do not vary across geos" in str(e) else f"error: {e}"[:80]
    full = ms.GEO_CTRL + ms.NAT_CTRL
    arms = [("observed_default", df_o, ms.GEO_CTRL, dict()),
            ("observed_k26", df_o, full, dict(knots=26)), ("imputed_k26", df_i, full, dict(knots=26)),
            ("observed_k8", df_o, full, dict(knots=8)), ("imputed_k8", df_i, full, dict(knots=8)),
            ("national_default", df_n, full, dict(national=True))]
    out = []
    for name, df, ctrl, kw in arms:
        try:
            out.append(row_sim(task, HIGH_DEV, name, fit_diag(df, ctrl, ms.CHN, mcmc=MCMC_HIGH, **kw), rt, dict(imputed_default_knots=guard)))
        except Exception as e:
            out.append(dict(task=task, tv_dev=HIGH_DEV, method=name, ok=0.0, error=str(e)[:150]))
    return out


def realdata(i):
    import real_data as rd
    D = rd.load("sales_share"); G, T = D["Y"].shape
    dates = pd.Series(D["weeks"]).dt.strftime("%Y-%m-%d").values; pop = D["pop"] * 1e5

    def frame(X):
        out = []
        for g in range(G):
            d = dict(geo=f"r{g}", time=dates, population=pop[g], kpi=D["Y"][g] * pop[g])
            for k, c in enumerate(rd.CHN): d[c] = d[c + "_spend"] = X[k, g] * pop[g] + 1e-6
            out.append(pd.DataFrame(d))
        return pd.concat(out, ignore_index=True)
    jobs = [("none", None, None), ("Paid_Views", 0, 28)]
    hidden, k, kn = jobs[i]
    X = D["X"] if k is None else rd.impute(D["X"], D["pop"], k)
    f = fit_diag(frame(X), None, rd.CHN, knots=kn)
    return [dict(proxy="sales_share", hidden=hidden, time=f"knots_{kn}", channel=c, response_per_unit=f["mean"][j],
                 ci_lo=f["lo"][j], ci_hi=f["hi"][j], rhat=f["rhat"][j], ess_bulk=f["ess_bulk"][j], ess_tail=f["ess_tail"][j],
                 divergences=f["divergences"], draws=f["draws"], sec=f["sec"]) for j, c in enumerate(rd.CHN)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--mode", required=True, choices=["converge", "high", "realdata"])
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1); p.add_argument("--out", type=Path, default=Path("v3chunks"))
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    n = {"converge": len(ms.DEVS) * ms.PER_DEV, "high": HIGH_N, "realdata": 2}[a.mode]
    fn = {"converge": converge, "high": high, "realdata": realdata}[a.mode]
    for t in range(a.chunk, n, a.nchunks):
        t0 = time.time(); rows = fn(t)
        pd.DataFrame(rows).to_csv(a.out / f"v3_{a.mode}_{t:03d}.csv", index=False)
        print(a.mode, t, "rows", len(rows), "sec", round(time.time() - t0), flush=True)
