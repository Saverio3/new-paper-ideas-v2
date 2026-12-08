"""Geography Trap - the same comparison inside Google Meridian (Bayesian MMM).
Identical regional outcomes and controls; only observed vs population-imputed TV changes in the
main comparison.  Prior sensitivity: TV ROI prior centred at 0.5x and 2x the true ROI.
Run: python meridian_study.py --chunk i --nchunks n --out chunks   (one dataset per task)"""
import os, sys, json, time, argparse, warnings
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import gt_core as gc
from meridian import backend
from meridian.data import data_frame_input_data_builder as dfb
from meridian.model import model, spec, prior_distribution
from meridian.analysis import analyzer

DEVS = [0.15, 0.4]; PER_DEV = 20; T = 104; G = 40; SEED = 20261205
MCMC = dict(n_chains=2, n_adapt=500, n_burnin=500, n_keep=500)
if os.environ.get("MER_FAST"): MCMC = dict(n_chains=2, n_adapt=60, n_burnin=60, n_keep=60)
CHN = gc.CH
GEO_CTRL = ["logp", "promo", "logdist"]; NAT_CTRL = ["macro", "comp", "ev1", "ev2", "ev3"]


def frame(w, X, national=False):
    pop = w["pop"] * 1e5; dates = pd.date_range("2023-01-02", periods=T, freq="W-MON").strftime("%Y-%m-%d")
    if national:
        d = dict(time=dates, kpi=np.sum(w["Y"] * pop[:, None], 0))
        for k, c in enumerate(CHN):
            d[c] = d[c + "_spend"] = np.sum(X[k] * pop[:, None], 0)
        for j, c in enumerate(GEO_CTRL): d[c] = np.sum(w["Zgeo"][j] * pop[:, None], 0) / pop.sum()
        for j, c in enumerate(NAT_CTRL): d[c] = w["Znat"][:, j]
        return pd.DataFrame(d)
    rows = []
    for g in range(w["G"]):
        d = dict(geo=f"g{g}", time=dates, population=pop[g], kpi=w["Y"][g] * pop[g])
        for k, c in enumerate(CHN): d[c] = d[c + "_spend"] = X[k, g] * pop[g]
        for j, c in enumerate(GEO_CTRL): d[c] = w["Zgeo"][j][g]
        for j, c in enumerate(NAT_CTRL): d[c] = w["Znat"][:, j]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def fit(df, controls, knots=None, aks=False, tv_prior=None, national=False):
    b = dfb.DataFrameInputDataBuilder(kpi_type="revenue").with_kpi(df)
    if not national: b = b.with_population(df)
    b = b.with_controls(df, control_cols=controls).with_media(
        df, media_cols=CHN, media_spend_cols=[c + "_spend" for c in CHN], media_channels=CHN)
    loc = np.full(len(CHN), 0.2); sc = np.full(len(CHN), 0.9)              # Meridian default ROI prior
    if tv_prior is not None: loc[0], sc[0] = np.log(tv_prior), 0.5
    prior = prior_distribution.PriorDistribution(roi_m=backend.tfd.LogNormal(loc, sc, name="roi_m"))
    ms = spec.ModelSpec(prior=prior, knots=knots, enable_aks=aks)
    mm = model.Meridian(input_data=b.build(), model_spec=ms)
    mm.sample_posterior(seed=1, **MCMC)
    an = analyzer.Analyzer(mm); roi = np.asarray(an.roi())                  # (chains, draws, channels)
    try:
        rh = an.get_rhat(); rhat = float(np.nanmax(np.asarray(rh["roi_m"])))
    except Exception:
        rhat = np.nan
    flat = roi.reshape(-1, roi.shape[-1])
    return dict(mean=flat.mean(0), lo=np.quantile(flat, 0.05, 0), hi=np.quantile(flat, 0.95, 0), rhat=rhat)


def one(task, only=None):
    dev = DEVS[task // PER_DEV]; r = np.random.default_rng(np.random.SeedSequence([SEED, task]))
    w = gc.world(r, G=G, T=T, tv_dev=dev)
    Xi = gc.impute(w); rt = w["roi_true"]
    df_o, df_i, df_n = frame(w, w["Xpc"]), frame(w, Xi), frame(w, w["Xpc"], national=True)
    arms = [("observed_default", df_o, GEO_CTRL, dict()),
            ("observed_k26", df_o, GEO_CTRL + NAT_CTRL, dict(knots=26)),
            ("observed_k26_priorlow", df_o, GEO_CTRL + NAT_CTRL, dict(knots=26, tv_prior=0.5 * rt[0])),
            ("observed_k26_priorhigh", df_o, GEO_CTRL + NAT_CTRL, dict(knots=26, tv_prior=2.0 * rt[0])),
            ("imputed_k26", df_i, GEO_CTRL + NAT_CTRL, dict(knots=26)),
            ("imputed_k26_priorlow", df_i, GEO_CTRL + NAT_CTRL, dict(knots=26, tv_prior=0.5 * rt[0])),
            ("imputed_k26_priorhigh", df_i, GEO_CTRL + NAT_CTRL, dict(knots=26, tv_prior=2.0 * rt[0])),
            ("imputed_k8", df_i, GEO_CTRL + NAT_CTRL, dict(knots=8)),
            ("observed_k8", df_o, GEO_CTRL + NAT_CTRL, dict(knots=8)),            # v2: like-for-like knot contrast
            ("imputed_aks", df_i, GEO_CTRL + NAT_CTRL, dict(aks=True)),
            ("national_default", df_n, GEO_CTRL + NAT_CTRL, dict(national=True))]
    out = []
    if only:                                                       # v2: run selected arms only (same datasets)
        arms = [a for a in arms if a[0] in only]; guard = "not_rechecked"
    else:
        # Meridian's own guard: imputed media with one knot per week
        try:
            fit(df_i, GEO_CTRL, knots=None); guard = "fitted"
        except ValueError as e:
            guard = "refused" if "do not vary across geos" in str(e) else f"error: {e}"[:80]
    for name, df, ctrl, kw in arms:
        t0 = time.time()
        try:
            f = fit(df, ctrl, **kw); ok = 1.0
        except Exception as e:                                               # record, never drop
            out.append(dict(task=task, tv_dev=dev, method=name, ok=0.0, error=str(e)[:120])); continue
        row = dict(task=task, tv_dev=dev, method=name, ok=ok, sec=time.time() - t0, rhat_max=f["rhat"],
                   imputed_default_knots=guard)
        for k, c in enumerate(CHN):
            row[f"{c}_roi_true"] = rt[k]; row[f"{c}_roi_hat"] = f["mean"][k]
            row[f"{c}_err_pct"] = 100 * (f["mean"][k] / rt[k] - 1)
            row[f"{c}_cover90"] = float(f["lo"][k] <= rt[k] <= f["hi"][k])
            row[f"{c}_ci_width_rel"] = 100 * (f["hi"][k] - f["lo"][k]) / rt[k]
        out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("chunks")); p.add_argument("--tasks", type=int, default=len(DEVS) * PER_DEV)
    p.add_argument("--arms", type=str, default=None, help="comma list of arms to run (default: all)")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    for task in range(a.chunk, a.tasks, a.nchunks):
        t0 = time.time(); only = a.arms.split(",") if a.arms else None; rows = one(task, only)
        tag = "" if not only else "_" + "_".join(only)
        pd.DataFrame(rows).to_csv(a.out / f"meridian_task{task:03d}{tag}.csv", index=False)
        print("task", task, "rows", len(rows), "sec", round(time.time() - t0), flush=True)
