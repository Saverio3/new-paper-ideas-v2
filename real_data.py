"""Geography Trap - empirical application: hide observed regional delivery and reconstruct it.
Data: public 26-region weekly sample media dataset (Kaggle 'Sample Media Spend Data').  Media are
impressions/views (no spend), so effects are reported as contribution shares and response per unit,
not money ROI.  Population is not supplied; each region's average share of Sales is used as the
population proxy (stated in the paper).  There is no ground truth: the application measures how much
estimates and recommendations move when observed geography is replaced by imputation.
Run: python real_data.py [--meridian]"""
import os, sys, argparse, warnings, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import gt_core as gc

CHN = ["Paid_Views", "Google_Impressions", "Facebook_Impressions", "Affiliate_Impressions", "Email_Impressions"]


def load(proxy="sales_share"):
    """proxy: 'sales_share' (region's share of total sales; uses outcome information) or
    'media_share' (v2: average share of all media units across channels; does not use sales)."""
    d = pd.read_csv(gc.DATA / "sample_media_spend_geo.csv"); d["w"] = pd.to_datetime(d.Calendar_Week, format="%m/%d/%Y")
    piv = {c: d.pivot_table(index="Division", columns="w", values=c).fillna(0).sort_index() for c in CHN + ["Sales"]}
    regions = piv["Sales"].index; weeks = piv["Sales"].columns
    if proxy == "sales_share":
        share = piv["Sales"].sum(1) / piv["Sales"].values.sum()
    else:
        share = sum(piv[c].sum(1) / piv[c].values.sum() for c in CHN) / len(CHN)
    pop = (share / share.mean()).values
    Y = piv["Sales"].values / pop[:, None]
    X = np.stack([piv[c].values / pop[:, None] for c in CHN])
    return dict(Y=Y, X=X, pop=pop, regions=list(regions), weeks=weeks)


def impute(X, pop, k):
    Xi = X.copy(); Xi[k] = (np.sum(pop[:, None] * X[k], 0) / pop.sum())[None, :].repeat(X.shape[1], 0); return Xi


def ls_part(D, r):
    G, T = D["Y"].shape; tt = np.arange(T) / 52.0; rows = []
    specs = {"k4": gc.hat_basis(T, 4), "k13": gc.hat_basis(T, 13), "fourier": np.column_stack([tt, gc.fourier(T, 3)])}
    for hide in [None] + list(range(4)):                                  # Email already has no regional variation
        X = D["X"] if hide is None else impute(D["X"], D["pop"], hide)
        for lab, B in specs.items():
            R = gc.resid_op(G, T, B, None); f = gc.fit(X, D["Y"], R, r, starts=6)
            contrib = np.array([f["beta"][k] * np.sum(D["pop"][:, None] * f["H"][k]) for k in range(len(CHN))])
            tot = np.sum(D["pop"][:, None] * D["Y"])
            per_unit = contrib / np.array([np.sum(D["pop"][:, None] * X[k]) for k in range(len(CHN))])
            for k, c in enumerate(CHN):
                rows.append(dict(engine="least_squares", hidden=("none" if hide is None else CHN[hide]), time=lab, channel=c,
                                 contrib_share_pct=100 * contrib[k] / tot, response_per_unit=per_unit[k],
                                 decay=f["d"][k], slope=f["slope"][k],
                                 se_rel_pct=100 * f["se_ols"][k] / max(f["beta"][k], 1e-12)))
    return rows


def meridian_part(D, proxy="sales_share"):
    from meridian import backend
    from meridian.data import data_frame_input_data_builder as dfb
    from meridian.model import model, spec
    from meridian.analysis import analyzer
    G, T = D["Y"].shape; dates = pd.Series(D["weeks"]).dt.strftime("%Y-%m-%d").values; pop = D["pop"] * 1e5; rows = []

    def frame(X):
        out = []
        for g in range(G):
            d = dict(geo=f"r{g}", time=dates, population=pop[g], kpi=D["Y"][g] * pop[g])
            for k, c in enumerate(CHN): d[c] = d[c + "_spend"] = X[k, g] * pop[g] + 1e-6
            out.append(pd.DataFrame(d))
        return pd.concat(out, ignore_index=True)
    for hide in [None] + list(range(4)):
        X = D["X"] if hide is None else impute(D["X"], D["pop"], hide)
        for kn in [None, 28, 8]:                                          # v2: observed 8-knot fit added
            t0 = time.time()
            try:
                b = dfb.DataFrameInputDataBuilder(kpi_type="revenue").with_kpi(frame(X)).with_population(frame(X)).with_media(
                    frame(X), media_cols=CHN, media_spend_cols=[c + "_spend" for c in CHN], media_channels=CHN)
                mm = model.Meridian(input_data=b.build(), model_spec=spec.ModelSpec(knots=kn))
                mm.sample_posterior(n_chains=2, n_adapt=500, n_burnin=500, n_keep=500, seed=1)
                an = analyzer.Analyzer(mm); roi = np.asarray(an.roi()).reshape(-1, len(CHN))
                try:
                    rhat = float(np.nanmax(np.asarray(an.get_rhat()["roi_m"])))
                except Exception:
                    rhat = np.nan
                for k, c in enumerate(CHN):
                    rows.append(dict(engine="meridian", proxy=proxy, rhat_max=rhat, hidden=("none" if hide is None else CHN[hide]), time=f"knots_{kn}", channel=c,
                                     response_per_unit=roi[:, k].mean(), ci_lo=np.quantile(roi[:, k], 0.05),
                                     ci_hi=np.quantile(roi[:, k], 0.95), sec=time.time() - t0))
            except Exception as e:
                rows.append(dict(engine="meridian", proxy=proxy, hidden=("none" if hide is None else CHN[hide]), time=f"knots_{kn}",
                                 channel="ALL", error=str(e)[:200]))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--meridian", action="store_true"); p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--proxy", type=str, default="sales_share", choices=["sales_share", "media_share"])
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); D = load(a.proxy)
    print("regions", D["Y"].shape[0], "weeks", D["Y"].shape[1], "proxy", a.proxy)
    if a.meridian:
        pd.DataFrame(meridian_part(D, a.proxy)).to_csv(a.out / f"real_data_meridian_{a.proxy}.csv", index=False)
    else:
        pd.DataFrame(ls_part(D, np.random.default_rng(20261206))).to_csv(a.out / "real_data_least_squares.csv", index=False)
    print("done")
