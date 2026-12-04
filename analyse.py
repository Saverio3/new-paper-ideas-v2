"""Pre-registered analysis for the Geography Trap study.
Usage: python analyse.py results/main/raw.csv [results/meridian/meridian.csv]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)


def rule(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}"); return bool(ok)


def med(d, m, col, q=None):
    x = d[d.method == m]
    if q: x = x.query(q)
    return float(x[col].median())


def mean(d, m, col, q=None):
    x = d[d.method == m]
    if q: x = x.query(q)
    return float(x[col].mean())


def main_study(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=[""])
    core = d[d.cond == "core"]
    print("=== Core grid: median |TV ROI error| (%) ===")
    print(core.pivot_table(index=["tv_dev", "T"], columns="method", values="tv_roi_abs_err_pct", aggfunc="median").round(1))
    for col, how in [("tv_roi_err_pct", "median"), ("dig_roi_abs_err_pct", "median"), ("ooh_roi_abs_err_pct", "median"),
                     ("tv_cover90_ols", "mean"), ("tv_cover90_cluster", "mean"), ("tv_se_rel_ols", "median"),
                     ("regret_pct", "mean"), ("promise_gap_pct", "mean"), ("identified", "mean")]:
        print(f"\n--- {col} ({how}) by tv_dev ---")
        print(core.pivot_table(index="tv_dev", columns="method", values=col, aggfunc=how).round(2))
    print("\n=== Stress conditions: median |TV ROI error| (%) ===")
    st = d[d.cond != "core"]
    print(st.pivot_table(index=["cond", "tv_dev"], columns="method", values="tv_roi_abs_err_pct", aggfunc="median").round(1))

    # per-replication wide table for paired quantities
    W = d.pivot_table(index=["scenario", "rep"], columns="method", values="tv_roi_hat", aggfunc="first")
    info = d.groupby(["scenario", "rep"])[["cond", "tv_dev", "tv_roi_true"]].first()
    info["tv_roi_true"] = d[d.method == "observed_k4"].set_index(["scenario", "rep"]).tv_roi_true
    W = W.join(info)
    spread = lambda a, b, c: (pd.concat([W[a], W[b], W[c]], axis=1).max(1) - pd.concat([W[a], W[b], W[c]], axis=1).min(1)) / W.tv_roi_true
    W["frag_imp"] = 100 * spread("imputed_k4", "imputed_k13", "imputed_fourier")
    W["frag_obs"] = 100 * spread("observed_k4", "observed_k13", "observed_fourier")
    E = d.pivot_table(index=["scenario", "rep"], columns="method", values="tv_roi_abs_err_pct", aggfunc="first")
    S = d.pivot_table(index=["scenario", "rep"], columns="method", values="tv_roi_err_pct", aggfunc="first")
    print("\n=== Pre-registered rules: main study ===")
    R = {}
    R["H1"] = rule("H1 imputed + week FE never identified", mean(d, "imputed_fe", "identified") == 0,
                   f"identified rate {mean(d, 'imputed_fe', 'identified'):.3f}")
    for v in (0.15, 0.4, 0.8):
        q = f"tv_dev=={v}"; ei, eo = med(core, "imputed_k4", "tv_roi_abs_err_pct", q), med(core, "observed_k4", "tv_roi_abs_err_pct", q)
        R[("H2", v)] = rule(f"H2 accuracy [dev {v}]", ei >= 1.5 * eo, f"median |TV err| imputed_k4 {ei:.1f}% vs observed_k4 {eo:.1f}% (x{ei/eo:.2f})")
        wv = W[(W.cond == "core") & (W.tv_dev == v)]
        fi, fo = wv.frag_imp.median(), wv.frag_obs.median()
        R[("H3", v)] = rule(f"H3 fragility [dev {v}]", fi >= 2 * fo, f"median spread across time specs imputed {fi:.1f}pp vs observed {fo:.1f}pp")
        co, cc = mean(core, "imputed_k4", "tv_cover90_ols", q), mean(core, "imputed_k4", "tv_cover90_cluster", q)
        R[("H4", v)] = rule(f"H4 false precision [dev {v}]", co < 0.75 and cc < 0.80,
                            f"imputed coverage OLS {co:.2f}, clustered {cc:.2f}; observed OLS {mean(core,'observed_k4','tv_cover90_ols',q):.2f}, clustered {mean(core,'observed_k4','tv_cover90_cluster',q):.2f}")
        ri, ro = mean(core, "imputed_k4", "regret_pct", q), mean(core, "observed_k4", "regret_pct", q)
        R[("H5", v)] = rule(f"H5 decisions [dev {v}]", ri >= 1.25 * ro, f"regret imputed {ri:.3f} vs observed {ro:.3f}; promise gap {mean(core,'imputed_k4','promise_gap_pct',q):.2f} vs {mean(core,'observed_k4','promise_gap_pct',q):.2f}")
        en = med(core, "national_fourier", "tv_roi_abs_err_pct", q)
        R[("H6", v)] = rule(f"H6 national benchmark [dev {v}]", en <= ei, f"national_fourier {en:.1f}% vs imputed_k4 {ei:.1f}% (national_k13 {med(core,'national_k13','tv_roi_abs_err_pct',q):.1f}%)")
    hold2 = hold3 = 0; conds = sorted(set(st.cond))
    for c in conds:
        q = f"cond=='{c}'"
        if med(st, "imputed_k4", "tv_roi_abs_err_pct", q) > med(st, "observed_k4", "tv_roi_abs_err_pct", q): hold2 += 1
        wc = W[W.cond == c]
        if wc.frag_imp.median() > wc.frag_obs.median(): hold3 += 1
    R["H7"] = rule("H7 robustness", hold2 >= 10 and hold3 >= 10, f"H2 direction in {hold2}/{len(conds)}, H3 direction in {hold3}/{len(conds)} stress conditions")
    sd = []
    for lab in ("imputed_k4", "observed_k4"):
        x = pd.concat([(S[f"{lab}_seed{j}"] - S[lab]).abs() for j in (2, 3)]).median(); sd.append(x)
    R["H8"] = rule("H8 stability", max(sd) < 2, f"median |seed change| in TV ROI error: imputed {sd[0]:.2f}pp, observed {sd[1]:.2f}pp")

    print("\n=== Pre-registered practitioner rule (geography check) ===")
    W["flag"] = (W.frag_imp / 100 * W.tv_roi_true / pd.concat([W.imputed_k4, W.imputed_k13, W.imputed_fourier], axis=1).median(1).abs() > 0.25) | \
                ((W.imputed_k4 - W.national_fourier).abs() / W.national_fourier.abs() > 0.25)
    W["rule_hat"] = np.where(W.flag, W.national_fourier, W.imputed_k4)
    W["err_rule"] = 100 * (W.rule_hat / W.tv_roi_true - 1).abs()
    W["err_imp"], W["err_nat"] = E["imputed_k4"], E["national_fourier"]
    for scope, X in [("core tv_dev>0", W[(W.cond == "core") & (W.tv_dev > 0)]), ("all conditions", W[W.tv_dev > 0])]:
        er, ei, en = X.err_rule.median(), X.err_imp.median(), X.err_nat.median()
        big, small = X[X.err_imp > 25], X[X.err_imp < 10]
        rule(f"Rule accuracy [{scope}]", er <= 0.8 * ei and er <= 1.1 * en, f"median |TV err| rule {er:.1f}% vs always-imputed {ei:.1f}% vs always-national {en:.1f}%")
        rule(f"Rule sensitivity [{scope}]", big.flag.mean() >= 0.7, f"flags {100*big.flag.mean():.0f}% of reps with imputed error > 25% (n={len(big)})")
        rule(f"Rule false flags [{scope}]", small.flag.mean() <= 0.5, f"flags {100*small.flag.mean():.0f}% of reps with imputed error < 10% (n={len(small)})")
        print(f"   overall flag rate {100*X.flag.mean():.0f}%")
    print("\nExploratory threshold curve (core, tv_dev>0):")
    X = W[(W.cond == "core") & (W.tv_dev > 0)]
    for th in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        f = (X.frag_imp / 100 * X.tv_roi_true / pd.concat([X.imputed_k4, X.imputed_k13, X.imputed_fourier], axis=1).median(1).abs() > th) | \
            ((X.imputed_k4 - X.national_fourier).abs() / X.national_fourier.abs() > th)
        e = 100 * (np.where(f, X.national_fourier, X.imputed_k4) / X.tv_roi_true - 1)
        print(f"  threshold {th:.2f}: flag rate {100*f.mean():.0f}%, median |TV err| {np.median(np.abs(e)):.1f}%")
    return R


def meridian(path):
    m = pd.read_csv(path, keep_default_na=False, na_values=[""])
    print("\n=== Meridian experiment ===")
    print("fits ok:", m.groupby("method").ok.mean().round(2).to_dict())
    ok = m[m.ok == 1]
    print("R-hat < 1.1 share:", ok.groupby("method").rhat_max.apply(lambda x: (x < 1.1).mean()).round(2).to_dict())
    print(ok.pivot_table(index="tv_dev", columns="method", values="tv_err_pct", aggfunc=lambda x: np.median(np.abs(x))).round(1))
    print(ok.pivot_table(index="tv_dev", columns="method", values="tv_cover90", aggfunc="mean").round(2))
    print("search ROI |err| (contamination):"); print(ok.pivot_table(index="tv_dev", columns="method", values="search_err_pct", aggfunc=lambda x: np.median(np.abs(x))).round(1))
    P = ok.pivot_table(index="task", columns="method", values="tv_roi_hat"); tr = ok.groupby("task").tv_roi_true.first()
    rule("M1 Meridian refuses imputed TV at default knots", (m.imputed_default_knots == "refused").mean() > 0.99,
         f"refused in {100*(m.groupby('task').imputed_default_knots.first()=='refused').mean():.0f}% of datasets")
    ei, eo = np.median(np.abs(P.imputed_k26 / tr - 1)), np.median(np.abs(P.observed_k26 / tr - 1))
    rule("M2 accuracy", ei >= 1.5 * eo, f"median |TV err| imputed_k26 {100*ei:.1f}% vs observed_k26 {100*eo:.1f}%")
    pi = np.median((P.imputed_k26_priorhigh - P.imputed_k26_priorlow) / tr); po = np.median((P.observed_k26_priorhigh - P.observed_k26_priorlow) / tr)
    rule("M3 prior pull", pi >= 2 * po, f"posterior shift low->high prior: imputed {100*pi:.1f}% vs observed {100*po:.1f}% of true ROI")
    ki = np.median(np.abs(P.imputed_k26 - P.imputed_k8) / tr); ko = np.median(np.abs(P.observed_default - P.observed_k26) / tr)
    rule("M4 knot sensitivity", ki >= 2 * ko, f"knot change moves TV ROI: imputed {100*ki:.1f}% vs observed {100*ko:.1f}%")
    ci, co = ok[ok.method == "imputed_k26"].tv_cover90.mean(), ok[ok.method == "observed_k26"].tv_cover90.mean()
    rule("M5 coverage", ci < co, f"90% CrI coverage imputed {ci:.2f} vs observed {co:.2f}")


if __name__ == "__main__":
    main_study(sys.argv[1] if len(sys.argv) > 1 else "results/main/raw.csv")
    if len(sys.argv) > 2: meridian(sys.argv[2])
