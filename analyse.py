"""GLP-1 births pilot, stage 1: (a) first stage from Medicaid SDUD; (b) power of a
state difference-in-differences on Medicaid-paid births. Births data are not yet
included (CDC WONDER does not allow state queries through its API); the power
calculation therefore uses stated assumptions with ranges.
python analyse.py -> results/first_stage.csv, results/event_study.csv, results/power.csv, results/summary.json
"""
import json
import numpy as np
import pandas as pd

THRESH = 20  # obesity-labelled GLP-1 Rx per 10,000 Medicaid Rx, held for all later quarters (pre-specified)
EXCLUDE = ["PR", "DC", "XX", "VI", "GU"]


def load():
    g = pd.read_csv("data/sdud_glp1.csv")
    t = pd.read_csv("data/sdud_totals.csv")
    g = g[~g.State.isin(EXCLUDE)]
    t = t[~t.State.isin(EXCLUDE)]
    ob = g[g.obesity_labeled].groupby(["State", "Year", "Quarter"])["n_rx"].sum().rename("ob")
    dm = g[~g.obesity_labeled].groupby(["State", "Year", "Quarter"])["n_rx"].sum().rename("dm")
    tot = t.groupby(["State", "Year", "Quarter"])["n_rx"].sum().rename("tot")
    m = pd.concat([tot, ob, dm], axis=1).fillna(0).reset_index()
    m["t"] = m.Year * 4 + m.Quarter - 1
    m["ob10k"] = m.ob / m.tot * 1e4
    m["dm10k"] = m.dm / m.tot * 1e4
    return m


def onset(m):
    on = {}
    for s, d in m.sort_values("t").groupby("State"):
        above = d.ob10k.values >= THRESH
        tt = d.t.values
        start = None
        for i in range(len(tt)):
            if above[i:].all():
                start = tt[i]
                break
        on[s] = start
    return pd.Series(on)


def main():
    m = load()
    on = onset(m)
    m["onset"] = m.State.map(on)
    covered = on.dropna()
    out = {"n_states": int(m.State.nunique()), "covered_states": {s: f"{int(t // 4)}Q{int(t % 4) + 1}" for s, t in covered.sort_values().items()}}
    # event study of obesity-labelled and diabetes-labelled GLP-1 Rx per 10k (covered vs never)
    m["rel"] = m.t - m.onset
    never = m[m.onset.isna()].groupby("t")[["ob10k", "dm10k"]].mean()
    ev = m[m.onset.notna()].copy()
    ev = ev.join(never, on="t", rsuffix="_never")
    ev["d_ob"] = ev.ob10k - ev.ob10k_never
    ev["d_dm"] = ev.dm10k - ev.dm10k_never
    es = ev[(ev.rel >= -8) & (ev.rel <= 8)].groupby("rel")[["d_ob", "d_dm"]].mean()
    es.to_csv("results/event_study.csv")
    m.to_csv("results/first_stage.csv", index=False)
    post = ev[ev.rel.between(4, 8)]
    out["first_stage_ob_per10k_4to8q_after"] = float(post.d_ob.mean())
    out["diabetes_labelled_change_per10k_4to8q_after"] = float(post.d_dm.mean())
    # scale: obesity-labelled Rx in covered states, 2025
    y25 = m[(m.Year == 2025) & m.onset.notna()]
    rx25 = float(y25.ob.sum())
    out["covered_states_obesity_rx_2025"] = rx25
    # ------------------------------------------------------------- power (assumptions, ranges)
    # births: 3.6m US births/yr, ~41% Medicaid-paid; covered states' share of Medicaid births
    # proxied by their share of all Medicaid prescriptions (2025)
    share = float(m[(m.Year == 2025) & m.onset.notna()].tot.sum() / m[m.Year == 2025].tot.sum())
    medicaid_births_cov = 3.6e6 * 0.41 * share
    out["covered_share_of_medicaid_rx"] = share
    out["medicaid_births_in_covered_states_est"] = medicaid_births_cov
    rows = []
    woman_years_all = rx25 / 12  # one fill ~ one month of use
    for f_rep in (0.2, 0.3, 0.4):            # share of use by women 18-44
        for base in (0.05, 0.07):             # annual birth probability in that group
            for lift in (0.1, 0.25, 0.5):     # proportional rise in fertility while on GLP-1
                extra = woman_years_all * f_rep * base * lift
                pct = extra / medicaid_births_cov
                for outcome, frac, sigmas in (("all Medicaid births", 1.0, (0.01, 0.02)),
                                              ("Medicaid births, mother BMI>=30", 0.33, (0.015, 0.03))):
                    for sigma in sigmas:      # residual SD of state-year log births after FEs
                        n_tr = len(covered)
                        se = sigma * np.sqrt(1 / (n_tr * 2) + 1 / ((out["n_states"] - n_tr) * 2))
                        mde = 2.8 * se
                        eff = pct / frac      # all extra births assumed to fall in the subgroup (favourable)
                        rows.append({"outcome": outcome, "share_women_18_44": f_rep, "base_birth_prob": base,
                                     "fertility_lift": lift, "resid_sd": sigma, "extra_births": extra,
                                     "pct_effect": eff, "MDE_pct": mde, "detectable": eff >= mde})
    pw = pd.DataFrame(rows)
    pw.to_csv("results/power.csv", index=False)
    out["power_share_detectable"] = float(pw.detectable.mean())
    out["power_by_outcome"] = pw.groupby("outcome").detectable.mean().to_dict()
    out["power_median_effect_pct"] = pw.groupby("outcome").pct_effect.median().to_dict()
    out["power_median_MDE_pct"] = pw.groupby("outcome").MDE_pct.median().to_dict()
    out["verdict"] = ("GO (stage 2: download state births)" if out["power_share_detectable"] >= 0.5 else
                      "BORDERLINE" if out["power_share_detectable"] >= 0.2 else "NO-GO (underpowered)")
    json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    print(es.round(1).to_string())
    print(pw.groupby(["outcome", "fertility_lift", "resid_sd"])[["pct_effect", "MDE_pct", "detectable"]].mean().round(4))


if __name__ == "__main__":
    main()
