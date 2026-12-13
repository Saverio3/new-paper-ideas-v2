"""
PILOT 10 - Predictive validity (the product's core credibility claim).

Question: does OUR rating (opponent-adjusted + shrunk) from one season predict a
player's NEXT season better than raw kill%? If yes, the rating is a real scouting
signal, not just a description of the past. This is the "our rating saw it coming" proof.

Real data: NCAA D1 women's volleyball, 2023 -> predict 2024.
Match players across seasons by name (portal transfers change teams; name match is
a reasonable pilot proxy, minor collision risk).
"""
import numpy as np, pandas as pd
from scipy import optimize, stats

MIN_PREV, MIN_NEXT = 60, 60

def load_attacks(path, with_opp=False):
    df = pd.read_csv(path, dtype=str)
    ev, pl = df["event"].values, df["player"].values
    nxt_ev = np.empty(len(ev), object); nxt_ev[:-1] = ev[1:]
    nxt_pl = np.empty(len(pl), object); nxt_pl[:-1] = pl[1:]
    is_att = ev == "Attack"
    kill = is_att & (nxt_pl == pl) & np.isin(nxt_ev, ["Kill", "First ball kill"])
    a = df.loc[is_att, ["team", "player", "home_team", "away_team"]].copy()
    a["kill"] = kill[is_att].astype(int)
    if with_opp:
        a["opp"] = np.where(a["team"] == a["home_team"], a["away_team"], a["home_team"])
    return a

def opp_adjust(a, iters=3):
    league = a["kill"].mean()
    off = a.groupby("player")["kill"].mean()
    for _ in range(iters):
        a = a.merge(off.rename("off_cur"), left_on="player", right_index=True, how="left")
        d = a.groupby("opp").apply(lambda g: (g["kill"]-(g["off_cur"]-league)).mean(),
                                   include_groups=False)
        a = a.drop(columns="off_cur").merge(d.rename("def_opp"), left_on="opp",
                                            right_index=True, how="left")
        off = a.groupby("player").apply(lambda g: (g["kill"]-(g["def_opp"]-league)).mean(),
                                        include_groups=False)
        a = a.drop(columns="def_opp")
    return off

def eb(k, n):
    def nll(p):
        aa, bb = np.exp(p); return -stats.betabinom.logpmf(k, n, aa, bb).sum()
    r = optimize.minimize(nll, np.log([8., 12.]), method="Nelder-Mead")
    return np.exp(r.x)

def main():
    # previous season (2023): build the three candidate ratings per player
    a23 = load_attacks("wvb_pbp_div1_2023.csv", with_opp=True)
    g23 = a23.groupby("player")["kill"].agg(["size", "sum"]); g23.columns = ["n", "k"]
    adj23 = opp_adjust(a23)
    del a23
    g23 = g23[g23["n"] >= MIN_PREV].copy()
    g23["naive"] = g23["k"] / g23["n"]
    g23["adjusted"] = adj23.reindex(g23.index)
    aa, bb = eb(g23["k"].values, g23["n"].values)
    g23["shrunk"] = (g23["k"] + aa) / (g23["n"] + aa + bb)

    # next season (2024): actual performance to predict
    a24 = load_attacks("wvb_pbp_div1_2024.csv")
    g24 = a24.groupby("player")["kill"].agg(["size", "sum"]); g24.columns = ["n24", "k24"]
    del a24
    g24 = g24[g24["n24"] >= MIN_NEXT].copy()
    g24["actual24"] = g24["k24"] / g24["n24"]

    m = g23.join(g24, how="inner")
    y = m["actual24"].values; w = m["n24"].values

    def score(col):
        x = m[col].values
        r = np.corrcoef(x, y)[0, 1]
        rmse = np.sqrt(np.average((x - y) ** 2, weights=w))
        return r, rmse

    print("=" * 66)
    print("PILOT 10  Predictive validity - 2023 rating predicts 2024 (REAL D1 W)")
    print(f"players tracked across both seasons: {len(m):,}")
    print("=" * 66)
    print(f"{'2023 metric':<16}{'corr -> 2024':>14}{'RMSE -> 2024':>14}")
    for col in ["naive", "shrunk", "adjusted"]:
        r, rmse = score(col)
        print(f"{col:<16}{r:>14.3f}{rmse:>14.4f}")
    print("-" * 66)
    best = max(["naive", "shrunk", "adjusted"], key=lambda c: score(c)[0])
    print(f"Best predictor of next season: {best.upper()}")
    print("If shrunk/adjusted beat naive, our rating is a real forward-looking")
    print("signal - the scouting claim ('we saw it coming') holds on real data.")

if __name__ == "__main__":
    main()
