"""
PILOT 9 - The scouting rating engine (the paid-layer core).

Two things a raw stat table (Volleybox, fan sites) CANNOT do, but your engine can:

  (A) CROSS-LEAGUE EXCHANGE RATE: a kill% in a weaker league isn't worth the same
      as in a stronger one. We show the baseline kill rate differs by NCAA division
      (D1 vs D2 vs D3) - the same gap that exists between, say, Italy's Serie A1 and
      the Greek league. Without adjusting for it, you rank a weak-league stat-padder
      above a strong-league star.

  (B) OPPONENT-STRENGTH ADJUSTMENT + UNCERTAINTY: within a league, raw kill% rewards
      whoever faced weak blocks. We compute an opponent-adjusted rating (strength of
      schedule) and shrink small samples. This reorders the leaderboard toward true
      ability - the scouting signal agents actually need.

Real data: NCAA D1/D2/D3 women's volleyball play-by-play (2024).
For EU, the same method calibrates across leagues using CEV Champions League / Cup
matches (which connect the Italian, Turkish, Polish... leagues on one scale).
"""
import numpy as np, pandas as pd
from scipy import optimize, stats

def load_attacks(path, with_opp=False):
    df = pd.read_csv(path, dtype=str)
    ev, pl = df["event"].values, df["player"].values
    nxt_ev = np.empty(len(ev), object); nxt_ev[:-1] = ev[1:]
    nxt_pl = np.empty(len(pl), object); nxt_pl[:-1] = pl[1:]
    is_att = ev == "Attack"
    kill = is_att & (nxt_pl == pl) & np.isin(nxt_ev, ["Kill", "First ball kill"])
    a = df.loc[is_att, ["team", "player", "home_team", "away_team", "date"]].copy()
    a["kill"] = kill[is_att].astype(int)
    if with_opp:
        a["opp"] = np.where(a["team"] == a["home_team"], a["away_team"], a["home_team"])
    return a

def division_baseline(path):
    a = load_attacks(path)
    return a["kill"].mean(), len(a)

def opp_adjust(a, iters=3):
    """SRS-style: iteratively subtract the weakness of defenses each player faced."""
    league = a["kill"].mean()
    # defensive strength = kill rate a team ALLOWS, relative to league
    off = a.groupby("player")["kill"].mean()                       # raw player rate
    for _ in range(iters):
        a = a.merge(off.rename("off_cur"), left_on="player", right_index=True, how="left")
        # defense allowed, adjusted for the quality of attackers they faced
        d = a.groupby("opp").apply(
            lambda g: (g["kill"] - (g["off_cur"] - league)).mean(), include_groups=False)
        a = a.drop(columns="off_cur").merge(d.rename("def_opp"), left_on="opp",
                                            right_index=True, how="left")
        # player rating, adjusted for the defenses they faced
        off = a.groupby("player").apply(
            lambda g: (g["kill"] - (g["def_opp"] - league)).mean(), include_groups=False)
        a = a.drop(columns="def_opp")
    return off  # opponent-adjusted player rating

def eb_shrink(k, n):
    def nll(p):
        aa, bb = np.exp(p); return -stats.betabinom.logpmf(k, n, aa, bb).sum()
    r = optimize.minimize(nll, np.log([8., 12.]), method="Nelder-Mead")
    aa, bb = np.exp(r.x); return aa, bb

def main():
    print("=" * 72)
    print("PILOT 9  Scouting rating engine - REAL NCAA women's volleyball (2024)")
    print("=" * 72)

    # (A) cross-league exchange rate: division baselines
    print("(A) CROSS-LEAGUE EXCHANGE RATE  (why raw stats aren't comparable)")
    for d in [1, 2, 3]:
        rate, n = division_baseline(f"wvb_pbp_div{d}_2024.csv")
        print(f"    Division {d}: baseline kill rate {rate:.3f}  ({n:,} attacks)")
    print("    -> the SAME kill% means different things by league strength.")
    print("       A rating that ignores this mis-ranks players across leagues.\n")

    # (B) opponent adjustment + shrinkage, within D1
    a = load_attacks("wvb_pbp_div1_2024.csv", with_opp=True)
    tot = a.groupby("player")["kill"].agg(["size", "sum"])
    tot.columns = ["n", "k"]
    qualified = tot[tot["n"] >= 100]            # scouting-relevant volume
    raw = (qualified["k"] / qualified["n"])
    adj = opp_adjust(a).reindex(qualified.index)
    aw, bw = eb_shrink(qualified["k"].values, qualified["n"].values)
    shrunk = (qualified["k"] + aw) / (qualified["n"] + aw + bw)

    print("(B) OPPONENT-ADJUSTED + UNCERTAINTY-AWARE RATING  (within D1)")
    print(f"    qualified players (>=100 attacks): {len(qualified):,}")
    # how much does adjusting for schedule reorder the leaderboard?
    raw_rank = raw.rank(ascending=False)
    adj_rank = adj.rank(ascending=False)
    moved = (raw_rank - adj_rank).abs()
    print(f"    players whose rank moves >=20 places after schedule adjustment: "
          f"{int((moved >= 20).sum()):,}  ({100*(moved>=20).mean():.0f}%)")
    print(f"    biggest riser: ranked #{int(raw_rank.loc[moved.idxmax()])} on raw stats,"
          f" #{int(adj_rank.loc[moved.idxmax()])} once schedule-adjusted")
    print(f"    corr(raw, adjusted) = {np.corrcoef(raw, adj)[0,1]:.3f}  "
          f"(high but NOT 1 -> real, defensible reordering)")
    # top-10 by the full engine (adjusted, then shrink-ordered for ties/small n)
    engine = (0.5*adj + 0.5*shrunk).sort_values(ascending=False)
    print("\n    Scouting shortlist (top 8 by the engine):")
    for i, (pid, sc) in enumerate(engine.head(8).items(), 1):
        print(f"      {i}. {pid[:34]:<34} rating {sc:.3f}  (raw {raw.loc[pid]:.3f}, "
              f"n={int(qualified.loc[pid,'n'])})")

if __name__ == "__main__":
    main()
