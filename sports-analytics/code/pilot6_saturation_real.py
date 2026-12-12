"""
PILOT 6 - Attack saturation on REAL data (NCAA D1 women's volleyball, 2024).

Hypothesis (ChatGPT idea #4, your MMM saturation problem):
  A hitter's kill rate falls as their SHARE of the team's attacks rises
  (fatigue, predictability, defensive focus) -> diminishing returns.
  BUT teams funnel attacks to a hitter when BEHIND (tough points), so a naive
  kill-rate-vs-share relationship is confounded by GAME STATE (score margin).

Design:
  - unit = player x match. kill_rate = kills/attempts; share = player's attempts
    / team attempts that match; margin = avg score margin while they attacked.
  - PLAYER FIXED EFFECTS (within-player demeaning) remove cross-player ability,
    so we estimate how a GIVEN hitter's kill rate moves when their share moves.
  - compare the share effect WITHOUT vs WITH the game-state control.

Data: media.githubusercontent.com/.../wvb_pbp_div1_2024.csv  (GitHub LFS, real NCAA).
"""
import numpy as np
import pandas as pd

FILES = ["wvb_pbp_div1_2024.csv", "wvb_pbp_div1_2023.csv"]
MIN_ATT = 5      # min attempts per player-match (so kill_rate is meaningful)
MIN_MATCH = 6    # min qualifying matches per player (so within-variation exists)

def load_attacks(path):
    df = pd.read_csv(path, dtype=str)
    ev = df["event"].values
    pl = df["player"].values
    nxt_ev = np.empty(len(ev), dtype=object); nxt_ev[:-1] = ev[1:]; nxt_ev[-1] = None
    nxt_pl = np.empty(len(pl), dtype=object); nxt_pl[:-1] = pl[1:]; nxt_pl[-1] = None
    is_att = ev == "Attack"
    same = nxt_pl == pl
    kill = is_att & same & np.isin(nxt_ev, ["Kill", "First ball kill"])
    a = df[is_att].copy()
    a["kill"] = kill[is_att].astype(int)
    # parse score "away-home"
    sc = a["score"].str.split("-", expand=True)
    away = pd.to_numeric(sc[0], errors="coerce")
    home = pd.to_numeric(sc[1], errors="coerce")
    is_home = (a["team"] == a["home_team"]).values
    own = np.where(is_home, home, away)
    opp = np.where(is_home, away, home)
    a["margin"] = own - opp
    a["match"] = a["date"] + "|" + a["away_team"] + "@" + a["home_team"]
    return a[["match", "team", "player", "kill", "margin"]].dropna(subset=["margin"])

def build_panel(att):
    # team attempts per match (for share denominator)
    tot = att.groupby(["match", "team"]).size().rename("team_att").reset_index()
    g = att.groupby(["match", "team", "player"]).agg(
        attempts=("kill", "size"), kills=("kill", "sum"), margin=("margin", "mean")
    ).reset_index()
    g = g.merge(tot, on=["match", "team"])
    g["kill_rate"] = g["kills"] / g["attempts"]
    g["share"] = g["attempts"] / g["team_att"]
    g = g[g["attempts"] >= MIN_ATT].copy()
    # keep players with enough qualifying matches (need within-player variation)
    cnt = g.groupby("player")["match"].transform("size")
    g = g[cnt >= MIN_MATCH].copy()
    return g

def within(g, cols):
    """Player fixed-effects: subtract each player's weighted mean (weight=attempts)."""
    out = g.copy()
    w = out["attempts"].values
    for c in cols:
        wm = out.groupby("player").apply(
            lambda d: np.average(d[c], weights=d["attempts"]), include_groups=False
        )
        out[c + "_d"] = out[c].values - out["player"].map(wm).values
    out["w"] = w
    return out

def wls_optimum(g, use_margin):
    reg = ["share_d", "sharesq_d"] + (["margin_d"] if use_margin else [])
    X = np.column_stack([g[c].values for c in reg])
    y = g["kill_rate_d"].values
    w = g["w"].values
    W = np.sqrt(w)[:, None]
    Xw = X * W; yw = y * np.sqrt(w)
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    b_share, b_sq = beta[0], beta[1]
    # within-FE optimum in share space: slope at mean + curvature. Report the
    # share level where marginal kill-rate gain = 0, relative to player mean share.
    opt_rel = -b_share / (2 * b_sq) if b_sq != 0 else np.nan
    return beta, b_share, b_sq, opt_rel

def main():
    att = pd.concat([load_attacks(f) for f in FILES], ignore_index=True)
    g = build_panel(att)
    g["sharesq"] = g["share"] ** 2
    g = within(g, ["kill_rate", "share", "sharesq", "margin"])

    n_pm = len(g); n_pl = g["player"].nunique(); n_m = g["match"].nunique()
    print("=" * 72)
    print("PILOT 6  Attack saturation - REAL NCAA D1 women's volleyball (2023-24)")
    print(f"player-match obs: {n_pm:,} | players: {n_pl:,} | matches: {n_m:,}")
    print(f"(player fixed effects; >={MIN_ATT} attempts/match; >={MIN_MATCH} matches/player)")
    print("=" * 72)

    # correlation of within-player share and kill rate (raw)
    r = np.corrcoef(g["share_d"], g["kill_rate_d"])[0, 1]
    rm = np.corrcoef(g["margin_d"], g["share_d"])[0, 1]
    print(f"within-player corr(share, kill_rate) = {r:+.3f}")
    print(f"within-player corr(margin, share)    = {rm:+.3f}  "
          f"({'funnel-when-behind confounding present' if rm<0 else 'no funnel'})")
    print("-" * 72)

    for use_margin in [False, True]:
        beta, bs, bq, opt = wls_optimum(g, use_margin)
        tag = "WITH game-state control" if use_margin else "NAIVE (no control) "
        slope_at_mean = bs  # marginal effect of share at the player's mean share
        print(f"{tag}:  d(kill_rate)/d(share) at mean = {slope_at_mean:+.3f}"
              f" | curvature = {bq:+.3f}"
              + (f" | margin coef = {beta[2]:+.4f}" if use_margin else ""))
    print("-" * 72)
    print("Reading: a negative slope = diminishing returns to feeding one hitter.")
    print("If the slope gets LESS negative once game state is controlled, part of")
    print("the apparent 'penalty' was really that stars get fed when losing.")

if __name__ == "__main__":
    main()
