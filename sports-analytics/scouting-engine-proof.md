# Volleyball scouting rating engine — proof on real NCAA data (2024)

Product context: Volleybox (volleybox.net) is the "Transfermarkt for volleyball" —
a free community database of players/transfers/clubs with NO market values, NO
analytics, NO scouting tools. The whitespace is the data-driven RATING/SCOUTING
layer. This proves that layer's core engine on real data.

## (A) Cross-league exchange rate — why raw stats aren't comparable
Baseline kill rate by NCAA division (proxy for leagues of differing strength):
- Division 1: 0.346
- Division 2: 0.327
- Division 3: 0.304
The same kill% is worth more in a stronger league. A rating that ignores this
over-ranks weak-league stat-padders. (For EU, calibrate the exchange rate using
CEV Champions League / Cup matches, which connect the national leagues.)

## (B) Opponent-adjusted + uncertainty-aware rating (within D1)
- 2,638 qualified players (>=100 attacks).
- 88% of players move >=20 leaderboard places after schedule adjustment.
- corr(raw, adjusted) = 0.965 — high but a real, defensible reordering.
- The engine catches stat-padders: one player sitting ~#900 on raw kill% drops to
  ~#1,700 once you account for the weak defenses they padded against.
- Top-of-shortlist is face-valid (e.g. Andi Jackson, a genuine elite NCAA hitter,
  comes out #1).

Engine = opponent-strength adjustment (SRS-style) + empirical-Bayes shrinkage for
small samples. This is the thing Volleybox and fan stat sites cannot do.
