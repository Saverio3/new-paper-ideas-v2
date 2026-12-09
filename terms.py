"""Pre-registered search terms (fixed before any data were downloaded).

Treated: brands whose advertised products are mostly 'less healthy' (HFSS) and in
scope of the UK restrictions (TV pre-9pm + paid online ban, in force 5 Jan 2026,
voluntary compliance from 1 Oct 2025). Brand-only ads remain legal, so the
expected effect is small: that is part of what the study measures.
Placebo food: zero-sugar / not-HFSS / out-of-scope brands that face no ban.
Placebo non-food: large consumer brands unrelated to food.
Only brand names used under the same name in all six markets are included.
"""
TREATED = ["Pringles", "Doritos", "Haribo", "Skittles", "Maltesers", "KitKat", "Oreo", "Nutella",
           "Kinder", "Cadbury", "Ben & Jerry's", "Krispy Kreme", "Coca-Cola", "Fanta", "Red Bull",
           "McDonald's", "KFC", "Burger King", "Domino's", "Pizza Hut", "Papa John's", "Uber Eats"]
PLACEBO_FOOD = ["Coke Zero", "Diet Coke", "Heinz", "Alpro", "Activia", "Nescafe", "Barilla", "Lipton"]
PLACEBO_NONFOOD = ["Nike", "IKEA", "Netflix", "Spotify", "Lego"]
TERMS = TREATED + PLACEBO_FOOD + PLACEBO_NONFOOD
GROUP = {**{t: "treated" for t in TREATED}, **{t: "placebo_food" for t in PLACEBO_FOOD},
         **{t: "placebo_nonfood" for t in PLACEBO_NONFOOD}}
GEOS = ["GB", "IE", "US", "CA", "AU", "NZ"]  # GB treated; others donors (no comparable ban)
TIMEFRAME = "2022-01-02 2026-12-05"          # < 5 years -> weekly resolution
BAN_DATE = "2026-01-05"                       # statutory start
VOLUNTARY_DATE = "2025-10-01"                 # industry voluntary compliance
