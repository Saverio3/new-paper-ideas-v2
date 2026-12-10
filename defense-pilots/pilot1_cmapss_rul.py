"""
Pilot 1 — Predictive maintenance / Remaining-Useful-Life on NASA C-MAPSS.
Multiple methods compared + ensemble. Metrics: RMSE and the NASA asymmetric
score (penalises LATE predictions harder — the realistic maintenance cost).
"""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

DATA = "cmaps_try2/CMAPSSData"
RUL_CAP = 125
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

def load(fd):
    tr = pd.read_csv(f"{DATA}/train_{fd}.txt", sep=r"\s+", header=None, names=COLS)
    te = pd.read_csv(f"{DATA}/test_{fd}.txt", sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(f"{DATA}/RUL_{fd}.txt", sep=r"\s+", header=None).values.ravel()
    # target: piecewise-linear RUL, capped
    mx = tr.groupby("unit")["cycle"].transform("max")
    tr["RUL"] = np.minimum(mx - tr["cycle"], RUL_CAP)
    return tr, te, rul

def prep(tr, te, multi_regime):
    sensors = [f"s{i}" for i in range(1, 22)]
    ops = ["op1", "op2", "op3"]
    feats = ops + sensors
    Xtr, Xte = tr[feats].astype(float).copy(), te[feats].astype(float).copy()
    if multi_regime:  # FD002/FD004: 6 operating regimes -> normalise within regime
        km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(tr[ops])
        tr_r, te_r = km.predict(tr[ops]), km.predict(te[ops])
        for r in range(6):
            sc = StandardScaler().fit(Xtr.loc[tr_r == r, sensors])
            Xtr.loc[tr_r == r, sensors] = sc.transform(Xtr.loc[tr_r == r, sensors])
            if (te_r == r).any():
                Xte.loc[te_r == r, sensors] = sc.transform(Xte.loc[te_r == r, sensors])
    else:
        sc = StandardScaler().fit(Xtr[sensors])
        Xtr[sensors] = sc.transform(Xtr[sensors]); Xte[sensors] = sc.transform(Xte[sensors])
    # drop near-constant columns (no signal)
    keep = [c for c in feats if Xtr[c].std() > 1e-6]
    return Xtr[keep].values, tr["RUL"].values, Xte[keep].values

def nasa_score(pred, true):
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d/13)-1, np.exp(d/10)-1)))

def last_cycle(te):
    return te.groupby("unit").cumcount(ascending=False) == 0  # mask of last row per unit

MODELS = {
    "Ridge (linear)":      lambda: Ridge(alpha=1.0),
    "Random Forest":       lambda: RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0),
    "HistGradientBoost":   lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0),
    "XGBoost":             lambda: XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03,
                                                subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0),
    "MLP (neural net)":    lambda: MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=0),
}

def run(fd, multi):
    tr, te, rul = load(fd)
    Xtr, ytr, Xte_full = prep(tr, te, multi)
    mask = last_cycle(te).values
    Xte = Xte_full[mask]                      # one row per engine (its last observed cycle)
    print(f"\n### {fd}  (train rows {len(tr):,}, test engines {len(rul)})")
    print(f"{'model':<20} {'RMSE':>7} {'NASA score':>11}")
    preds = {}
    for name, mk in MODELS.items():
        m = mk().fit(Xtr, ytr)
        p = np.clip(m.predict(Xte), 0, RUL_CAP)
        preds[name] = p
        print(f"{name:<20} {np.sqrt(mean_squared_error(rul, p)):>7.2f} {nasa_score(p, rul):>11.1f}")
    ens = np.mean([preds[k] for k in ("Random Forest", "HistGradientBoost", "XGBoost")], axis=0)
    print(f"{'ENSEMBLE (RF+HGB+XGB)':<20} {np.sqrt(mean_squared_error(rul, ens)):>7.2f} {nasa_score(ens, rul):>11.1f}")

for fd, multi in (("FD001", False), ("FD004", True)):
    run(fd, multi)
print("\n(reference: strong deep-learning papers reach ~12 RMSE on FD001, ~20 on FD004)")
