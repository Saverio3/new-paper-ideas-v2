"""
Pilot 3 — Trauma/shock early-warning on VitalDB (intra-operative hypotension).

Task (the canonical VitalDB ML task): predict a HYPOTENSION/shock event
5 minutes BEFORE it happens, from the preceding vital-sign trends.
Label: mean arterial pressure (MAP) < 65 mmHg sustained, in the window
t+5min .. t+15min. Features: trend stats of MAP/HR/SpO2 over the last 10 min.
Patient-level train/test split. Multiple models compared + ensemble.

VitalDB is OPEN (no credentialing) but must be downloaded over the internet
(the vitaldb python package) — can't run inside Claude's sandbox. See RUNME.md.

USAGE:  python pilot3_vitaldb_shock.py --n_cases 400
"""
import argparse, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import vitaldb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

MAP_TRK, HR_TRK, SPO2_TRK = "Solar8000/ART_MBP", "Solar8000/HR", "Solar8000/PLETH_SPO2"
THRESH, WIN, LEAD, HORIZON = 65.0, 10, 5, 10   # mmHg, minutes

def build(caseid):
    """Return list of (features, label) samples for one case, at 1-min resolution."""
    v = vitaldb.load_case(caseid, [MAP_TRK, HR_TRK, SPO2_TRK], interval=60)  # (T,3), 1-min
    if v is None or len(v) < WIN + LEAD + HORIZON:
        return []
    map_, hr, spo2 = v[:, 0], v[:, 1], v[:, 2]
    out = []
    for t in range(WIN, len(v) - LEAD - HORIZON):
        cur = map_[t-1]
        if not np.isfinite(cur) or cur < THRESH:     # skip if already hypotensive/missing
            continue
        fut = map_[t+LEAD:t+LEAD+HORIZON]
        if not np.isfinite(fut).any():
            continue
        y = int(np.nanmin(fut) < THRESH)             # hypotension in the horizon?
        feats = []
        for sig in (map_[t-WIN:t], hr[t-WIN:t], spo2[t-WIN:t]):
            s = sig[np.isfinite(sig)]
            if len(s) < 3:
                s = np.array([np.nan, np.nan, np.nan])
            feats += [np.nanmean(s), np.nanstd(s), np.nanmin(s), np.nanmax(s),
                      s[-1], np.polyfit(range(len(s)), s, 1)[0] if len(s) > 1 else 0.0]
        if np.all(np.isfinite(feats)):
            out.append((feats, y, caseid))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n_cases", type=int, default=400); a = ap.parse_args()
    caseids = vitaldb.find_cases([MAP_TRK, HR_TRK, SPO2_TRK])[:a.n_cases]
    print(f"building samples from {len(caseids)} cases...")
    rows = []
    for i, c in enumerate(caseids):
        rows += build(c)
        if i % 50 == 0:
            print(f"  {i}/{len(caseids)} cases, {len(rows)} samples", flush=True)
    X = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); g = np.array([r[2] for r in rows])
    print(f"samples {len(y):,}  positives {y.mean():.1%}")

    # patient-level split (no case in both train and test)
    uniq = np.array(sorted(set(g))); rng = np.random.default_rng(0); rng.shuffle(uniq)
    test_cases = set(uniq[:len(uniq)//5]); mask = np.array([c in test_cases for c in g])
    Xtr, Xte, ytr, yte = X[~mask], X[mask], y[~mask], y[mask]
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

    models = {
        "Logistic Reg":      LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest":     RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced", random_state=0),
        "HistGradientBoost": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0),
        "XGBoost":           XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8,
                                           colsample_bytree=0.8, n_jobs=-1, eval_metric="logloss",
                                           scale_pos_weight=(1-y.mean())/y.mean(), random_state=0),
        "MLP (neural net)":  MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=0),
    }
    print(f"\n{'model':<20} {'AUROC':>7} {'AUPRC':>7}   (base rate {yte.mean():.1%})")
    fitted = []
    for n, m in models.items():
        m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
        print(f"{n:<20} {roc_auc_score(yte, p):>7.3f} {average_precision_score(yte, p):>7.3f}")
        if n in ("Random Forest", "HistGradientBoost", "XGBoost"):
            fitted.append((n, m))
    ens = VotingClassifier(fitted, voting="soft", n_jobs=-1).fit(Xtr, ytr)
    p = ens.predict_proba(Xte)[:, 1]
    print(f"{'ENSEMBLE (soft)':<20} {roc_auc_score(yte, p):>7.3f} {average_precision_score(yte, p):>7.3f}")
    print("\n(reference: published hypotension-prediction AUROCs are ~0.90+ using the ART waveform;")
    print(" this trend-only version is a feasibility baseline — add waveform features to push higher.)")

if __name__ == "__main__":
    main()
