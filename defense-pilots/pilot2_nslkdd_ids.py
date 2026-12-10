"""
Pilot 2 — Cyber defence / network intrusion detection on NSL-KDD.
Trains on KDDTrain+, tests on KDDTest+ (the realistic split: the test set
contains attack types NOT in training -> a genuine distribution shift, which
is why honest accuracy here is well below the ~99% people quote on random splits).
Two tasks: binary (attack vs normal) and 5-class (normal/DoS/Probe/R2L/U2R).
Multiple methods compared + a soft-voting ensemble.
"""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from xgboost import XGBClassifier

COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
"urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root",
"num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
"count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
"diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
"dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
"dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]

CAT = {**{a:"DoS" for a in "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm".split()},
       **{a:"Probe" for a in "satan ipsweep nmap portsweep mscan saint".split()},
       **{a:"R2L" for a in "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named".split()},
       **{a:"U2R" for a in "buffer_overflow loadmodule rootkit perl sqlattack xterm ps".split()}}

def load(p):
    df = pd.read_csv(p, header=None, names=COLS)
    df["cat"] = df["label"].map(lambda x: "normal" if x == "normal" else CAT.get(x, "other"))
    return df

tr, te = load("nslkdd/KDDTrain+.txt"), load("nslkdd/KDDTest+.txt")
cats = ["protocol_type", "service", "flag"]
num = [c for c in COLS if c not in cats + ["label", "difficulty"]]

# one-hot categoricals, align train/test columns
Xtr = pd.get_dummies(tr[cats + num], columns=cats)
Xte = pd.get_dummies(te[cats + num], columns=cats)
Xtr, Xte = Xtr.align(Xte, join="outer", axis=1, fill_value=0)
sc = StandardScaler().fit(Xtr[num]); Xtr[num] = sc.transform(Xtr[num]); Xte[num] = sc.transform(Xte[num])
Xtr, Xte = Xtr.values.astype(np.float32), Xte.values.astype(np.float32)

def models():
    return {
        "Logistic Reg":     LogisticRegression(max_iter=1000, n_jobs=-1),
        "Random Forest":    RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
        "HistGradientBoost":HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0),
        "XGBoost":          XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                                          colsample_bytree=0.8, n_jobs=-1, random_state=0, eval_metric="logloss"),
        "MLP (neural net)": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, random_state=0),
    }

def task(ytr, yte, name, multiclass):
    print(f"\n### {name}")
    print(f"{'model':<20} {'accuracy':>9} {'macro-F1':>9}")
    fitted = []
    for n, m in models().items():
        m.fit(Xtr, ytr); p = m.predict(Xte)
        print(f"{n:<20} {accuracy_score(yte, p):>9.3f} {f1_score(yte, p, average='macro'):>9.3f}")
        if n in ("Random Forest", "HistGradientBoost", "XGBoost"):
            fitted.append((n, m))
    ens = VotingClassifier(fitted, voting="soft", n_jobs=-1).fit(Xtr, ytr)
    p = ens.predict(Xte)
    print(f"{'ENSEMBLE (soft)':<20} {accuracy_score(yte, p):>9.3f} {f1_score(yte, p, average='macro'):>9.3f}")
    if multiclass:
        from sklearn.preprocessing import LabelEncoder
        print("  per-class recall:", dict(zip(le.classes_, np.round(recall_score(yte, p, average=None), 2))))

# Binary
task((tr["label"] != "normal").astype(int).values,
     (te["label"] != "normal").astype(int).values, "Binary: attack vs normal", False)
# Multiclass
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder().fit(pd.concat([tr["cat"], te["cat"]]))
task(le.transform(tr["cat"]), le.transform(te["cat"]), "5-class: normal/DoS/Probe/R2L/U2R", True)
print("\n(NSL-KDD KDDTest+ has novel attacks absent from training; honest accuracy ~75-82% binary,")
print(" and R2L/U2R recall is notoriously low — that gap is the real research story.)")
