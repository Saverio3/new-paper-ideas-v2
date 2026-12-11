"""
Pilot A (#1) — Why naive agent/LLM leaderboards give the wrong ranking,
and a rigorous fix.

Reality of agent evals: each model is run on a SMALL, UNEQUAL set of tasks, and
stronger models tend to get pushed onto harder tasks (selection). So a naive
"average success rate" leaderboard confounds model ABILITY with task DIFFICULTY.

Ground-truth simulation (we know each model's true ability), comparing:
  1. Naive accuracy           — mean success rate (what most leaderboards report)
  2. Bradley-Terry / Elo      — model-vs-task "contests" (Chatbot-Arena style)
  3. Bayesian hierarchical    — model ability as fixed effect, task difficulty as
                                a random effect (partial pooling) + uncertainty
Scored by: Spearman rank-correlation to TRUE ability, and how often each method
puts the truly-best model at #1. We also show the naive #1 is not even stable
under bootstrap.
"""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

M, T = 10, 60                     # 10 models, 60 tasks
rng = np.random.default_rng(0)

def make_dataset(seed):
    r = np.random.default_rng(seed)
    ability = r.normal(0, 1.0, M)                 # TRUE latent model ability
    diff = r.normal(0, 1.2, T)                     # task difficulty
    rows = []
    for m in range(M):
        # selection: stronger models get a harder task mix (confounding)
        w = np.exp(1.1 * ability[m] * (diff - diff.mean()))
        w /= w.sum()
        tasks = r.choice(T, size=18, replace=False, p=w)   # ~18 tasks/model, unequal
        for t in tasks:
            for _ in range(r.integers(1, 4)):               # 1-3 runs each (small n)
                p = 1/(1+np.exp(-(ability[m] - diff[t])))
                rows.append((m, t, int(r.random() < p)))
    return ability, pd.DataFrame(rows, columns=["model", "task", "y"])

def naive(df):
    return df.groupby("model")["y"].mean().reindex(range(M)).values

def bradley_terry(df):
    # BT MLE = logistic regression of success on (model indicators - task indicators)
    Xm = np.eye(M)[df["model"].values]; Xt = np.eye(T)[df["task"].values]
    X = np.hstack([Xm, -Xt])
    lr = LogisticRegression(penalty="l2", C=5.0, fit_intercept=False, max_iter=2000).fit(X, df["y"])
    return lr.coef_.ravel()[:M]

def bayes_hier(df):
    d = df.copy(); d["model"] = d["model"].astype("category"); d["task"] = d["task"].astype("category")
    # model = fixed effects, task difficulty = random effect (partial pooling)
    md = BinomialBayesMixedGLM.from_formula("y ~ C(model)", {"task": "0 + C(task)"}, d)
    res = md.fit_vb()
    fe = res.fe_mean                                  # intercept + model contrasts
    ab = np.concatenate([[0.0], fe[1:M]])             # model 0 is reference
    return ab - ab.mean()

REPS = 60
rows = []
for s in range(REPS):
    ability, df = make_dataset(s)
    tr = ability.argsort()
    for name, est in [("Naive accuracy", naive(df)),
                      ("Bradley-Terry/Elo", bradley_terry(df)),
                      ("Bayesian hierarchical", bayes_hier(df))]:
        rho = spearmanr(est, ability).correlation
        top1 = int(np.argmax(est) == np.argmax(ability))
        rows.append((name, rho, top1))

res = pd.DataFrame(rows, columns=["method", "rho", "top1"]).groupby("method").agg(
    spearman_to_truth=("rho", "mean"), picks_true_best=("top1", "mean")).reindex(
    ["Naive accuracy", "Bradley-Terry/Elo", "Bayesian hierarchical"])
print("Recovering the TRUE model ranking (avg over 60 simulated eval runs):\n")
print(f"{'method':<24}{'Spearman→truth':>16}{'picks #1 right':>16}")
for name, r in res.iterrows():
    print(f"{name:<24}{r.spearman_to_truth:>16.3f}{r.picks_true_best:>15.0%}")

# bootstrap instability of the NAIVE leaderboard on one dataset
_, df = make_dataset(123)
boot_top = []
for _ in range(400):
    b = df.sample(frac=1, replace=True)
    boot_top.append(np.argmax(naive(b).round(6)))
u, c = np.unique(boot_top, return_counts=True)
share = dict(zip(u, (c/c.sum()).round(2)))
print(f"\nNaive leaderboard instability: across 400 bootstraps the #1 model changes;")
print(f"top spot is held by model {max(share,key=share.get)} only {max(share.values()):.0%} of the time "
      f"({len(share)} different models reach #1).")
