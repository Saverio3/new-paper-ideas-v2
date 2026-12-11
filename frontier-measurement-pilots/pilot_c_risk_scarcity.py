"""
Pilot C (#2) — Pricing autonomous-system risk when the data barely exists.

The core insurance problem for robots/AVs: you must assign a risk rate to each
operator, but incidents are RARE and exposure is wildly UNEQUAL — incumbents have
tens of millions of miles, new entrants a few thousand. Many operators have ZERO
recorded incidents, not because they're safe, but because they've barely driven.

Ground-truth simulation (we set each operator's TRUE crash rate), comparing:
  1. Naive empirical rate   c/exposure         (undefined/zero for new entrants)
  2. Laplace-smoothed        (c+.5)/(e+.5)      (common hack)
  3. Empirical-Bayes credibility (Gamma-Poisson partial pooling) + uncertainty
Scored by error vs the TRUE rate, overall and for the low-exposure operators —
where naive collapses and the actuarial method earns its keep.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

rng = np.random.default_rng(1)
J = 25                                   # operators
# TRUE crash rate per million miles (some safe ~1, some risky ~8); unknown in reality
true_rate = rng.lognormal(mean=np.log(3.0), sigma=0.6, size=J)
# exposure in million-miles: hugely skewed (0.01M .. ~40M)
miles = rng.lognormal(mean=np.log(0.5), sigma=1.8, size=J).clip(0.01, 60)
crashes = rng.poisson(true_rate * miles)

def nb_negll(p):                         # marginal NB likelihood to fit Gamma(a,b) prior
    a, b = np.exp(p)
    ll = gammaln(a + crashes) - gammaln(a) - gammaln(crashes + 1) \
         + a*np.log(b/(b+miles)) + crashes*np.log(miles/(b+miles))
    return -ll.sum()

a, b = np.exp(minimize(nb_negll, [np.log(3), np.log(1)], method="Nelder-Mead").x)
est = {
    "1. Naive empirical rate":        crashes / miles,
    "2. Laplace-smoothed":            (crashes + 0.5) / (miles + 0.5),
    "3. Empirical-Bayes credibility": (a + crashes) / (b + miles),   # Gamma-Poisson posterior mean
}

def rmse_log(e, tr):
    e = np.where(e <= 0, 1e-6, e)
    return np.sqrt(np.mean((np.log(e) - np.log(tr))**2))

low = miles < np.quantile(miles, 0.5)     # the data-scarce half
print(f"{J} operators; {int((crashes==0).sum())} have ZERO recorded crashes "
      f"(median exposure {np.median(miles):.2f}M miles).\n")
print(f"{'method':<34}{'RMSE(log rate) all':>18}{'scarce half':>14}")
for name, e in est.items():
    print(f"{name:<34}{rmse_log(e, true_rate):>18.3f}{rmse_log(e[low], true_rate[low]):>14.3f}")

# show the shrinkage on the scarcest zero-crash operator
j = np.where(crashes == 0, miles, np.inf).argmin()
print(f"\nExample — a new entrant with {crashes[j]} crashes in {miles[j]:.3f}M miles "
      f"(true rate {true_rate[j]:.1f}/M):")
print(f"   naive says {est['1. Naive empirical rate'][j]:.2f}/M  (i.e. 'perfectly safe' — unusable)")
print(f"   credibility says {est['3. Empirical-Bayes credibility'][j]:.2f}/M, shrunk toward the "
      f"fleet mean {a/b:.2f}/M with wide uncertainty.")
print(f"\nFitted population prior: Gamma(a={a:.2f}, b={b:.2f}) -> mean {a/b:.2f} crashes/M miles.")
