"""
PILOT 5  (ChatGPT startup idea #3) - Sponsorship experimentation as a service.

This is your MMM / incrementality edge, not sport-specific. A brand sponsors clubs
in some regions; did it actually lift sales? Naive "treated vs rest" or "before vs
after" is biased because brands sponsor where they are ALREADY strong / growing.
A geo experiment (diff-in-diff / matched controls) recovers the true lift, and you
can quote a minimum detectable effect (MDE) BEFORE spending - the product's pitch.

Ground truth: we SET the true lift, then see which estimator recovers it.

Methods:
  1. Naive post (treated vs control, post period only)   -> biased by selection
  2. Naive pre/post (treated regions only)               -> biased by trend
  3. Diff-in-differences (treated vs control, pre vs post)-> unbiased
Plus: a simulation-based minimum detectable effect (the planning deliverable).
"""
import numpy as np

RNG = np.random.default_rng(55)
TRUE_LIFT = 0.03     # +3% sales in sponsored regions

def simulate(rng, n_regions=60, weeks=52, treat_frac=0.4):
    # region baseline sales level + a common seasonal/national trend
    base = rng.normal(100, 20, n_regions)
    growth = rng.normal(0, 0.03, n_regions)                 # region-specific trend
    # SELECTION: bigger & faster-growing regions are chosen to be sponsored
    score = (base - base.mean()) / base.std() + 2 * growth
    p = 1 / (1 + np.exp(-1.3 * score))
    treated = rng.uniform(size=n_regions) < p
    t = np.arange(weeks)
    launch = weeks // 2
    national = 1 + 0.002 * t                                  # shared trend
    sales = np.zeros((n_regions, weeks))
    for r in range(n_regions):
        trend = 1 + growth[r] * (t / weeks)
        series = base[r] * national * trend
        if treated[r]:
            series = series * np.where(t >= launch, 1 + TRUE_LIFT, 1.0)
        sales[r] = series * (1 + rng.normal(0, 0.03, weeks))
    return sales, treated, launch

def naive_post(sales, treated, launch):
    post = sales[:, launch:].mean(1)
    return (post[treated].mean() - post[~treated].mean()) / post[~treated].mean()

def naive_prepost(sales, treated, launch):
    pre = sales[treated, :launch].mean()
    post = sales[treated, launch:].mean()
    return (post - pre) / pre

def did(sales, treated, launch):
    tr_pre = sales[treated, :launch].mean()
    tr_post = sales[treated, launch:].mean()
    co_pre = sales[~treated, :launch].mean()
    co_post = sales[~treated, launch:].mean()
    # ratio diff-in-diff (percentage lift)
    return (tr_post / tr_pre) - (co_post / co_pre)

def main():
    N = 400
    res = {"naive_post": [], "naive_prepost": [], "diff_in_diff": []}
    for _ in range(N):
        sales, treated, launch = simulate(RNG)
        res["naive_post"].append(naive_post(sales, treated, launch))
        res["naive_prepost"].append(naive_prepost(sales, treated, launch))
        res["diff_in_diff"].append(did(sales, treated, launch))

    print("=" * 68)
    print("PILOT 5  Sponsorship geo-experiment - recovering true incremental lift")
    print(f"(TRUE lift = +{TRUE_LIFT*100:.1f}%; {N} simulated campaigns, 60 regions)")
    print("=" * 68)
    print(f"{'method':<20}{'est lift %':>12}{'bias (pp)':>12}")
    for m in ["naive_post", "naive_prepost", "diff_in_diff"]:
        arr = np.array(res[m]) * 100
        print(f"{m:<20}{arr.mean():>12.2f}{arr.mean()-TRUE_LIFT*100:>12.2f}")
    print("-" * 68)

    # Minimum detectable effect from the estimator's OWN sampling variability.
    # The sampling SD of the DiD estimate across repeated campaigns IS the standard
    # error of the design. For 80% power at a two-sided 5% test: lift/SE >= 2.80.
    from scipy.stats import norm
    did_sd = np.array(res["diff_in_diff"]).std()
    mde80 = 2.80 * did_sd * 100
    print(f"DiD sampling SD = {did_sd*100:.2f}pp  ->  minimum detectable effect")
    print(f"(80% power) = {mde80:.2f}%")
    for lift in [0.005, 0.01, 0.02, 0.03]:
        power = norm.cdf(lift / did_sd - 1.96) * 100
        print(f"  true lift {lift*100:>4.1f}%  ->  detection power {power:>4.0f}%")
    print("This MDE is the planning deliverable: you tell the client the smallest")
    print("lift this design can reliably measure BEFORE they sign the cheque.")

if __name__ == "__main__":
    main()
