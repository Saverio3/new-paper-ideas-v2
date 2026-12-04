# Deviation log
| Date | Change | Reason | Before/after results |
|---|---|---|---|
| 2026-12-04 | Empirical application uses Meridian only (least-squares engine dropped there) | Unregularised least squares is unidentified on the public dataset (contribution shares > 100% in the check run) | Before any full result |
| 2026-12-04 | Meridian MCMC: 2 chains x 500 kept draws | Compute budget (about 1-2 minutes per fit on a 2-core runner); R-hat reported for every fit, nothing dropped | Before any full result |
