# Deviation log
| Date | Change | Reason | Before/after results |
|---|---|---|---|
| 2026-12-04 | Empirical application uses Meridian only (least-squares engine dropped there) | Unregularised least squares is unidentified on the public dataset (contribution shares > 100% in the check run) | Before any full result |
| 2026-12-04 | Meridian MCMC: 2 chains x 500 kept draws | Compute budget (about 1-2 minutes per fit on a 2-core runner); R-hat reported for every fit, nothing dropped | Before any full result |
| 2026-12-06/08 | First full run: GitHub minutes ran out for 3 jobs; 2 main chunks and 4 Meridian tasks completed locally (Windows, Python 3.12, same seeds; `finish_local.py`). Results archived unchanged in `results_v1/` | Compute | After first run |
| 2026-12-08 | **Bug fix (affects all knot and Fourier arms):** the demeaned piece-wise linear time basis is rank deficient by one; the plain QR projection also removed an arbitrary extra time direction. Replaced by a rank-aware (SVD) projection. Main study rerun in full with the same seeds | Code error found in manuscript review (median change 2.7 points in a check of 8 worlds, up to ~100 points) | After first run |
| 2026-12-08 | Identification check applied to observed and imputed arms alike (the zero-variation observed week-effects arm previously returned extreme numbers) | Code error | After first run |
| 2026-12-08 | National models now choose their budget plan from national data only (previously their curves were applied to observed regional delivery) | Code error | After first run |
| 2026-12-08 | Added (exploratory, post-hoc): decision value of the pre-registered rule; rule v2 candidates tuned on even replications and tested on odd replications; "split" recommendation (national model for the reported TV ROI, regional model for the budget) | The first run showed the national model gave the best ROI but worse budget plans; labelled exploratory in the paper | After first run |
| 2026-12-08 | Meridian: added observed 8-knot arm on the same 40 datasets for a like-for-like knot contrast (M4b); the pre-registered M4 is still reported | The pre-registered observed contrast (default vs 26 knots) also changed the controls | After first run |
| 2026-12-08 | Real data: observed 8-knot fit, R-hat for every fit, second size proxy that does not use sales (average media share) | Manuscript review | After first run |
| 2026-12-08 | Runs on public 4-core GitHub runners (4 processes per job) | Compute | After first run |
