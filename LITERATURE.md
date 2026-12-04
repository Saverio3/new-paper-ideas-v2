# The Geography Trap — reference list for the literature review
Status: [V] verified this session (title, authors, venue); [C] check exact details before citing.

## 1. MMM foundations, Meridian and Robyn
- [C] Jin, Y., Wang, Y., Sun, Y., Chan, D., Koehler, J. (2017). Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects. Google Inc.
- [C] Sun, Y., Wang, Y., Jin, Y., Chan, D., Koehler, J. (2017). Geo-level Bayesian Hierarchical Media Mix Modeling. Google Inc. (Google's page lists Wang and Koehler; Meridian docs cite "Sun et al. 2017". Confirm author list from the PDF.) Key line: geo estimates deteriorate as more media are imputed from national data.
- [V] Chan, D., Perry, M. (2017). Challenges and Opportunities in Media Mix Modeling. Google Inc.
- [V] Google Meridian documentation: "Geo-level modeling / national-level media in a geo model" (population-share imputation), "Input data" (KPI and media population-scaled), "Setting knots" (geo default knots = n_times). Cite with access dates; Meridian 2.2.2 source: the context validator refuses media with no geo variation when knots = n_times.
- [C] Ng, E., Wang, Z., Dai, A. (2021). Bayesian Time Varying Coefficient Model with Applications to Marketing Mix Modeling. arXiv (Meridian's time-effects reference).
- [V] Runge, J., Skokan, I., Zhou, G., Pauwels, K. (2024). Packaging Up Media Mix Modeling: An Introduction to Robyn's Open-Source Approach. arXiv:2403.14674 / MSI Working Paper.
- [V] Runge, J., Pauwels, K. (2026). Open-Source Media and Marketing Mix Modeling: Overview, Challenges, Opportunities. MSI Report 26-106.
- Hanssens, D., Parsons, L., Schultz, R. (2001). Market Response Models (2nd ed.). Kluwer.
- [C] Leeflang, P., Wieringa, J., Bijmolt, T., Pauwels, K. (2017). Advanced Methods for Modeling Markets. Springer.

## 2. Aggregation, ecological inference and disaggregation (Reviewer 2 asked for this literature in Paper 1)
- Theil, H. (1954). Linear Aggregation of Economic Relations. North-Holland.
- Grunfeld, Y., Griliches, Z. (1960). Is Aggregation Necessarily Bad? Review of Economics and Statistics.
- Robinson, W. S. (1950). Ecological Correlations and the Behavior of Individuals. American Sociological Review.
- King, G. (1997). A Solution to the Ecological Inference Problem. Princeton University Press.
- Openshaw, S. (1984). The Modifiable Areal Unit Problem. Geo Books.
- [V] Christen, M., Gupta, S., Porter, J., Staelin, R., Wittink, D. (1997). Using Market-Level Data to Understand Promotion Effects in a Nonlinear Model. Journal of Marketing Research 34(3), 322-334.
- Allenby, G., Rossi, P. (1991). There Is No Aggregation Bias: Why Macro Logit Models Work. Journal of Business & Economic Statistics.
- Tellis, G., Franses, P. H. (2006). Optimal Data Interval for Estimating Advertising Response. Marketing Science.
- Chow, G., Lin, A. (1971). Best Linear Unbiased Interpolation, Distribution, and Extrapolation of Time Series by Related Series. Review of Economics and Statistics.
- Fay, R., Herriot, R. (1979). Estimates of Income for Small Places. JASA. / Rao, J. N. K., Molina, I. (2015). Small Area Estimation (2nd ed.). Wiley.
- Own work: "The Frequency Trap" (Journal of Advertising Research, under revision).

## 3. Proxy regressors, measurement error and aggregate regressors in micro data (the false-precision mechanism)
- Moulton, B. (1990). An Illustration of a Pitfall in Estimating the Effects of Aggregate Variables on Micro Units. Review of Economics and Statistics. (Central: aggregate regressors in unit-level regressions give understated standard errors.)
- Berkson, J. (1950). Are There Two Regressions? JASA.
- Carroll, R., Ruppert, D., Stefanski, L., Crainiceanu, C. (2006). Measurement Error in Nonlinear Models (2nd ed.). Chapman & Hall.
- Fuller, W. (1987). Measurement Error Models. Wiley.
- Driscoll, J., Kraay, A. (1998). Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data. REStat. / Cameron, A. C., Gelbach, J., Miller, D. (2011). Robust Inference with Multiway Clustering. JBES.

## 4. Identification with fixed effects, partial identification and priors
- Wooldridge, J. (2010). Econometric Analysis of Cross Section and Panel Data (2nd ed.). MIT Press.
- Angrist, J., Pischke, J.-S. (2009). Mostly Harmless Econometrics. Princeton.
- Imai, K., Kim, I. S. (2021). On the Use of Two-Way Fixed Effects Regression Models for Causal Inference with Panel Data. Political Analysis.
- Poirier, D. (1998). Revising Beliefs in Nonidentified Models. Econometric Theory.
- Gustafson, P. (2015). Bayesian Inference for Partially Identified Models. CRC Press.
- Gelman, A., et al. (2013). Bayesian Data Analysis (3rd ed.). CRC.
- [C] Kallioinen, N., Paananen, T., Bürkner, P.-C., Vehtari, A. (2024). Detecting and Diagnosing Prior and Likelihood Sensitivity with Power-Scaling. Statistics and Computing.

## 5. Regional variation as identification of advertising effects (empirical)
- Shapiro, B., Hitsch, G., Tuchman, A. (2021). TV Advertising Effectiveness and Profitability: Generalizable Results from 288 Brands. Econometrica.
- Shapiro, B. (2018). Positive Spillovers and Free Riding in Advertising of Prescription Pharmaceuticals. Journal of Political Economy.
- Hartmann, W., Klapper, D. (2018). Super Bowl Ads. Marketing Science.
- Lewis, R., Rao, J. (2015). The Unfavorable Economics of Measuring the Returns to Advertising. Quarterly Journal of Economics.
- Blake, T., Nosko, C., Tadelis, S. (2015). Consumer Heterogeneity and Paid Search Effectiveness. Econometrica.
- Gordon, B., Zettelmeyer, F., Bhargava, N., Chapsky, D. (2019). A Comparison of Approaches to Advertising Measurement. Marketing Science.
- [C] Gordon, B., Moakler, R., Zettelmeyer, F. (2023). Close Enough? A Large-Scale Exploration of Non-Experimental Approaches to Advertising Measurement. Marketing Science.

## 6. Geo experiments and calibration
- Vaver, J., Koehler, J. (2011). Measuring Ad Effectiveness Using Geo Experiments. Google.
- [C] Kerman, J., Wang, P., Vaver, J. (2017). Estimating Ad Effectiveness Using Geo Experiments in a Time-Based Regression Framework. Google.
- [V] Chen, A., Au, T. (2022). Robust Causal Inference for Incremental Return on Ad Spend with Randomized Paired Geo Experiments. Annals of Applied Statistics 16(1), 1-20.
- [C] Google (2023-2024). Media mix model calibration with Bayesian priors (Meridian calibration paper; confirm authors).

## 7. Recent critiques of MMM validity (position the paper against these)
- [C] Dew, R., Padilla, N., Shchetkina, A. (2026). "Your MMM is Broken: Identification of Nonlinear and Time-varying Effects in Marketing Mix Models." (confirm venue/status)
- [C] "When Predictive Fit Misleads: Selecting Marketing Mix Models Using Experimental RoAS Benchmarks" (2026), arXiv:2611.06111 (confirm authors).
- Shehu, E., Zantedeschi, D., Naik, P. (2026) (as cited in Paper 1).
- [C] Chen, D., et al. (2018). Bias Correction for Paid Search in Media Mix Modeling. Google.

## 8. Simulation design, calibration anchors, decisions
- Morris, T., White, I., Crowther, M. (2019). Using Simulation Studies to Evaluate Statistical Methods. Statistics in Medicine.
- Sethuraman, R., Tellis, G., Briesch, R. (2011). How Well Does Advertising Work? Generalizations from Meta-Analysis of Brand Advertising Elasticities. Journal of Marketing Research.
- Dubé, J.-P., Hitsch, G., Manchanda, P. (2005). An Empirical Model of Advertising Dynamics. Quantitative Marketing and Economics.
- [V] Smith, J., Winkler, R. (2006). The Optimizer's Curse: Skepticism and Postdecision Surprise in Decision Analysis. Management Science 52(3), 311-322. (for the promise-gap metric)

## 9. Data sources
- Robyn demo data (dt_simulated_weekly), Meta Robyn package.
- OECD composite consumer confidence, United Kingdom (monthly).
- "Sample Media Spend Data" (Kaggle), 26 regions x 113 weeks (provenance to be described cautiously; likely anonymised or synthetic).
