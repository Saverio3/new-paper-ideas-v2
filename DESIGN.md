# Pre-registration (stage 1): Do GLP-1 medicines raise births? Medicaid obesity-coverage expansions as a natural experiment

Stage 1 (this pilot) uses only the Medicaid State Drug Utilization Data (SDUD)
and pre-specified assumptions; birth outcomes are not yet downloaded.

## Design (full study)
States choose whether Medicaid covers GLP-1s for obesity, and adopted at different
times. Staggered difference-in-differences (Callaway-Sant'Anna; stacked event study)
on state-year (or state-quarter, provisional data) Medicaid-paid births, overall and
by pre-pregnancy BMI group, with births to privately insured mothers as a within-state
control group (triple difference). Data: CDC WONDER natality (state x year x payer x
pre-pregnancy BMI; web export, because the API forbids state queries).

## Stage 1 pre-specified steps
1. **Coverage onset** from SDUD: the first quarter from which obesity-labelled
   GLP-1 prescriptions (Wegovy, Zepbound, Saxenda) stay at or above 20 per 10,000
   Medicaid prescriptions in every later quarter. Cross-checked against published lists.
2. **First stage**: event study of obesity-labelled and diabetes-labelled GLP-1
   prescriptions per 10,000 around onset (covered vs never-covered states).
3. **Power**: expected % change in Medicaid births in covered states under ranges for
   the share of use by women 18-44 (20-40 %), annual birth probability (5-7 %) and
   fertility lift on GLP-1 (10-50 %); minimum detectable effect for residual state-year
   SD of log births of 1-2 %.
4. **Verdict**: GO to stage 2 if at least half of the scenarios are detectable;
   BORDERLINE if 20-50 %; NO-GO below 20 %.
