# Pre-registration addendum v2 (written after the v1 pilot, before any v2 output)

v1 problems: (i) the reference "corrected" priority used both recalls, so evaluating a
rule against it is partly circular; (ii) the margin rule was crude; (iii) equal flag
weights with a severity cap create ties.

## v2 additions
1. **Simulation truth (non-circular).** Each person's usual intake = per-variable shrunk
   2-day mean on the log(1+x) scale. Within-person day deviations = (day1 - day2)/sqrt(2)
   on the same scale, kept jointly across all variables for a donor person and given a
   random sign. Simulated days = usual + one donor's deviation vector, back-transformed.
   Truth = top priority of the usual intake (known by construction). We simulate 1-4 days
   per person (20 replicates) and report agreement with truth for 1, 2, 3 and 4 days.
2. **Confidence rule.** From day 1 alone, draw 200 plausible usual intakes per person
   (posterior mean = shrunk day 1, posterior variance = sb2*sw2/(sb2+sw2), per variable on
   the log scale). Confidence = share of draws whose top priority equals the day-1 top.
   Ask for a second day when confidence < c; c set on 2013-2016 so 30 % are asked;
   evaluated on 2017-2018 against the simulation truth, versus the v1 margin rule and a
   random 30 %.
3. **Top-3 coverage**: probability the true top priority is among the day-1 top three.
4. **Severity without a cap** (ties removed), equal weights. The dietitian's weights in
   `flags.csv` will replace these in the full study.
5. **Subgroups**: women 18-44; adults 65+; day 1 on a weekend vs weekday.

## Hypotheses (v2)
- **H5** One day recovers the true top priority for < 60 % of adults; two days for >= 15
  points more.
- **H6** The confidence rule (30 % asked) achieves at least half of the gain from asking
  everyone, and beats the random 30 % by >= 3 points (2017-2018).
- **H7** Top-3 coverage from one day >= 80 % (i.e. a 3-goal plan from one day is usually safe).
