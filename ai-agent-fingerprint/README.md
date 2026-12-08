# Paper: Fingerprinting & early-warning for AI coding agents

**One-line idea:** can you tell *which* AI model is driving an agent from its run, catch an AI running on a machine, and model how a self-copying rogue AI would spread?

## Components & key results
### 1. Fingerprint — which model is it? (strong)
4,964 real coding-agent runs, 10 models, tested on unseen tasks.

| Evidence seen | Accuracy (guess = 10%) |
|---|---|
| First 3 steps | 59% |
| First half | 74% |
| Whole run | 85% |

Knowing the true model does **not** help predict its next command (38.8% vs 37.8% generic). Claude Opus identified 97–98%.

### 2. Sensors — coverage maths
How many sensors to catch a stealthy vs aggressive agent; majority-vote naming hits 99% at 5 sightings (optimistic, assumes independent errors).

### 3. Detector — "is an AI running here?" (**fails**)
Relies on one signal (a big model file in memory), easy to hide; network-only variant false-alarms ~75% of unseen ordinary jobs. Does not work yet.

### 4. Epidemic model — rogue self-copying AI (simulation)
100k devices, 90 days, assumed numbers. Clear thresholds: holdout providers matter more than response speed once a few % refuse; cheapest/most-numerous devices are the biggest lever; network filtering alone fails.

## Honest publication read
Strong-but-known (fingerprinting is studied) + a failed detector + an assumption-driven simulation. Modest odds as one paper; fingerprinting alone fits a workshop, the epidemic model an AI-safety/policy venue. Target discussed: *Journal of Cybersecurity*.

## Provenance
Code & results lifted from `Saverio3/agent-context` (branch `main`): `pilots/{fingerprint,detector,epidemic,sensors}`, `results/*`.
