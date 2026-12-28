# Final results, 28 December 2026

Run once, on commit `dca384c`, after the plan was merged:
`bash audit/run_all.sh`, 14:48 to 15:29 UTC, 41 minutes, no errors, on CPU.
The rules were fixed before in [PLAN.md](PLAN.md). Nothing was changed or
repeated after the results were seen. The five main tests were then recalculated
with separate code and came out the same.

## The five main tests

Exposure: 0.5 means that an attacker can only guess whether a patient was in the
training data; 1.0 means certainty. AUROC: 0.5 is guessing, 1.0 is perfect.

| | Claim | Result | Adjusted p | Holds? |
|---|---|---|---|---|
| T1 | A 15-patient hospital does better with the federated model than with its best own model | AUROC for death +0.063 (95% CI 0.016 to 0.111) | 0.0099 | **Yes** |
| T2 | Transplant patients are the most exposed to partner hospitals | 0.685 against 0.574, +0.111 | 0.0003 | **Yes** |
| T3 | Protected training (ε = 3) lowers their exposure | 0.685 to 0.580, a drop of 0.106 (0.085 to 0.128) | < 0.0001 | **Yes** |
| T4 | At ε = 3, transplant is predicted better with encryption than without | AUROC +0.011 (-0.006 to 0.028) | 0.098 | **No** |
| T5 | Rarity raises exposure, at three real heart hospitals | 0.134 higher at 5% than at 50% (0.127 to 0.149, resampling patients and cohorts) | < 0.0001 | **Yes** |

T1 to T4 confirm a pilot on the same patients. T5 had never been looked at.

## What the plan now requires

- **T4 failed**, so "encryption pays for the noise" leaves the title and the
  abstract. We report the difference and its interval.
- **T1 is worded as "gains from the federated model", not "gains from
  contributing".** A 15-patient hospital does just as well by only receiving the
  model: -0.0005 (-0.005 to 0.004).

## The cost of protection

| AUROC | Ordinary training | Protected, ε = 3 | Loss |
|---|---|---|---|
| Death | 0.849 | 0.842 | 0.007 (-0.003 to 0.017), not clear |
| Still alive | 0.837 | 0.837 | 0.000 (-0.010 to 0.010) |
| **Transplant** | **0.763** | **0.671** | **0.092 (0.009 to 0.176)** |

**The patients who need protection most also pay for it.** Almost all of that loss
(0.085 of 0.092) comes from the training method, before any noise is added. The
pilot did not show it (0.723 against 0.716), but its settings had been chosen on
these same patients; the settings here were chosen on invented ones.

## What encryption is still good for

- **It hides each hospital's update from the server.** An unencrypted update gives
  away a transplant patient with an exposure of 0.817 (0.786 to 0.847).
- **At a stricter guarantee it saves accuracy.** At ε = 1, transplant is predicted
  better with encryption by 0.056 (0.004 to 0.108) and death by 0.032 (0.018 to
  0.045). This was planned as a side result. It is not one of the five tests and
  has no correction for multiple tests.
- At ε = 3 a hospital could add the extra noise itself at little cost. The paper
  must say so.

## Other side results

| Transplant patients | Ordinary | Protected, ε = 3 |
|---|---|---|
| Main attack | 0.685 | 0.580 |
| Stronger partner attack | 0.713 | 0.592 |
| Logistic regression, main attack | 0.708 | 0.596 |

- **Of the drop in T3**, 0.066 comes from the training method and 0.040 from the
  noise. Only the noise gives a guarantee.
- All 25 transplant patients became less exposed. The highest single patient went
  from 0.801 to 0.598.
- **Untrained models**, which cannot leak, gave 0.51 for every outcome, and no
  difference between 5% and 50% in T5 (0.000, -0.002 to 0.002).
- **Logistic regression** predicts as well as the network without protection
  (transplant 0.750 against 0.763). With protection it kept more on transplant
  (0.727 against 0.671), but the difference is not clear (0.056, -0.035 to 0.147).
- **Full-size hospitals** gain too little to be sure: +0.016 (-0.005 to 0.037).
- **Heart, real hospitals shrunk to 15 patients**: +0.087 (0.009 to 0.164) over the
  best own model.

## Still to do

TabPFN for a hospital that trains alone (`python -m audit.baselines --cohort pbc
--tabpfn --splits 20`), in its own environment. It is a side result.
