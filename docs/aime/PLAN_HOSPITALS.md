# Added test: what encryption is worth in a larger network

**Status: run once on 29 December 2026, with commit `4c1a6d1`. H1 failed. The result
is in [RESULTS.md](RESULTS.md).** Written on 28 December 2026, after the final
results. Everything below was fixed before the run and has not been changed since.

## Why it was added

T4 asked whether encryption saves accuracy for transplant patients. With 4
hospitals it could not show that (+0.011 AUROC, adjusted p = 0.098). **T4 stays in
the paper as a failed test.** This test does not replace it. It asks the question
that T4 left open: does the answer depend on the size of the network?

It should, because at the same guarantee

- **with encryption** the hospitals share one dose of noise, however many they are;
- **without encryption** the server sees every update by itself, so every hospital
  needs a full dose. With K hospitals the model carries √(K − 1) times more noise:
  1.7 times for 4 hospitals, 4 times for 17.

Four hospitals was our own choice for the simulation. A rare disease has few
patients per hospital, so a real network must be larger. **The international PBC cohort
has 17 centres** (Murillo Perez et al., Hepatology 2018,
https://doi.org/10.1002/hep.29717). That is why the test uses 17, and not a number
that we picked for its result.

## The test

Code: `audit/hospitals.py`. The same 418 PBC patients and the same 100 splits as
T4, ε = 3 for a partner hospital, δ = 0.0001.

| | Claim | Test |
|---|---|---|
| **H1** | With 17 hospitals, transplant is predicted better with encryption than without | Nadeau-Bengio over 100 splits, one-sided, p < 0.05 |

Shown beside it, without a claim: 2, 4, 8 and 32 hospitals, and the other two
outcomes, with 95% intervals.

**Settings.** Each side gets its own best settings for every network size, chosen
on invented patients from the same 60 combinations (`audit/dp_settings_hospitals.json`).
So the side without encryption does not lose only because it was badly tuned. These
settings differ from those of T4, so the numbers for 4 hospitals will differ too.
The chosen settings lie at the edge of the grid. For 17 hospitals we tried six more
around and beyond it, on invented patients: none was better for the side without
encryption (best 0.718 against 0.719).

## Rehearsal on invented patients, 28 December 2026

| Hospitals | Extra noise without encryption | Transplant, with | Transplant, without | Difference (95% CI) |
|---|---|---|---|---|
| 2 | 1.0 times | 0.681 | 0.681 | 0.000 |
| 4 | 1.7 times | 0.685 | 0.672 | +0.012 (-0.001 to 0.026) |
| 8 | 2.6 times | 0.685 | 0.654 | +0.032 (0.003 to 0.060) |
| **17** | **4.0 times** | **0.686** | **0.617** | **+0.069 (0.015 to 0.122)** |
| 32 | 5.6 times | 0.686 | 0.586 | +0.099 (0.032 to 0.166) |

H1 would hold here (p = 0.006). With 4 hospitals the gain is as small and as
unclear as it was in T4. This checks the code and the idea. It does not predict the
result on real patients.

## What we will do with each answer

- **H1 holds:** we write "encryption saves accuracy for the rarest patients once
  the network is as large as a real PBC network", next to the failed T4. We do not
  write that encryption always pays.
- **H1 fails:** we report it, and encryption is described only as what hides each
  hospital's update from the server.
- Either way the test is run once, and nothing is tuned afterwards.

## What it cannot show

- **It is not independent evidence.** It was added after T4 failed, it uses the
  same patients, and we had already seen that encryption helped at the stricter
  ε = 1. The paper will say so.
- **The hospitals are only counted, not real.** Protected training adds up all
  patients in every step, so the model does not depend on who holds which patient.
  Only the noise depends on the number of hospitals. A test in
  `tests/test_audit.py` checks this.
- **The √ rule is known** (for example Heikkilä et al. 2020, arXiv:2007.05553, and
  the guide by Ponomareva et al. 2023, arXiv:2303.00654). What is new is what it
  costs the rarest patients in a network of realistic size.
- **Any secure way of adding up the updates would do the same,** not only CKKS.
- With 17 hospitals all of them must be online for the key to open a total.
- The larger loss for transplant patients, from the training method itself (0.085
  AUROC in the final results), is not changed by encryption.
