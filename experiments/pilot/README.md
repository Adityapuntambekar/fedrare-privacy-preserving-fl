# Pilot for the AIME 2027 paper, 24 December 2026

**Exploratory.** This pilot ran before any test plan was committed, on patients
that the final tests will also use. The paper has to say so. Quote only the
corrected numbers below, and call them pilot results.

![Pilot results](../../results/pilot/fedrare_pilot.png)

## What it found

**1. Joining helps a 15-patient hospital, also among four real hospitals.**
AUROC of the federated network minus the hospital's own model:

| Cohort | Own model | Gain at 15 patients (95% CI) | p |
|---|---|---|---|
| PBC, simulated hospitals | same network | +0.113 (0.014 to 0.212) | 0.03 |
| PBC, simulated hospitals | ridge logistic regression | +0.079 (-0.003 to 0.160) | 0.06 |
| Heart disease, real hospitals | same network | +0.147 (0.043 to 0.251) | 0.008 |
| Heart disease, real hospitals | ridge logistic regression | +0.125 (0.049 to 0.202) | 0.003 |

**2. "The smallest sites gain most and leak most" is not established.** The
difference between 15 patients and full size, against the same network:

| Cohort | Extra gain (95% CI) | p | Extra leakage (95% CI) | p |
|---|---|---|---|---|
| PBC | +0.087 (-0.018 to 0.191) | 0.10 | +0.060 (-0.011 to 0.131) | 0.09 |
| Heart disease | +0.061 (-0.057 to 0.179) | 0.29 | +0.032 (-0.022 to 0.086) | 0.23 |

All four point the same way, but none is significant. This also applies to
`results/small_sites/tests.csv`, whose p-values (about 0.000005) treat 80
overlapping hospital-split pairs as independent.

**3. Transplant patients are the most exposed to the other hospitals, and noise
protects them.** Mean per-patient membership AUC on the shared model:

| Privacy noise | Transplant (n = 25) | Died | Alive | AUROC, death | AUROC, transplant |
|---|---|---|---|---|---|
| None | 0.604 (0.586 to 0.624) | 0.540 | 0.529 | 0.841 | 0.723 |
| ε = 8 | 0.553 (0.545 to 0.562) | 0.532 | 0.524 | 0.840 | 0.728 |
| ε = 3 | 0.539 (0.531 to 0.547) | 0.526 | 0.521 | 0.837 | 0.716 |
| ε = 1 | 0.519 (0.512 to 0.527) | 0.514 | 0.511 | 0.826 | 0.662 |

ε is what a participating hospital faces, at δ = 0.001. At δ = 0.0001 the same
noise gives 9.35, 3.64 and 1.27.

**4. A plain logistic regression on pooled data is at least as good.** AUROC for
death 0.860 against 0.848 for FedRare (difference +0.012, 95% CI -0.006 to
0.030, p = 0.18).

## How the numbers were corrected (`recheck.py`)

- Splits share patients, so tests use the Nadeau-Bengio correction.
- The 400 models share training patients, which inflates per-patient AUCs. The
  finite-population correction of arXiv:2605.25819 is applied. Uncorrected
  values for transplant patients were 0.716, 0.617, 0.586 and 0.542.

## Known limits

- Steps, learning rate and clipping were tuned on the same patients.
- Scaling and imputation use cohort statistics that the noise does not cover, so
  ε is not a complete guarantee yet.
- The heart data keep 920 patients with gaps filled in. FLamby keeps 740.
- No free-riding or TabPFN baseline.

## What the final test plan should take from this

1. **Disclose this pilot** in the plan and in the paper.
2. **Price of privacy:** at ε = 8 the pilot shows no loss of accuracy for
   transplant. A loss appears only at ε = 1. A test at ε = 8 will probably find
   nothing.
3. **Smallest real hospital:** in FLamby's selection Switzerland has 45 patients
   with disease and 1 without. Comparing it with Cleveland mixes hospital size
   with outcome. In this pilot it leaked least of the four at full size (0.510).

## Files

| Script | Output in `results/pilot/` | Time, 2 cores |
|---|---|---|
| `small_sites_check.py` | `pbc_local_baselines.csv`, `heart_small_sites.csv` | 15 min |
| `privacy_noise.py` | `privacy_noise_summary.csv`, `privacy_noise_patients.csv` | 17 min |
| `pooled_logistic.py` | `pbc_pooled_logistic.csv` | 10 s |
| `recheck.py` | `corrected_small_sites.csv`, `corrected_exposure.csv` | 1 s |
