# Data Source

**Real data was successfully fetched — no synthetic fallback was needed.**

- Dataset: *Cirrhosis Patient Survival Prediction* (Primary Biliary Cirrhosis)
- Source: UCI Machine Learning Repository, dataset ID 878
  https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset
- Also mirrored on Kaggle as:
  - "cirrhosis-prediction-dataset" (fedesoriano)
  - "Cirrhosis Patient" (timothyadeyemi)
- Fetched via the `ucimlrepo` Python package:
  ```python
  from ucimlrepo import fetch_ucirepo
  dataset = fetch_ucirepo(id=878)
  ```
- Saved verbatim (no preprocessing) to `cirrhosis_uci_878.csv` in this directory.
- Shape: 418 rows x 17 features + 1 target column (`Status`).
- Target distribution: C (censored/alive) = 232, D (death) = 161, CL (censored, liver
  transplant) = 25 — a naturally imbalanced 3-class problem, which is why the
  federated learning pipeline reports per-class F1 in addition to accuracy.

## Column reference

| Column | Meaning |
|---|---|
| Drug | D-penicillamine or Placebo |
| Age | age in days |
| Sex | M / F |
| Ascites | presence of ascites (Y/N) |
| Hepatomegaly | enlarged liver (Y/N) |
| Spiders | spider angiomata (Y/N) |
| Edema | N (none), S (mild), Y (moderate/severe) |
| Bilirubin | serum bilirubin (mg/dl) |
| Cholesterol | serum cholesterol (mg/dl) |
| Albumin | serum albumin (g/dl) |
| Copper | urine copper (ug/day) |
| Alk_Phos | alkaline phosphatase (U/liter) |
| SGOT | SGOT (U/ml) |
| Tryglicerides | triglycerides (mg/dl) |
| Platelets | platelets per cubic ml/1000 |
| Prothrombin | prothrombin time (seconds) |
| Stage | histologic stage of disease (1-4) |
| Status | target: C, CL, D |

## If you need to regenerate

Run `python data/preprocess.py`. If `ucimlrepo`/network access is unavailable when
you run this project, `data/preprocess.py` automatically falls back to
`data/synthetic_fallback.py`, which generates a clearly-labeled synthetic dataset
with the exact same schema and clinically plausible ranges/correlations. In that
case a `SYNTHETIC_DATA_WAS_USED.txt` marker file is written to this directory and
the README/PROGRESS files should be checked for the note. **For this build, that
fallback path was not needed** — the real UCI dataset above is what is used
throughout the project.
