"""
Synthetic fallback generator for the UCI Cirrhosis Patient Survival dataset (id=878).

This module is ONLY used automatically by `preprocess.py` when the real dataset
cannot be fetched (e.g. no internet access, or the `ucimlrepo` package/API is
unavailable). It produces a dataset with the *exact same 17 feature columns +
1 target column* as the real UCI data, with clinically plausible value ranges
and correlations between features and the target (e.g. higher bilirubin / lower
albumin / later stage -> higher probability of death), so that the rest of the
pipeline (preprocessing, partitioning, FL training) is 100% runnable without
network access.

IMPORTANT: this is clearly-labeled fake data for engineering/demo purposes only.
It must never be treated as real clinical data. See DATA_SOURCE.md.
"""

import numpy as np
import pandas as pd


def generate_synthetic_cirrhosis(n_patients: int = 418, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset matching the UCI cirrhosis schema.

    Args:
        n_patients: number of synthetic patients to generate (default matches
            the real dataset's 418 rows).
        seed: RNG seed for reproducibility.

    Returns:
        DataFrame with columns identical to the real UCI dataset:
        Drug, Age, Sex, Ascites, Hepatomegaly, Spiders, Edema, Bilirubin,
        Cholesterol, Albumin, Copper, Alk_Phos, SGOT, Tryglicerides,
        Platelets, Prothrombin, Stage, Status
    """
    rng = np.random.default_rng(seed)
    n = n_patients

    # Disease severity latent variable drives correlated feature generation.
    # Higher severity -> more advanced disease -> worse labs -> higher death risk.
    severity = rng.beta(a=2.0, b=3.0, size=n)  # skewed toward lower severity, long tail

    stage = np.clip(np.round(1 + severity * 3 + rng.normal(0, 0.5, n)), 1, 4)

    age_years = rng.normal(50, 11, n) + severity * 8
    age_days = np.clip(age_years, 26, 82) * 365.25

    sex = rng.choice(["F", "M"], size=n, p=[0.88, 0.12])  # PBC is much more common in women
    drug = rng.choice(["D-penicillamine", "Placebo"], size=n)

    def sev_binary(base_p, weight):
        p = np.clip(base_p + weight * severity, 0.01, 0.99)
        return np.where(rng.uniform(0, 1, n) < p, "Y", "N")

    ascites = sev_binary(0.02, 0.35)
    hepatomegaly = sev_binary(0.25, 0.55)
    spiders = sev_binary(0.15, 0.45)

    edema_roll = rng.uniform(0, 1, n) + severity * 0.6
    edema = np.select_ = np.where(edema_roll > 1.15, "Y", np.where(edema_roll > 0.75, "S", "N"))

    bilirubin = np.clip(rng.gamma(1.5, 1.0, n) + severity * 8, 0.3, 28.0)
    cholesterol = np.clip(rng.normal(360, 90, n) + severity * 120, 120, 1800)
    albumin = np.clip(rng.normal(3.6, 0.35, n) - severity * 0.8, 1.9, 4.6)
    copper = np.clip(rng.normal(85, 60, n) + severity * 150, 4, 590)
    alk_phos = np.clip(rng.normal(1900, 1200, n) + severity * 900, 280, 13900)
    sgot = np.clip(rng.normal(115, 40, n) + severity * 40, 25, 260)
    triglycerides = np.clip(rng.normal(120, 40, n) + severity * 30, 30, 600)
    platelets = np.clip(rng.normal(260, 90, n) - severity * 80, 60, 560)
    prothrombin = np.clip(rng.normal(10.5, 0.8, n) + severity * 1.6, 9.0, 18.0)

    # Outcome probability driven by severity: higher severity -> more likely D (death),
    # a small subset get liver transplant (CL) roughly independent of severity.
    p_death = np.clip(0.05 + severity * 0.65, 0.02, 0.9)
    p_transplant = np.full(n, 0.06)
    p_censored = np.clip(1 - p_death - p_transplant, 0.02, 0.95)

    status = []
    for i in range(n):
        probs = np.array([p_censored[i], p_transplant[i], p_death[i]])
        probs = probs / probs.sum()
        status.append(rng.choice(["C", "CL", "D"], p=probs))

    df = pd.DataFrame({
        "Drug": drug,
        "Age": age_days.astype(int),
        "Sex": sex,
        "Ascites": ascites,
        "Hepatomegaly": hepatomegaly,
        "Spiders": spiders,
        "Edema": edema,
        "Bilirubin": bilirubin.round(2),
        "Cholesterol": cholesterol.round(1),
        "Albumin": albumin.round(2),
        "Copper": copper.round(1),
        "Alk_Phos": alk_phos.round(1),
        "SGOT": sgot.round(2),
        "Tryglicerides": triglycerides.round(1),
        "Platelets": platelets.round(1),
        "Prothrombin": prothrombin.round(1),
        "Stage": stage.astype(int).astype(float),
        "Status": status,
    })

    # Sprinkle a few missing values in the same columns the real dataset tends
    # to have missing values in (Cholesterol, Copper, etc.), so imputation code
    # is genuinely exercised.
    for col in ["Cholesterol", "Copper", "Tryglicerides", "Platelets", "Drug"]:
        mask = rng.uniform(0, 1, n) < 0.04
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_synthetic_cirrhosis()
    print(df.head())
    print(df["Status"].value_counts())
