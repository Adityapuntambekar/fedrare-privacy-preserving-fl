"""
Practice patients: invented people for choosing training settings.

Choosing settings on real patients would leak about them and flatter the
results. data/synthetic_fallback.py cannot be used for it: there, transplant is
assigned at random, so no setting can predict it better than another.

These patients are built from public knowledge only:
  - lab values are drawn inside the clinical ranges of audit/cohorts.py and move
    together with one hidden severity, as in chronic liver disease
  - the risk of death follows the published Mayo model (Dickson et al.,
    Hepatology 1989): 0.871 ln(bilirubin) - 2.53 ln(albumin) + 0.039 age
    + 2.38 ln(prothrombin time) + 0.859 edema
  - transplant goes to a few patients who are both ill and not old, since
    transplant programmes of that time preferred younger patients
Two things here do come from the study's patients, both long public: the Mayo
model was derived from this cohort in 1989, and the constants were set once so
that about 38% die and 6% are transplanted, which are this cohort's own rates.
Nothing else was computed from them.
"""

import numpy as np
import pandas as pd


def practice_patients(n=418, seed=0):
    rng = np.random.default_rng([2027, seed])
    sev = rng.normal(size=n)                       # hidden severity

    def lab(low, high, load, log=True):
        """Mid-range at average severity; low and high are 2 SD away. load = correlation with severity."""
        z = load * sev + np.sqrt(1 - load ** 2) * rng.normal(size=n)
        a, b = (np.log(low), np.log(high)) if log else (low, high)
        v = (a + b) / 2 + z * (b - a) / 4
        return np.exp(v) if log else v

    def yes(p, load):
        return np.where(load * sev + np.sqrt(1 - load ** 2) * rng.normal(size=n) > np.quantile(sev, 1 - p), "Y", "N")

    age = np.clip(rng.normal(51, 10, n), 26, 80)
    d = pd.DataFrame({
        "Drug": rng.choice(["D-penicillamine", "Placebo"], n), "Age": (age * 365.25).round(),
        "Sex": rng.choice(["F", "M"], n, p=[0.9, 0.1]),
        "Ascites": yes(0.08, 0.7), "Hepatomegaly": yes(0.5, 0.5), "Spiders": yes(0.3, 0.5),
        "Bilirubin": lab(0.3, 20, 0.8), "Cholesterol": lab(150, 800, 0.3), "Albumin": lab(2.5, 4.5, -0.6),
        "Copper": lab(15, 300, 0.6), "Alk_Phos": lab(300, 6000, 0.2), "SGOT": lab(30, 300, 0.4),
        "Tryglicerides": lab(50, 300, 0.3), "Platelets": lab(100, 450, -0.3, log=False),
        "Prothrombin": lab(9.5, 14, 0.5),
        "Stage": np.clip(np.round(2.9 + 0.7 * sev + rng.normal(0, 0.6, n)), 1, 4),
    })
    e = 0.7 * sev + 0.7 * rng.normal(size=n)
    d["Edema"] = np.where(e > 1.7, "Y", np.where(e > 1.1, "S", "N"))
    mayo = (0.871 * np.log(d.Bilirubin) - 2.53 * np.log(d.Albumin) + 0.039 * age
            + 2.38 * np.log(d.Prothrombin) + 0.859 * d.Edema.map({"N": 0, "S": 0.5, "Y": 1}))
    risk = ((mayo - mayo.mean()) / mayo.std()).to_numpy()
    died = rng.random(n) < 1 / (1 + np.exp(-(1.6 * risk - 0.65)))
    wants = 1.2 * risk - 0.10 * (age - 51) + rng.logistic(size=n)
    transplant = wants >= np.sort(wants)[-round(0.06 * n)]
    d["Status"] = np.where(transplant, "CL", np.where(died, "D", "C"))
    for col in ("Cholesterol", "Copper", "Tryglicerides", "Platelets", "Drug"):
        d.loc[rng.random(n) < 0.1, col] = np.nan
    return d
