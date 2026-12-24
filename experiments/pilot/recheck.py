"""
Corrected statistics for the 24 December 2026 pilot. Reads CSV files only.

1. Small sites: Nadeau-Bengio corrected resampled t-test on per-split means
   (hospitals averaged within a split), because the 20 splits share patients.
2. Exposure: the 400 models drew 334 of the same 418 patients each, which
   shrinks score variances and inflates per-patient AUCs. Simple
   finite-population correction, 1 - N/N+ (Jalko et al., arXiv:2605.25819).
   The authors warn that it can still under-correct.
3. The privacy budget at delta = 1e-4 instead of 1e-3.

Run: python experiments/pilot/recheck.py
Outputs: results/pilot/corrected_{small_sites,exposure}.csv
"""

import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, t as t_dist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, "results", "pilot")
N_TRAIN, N_POOL = 334, 418


def nadeau_bengio(d, ratio=0.25):
    d = np.asarray(d, float)
    J, m = len(d), np.mean(d)
    se = math.sqrt((1 / J + ratio) * np.var(d, ddof=1))
    h = t_dist.ppf(0.975, J - 1) * se
    return {"mean": m, "ci_low": m - h, "ci_high": m + h, "p_two_sided": 2 * t_dist.sf(abs(m / se), J - 1)}


def delta_of(eps, mu):
    return norm.cdf(-eps / mu + mu / 2) - math.exp(eps) * norm.cdf(-eps / mu - mu / 2)


def main():
    pbc = pd.read_csv(os.path.join(R, "pbc_local_baselines.csv"), dtype={"size": str})
    heart = pd.read_csv(os.path.join(R, "heart_small_sites.csv"), dtype={"size": str})
    old = pd.read_csv(os.path.join(ROOT, "results", "small_sites", "runs.csv"), dtype={"size": str})
    old = old.rename(columns={"repeat": "rep", "exposure_mia_auc": "exposure"})
    rows = []
    for name, d, base in [("pbc (simulated hospitals)", pbc, "mlp"), ("pbc (simulated hospitals)", pbc, "ridge"),
                          ("heart (real hospitals)", heart, "mlp"), ("heart (real hospitals)", heart, "ridge")]:
        w = (d.fed - d[base]).groupby([d.rep, d["size"]]).mean().unstack()
        for what, x in [("at 15 patients", w["15"]), ("at full size", w["all"]), ("15 minus full", w["15"] - w["all"])]:
            rows.append({"cohort": name, "quantity": f"federated - own {base}, {what}", **nadeau_bengio(x)})
    for name, d in [("pbc (simulated hospitals)", old), ("heart (real hospitals)", heart)]:
        w = d.groupby(["rep", "size"]).exposure.mean().unstack()
        rows.append({"cohort": name, "quantity": "exposure of plaintext update, 15 minus full", **nadeau_bengio(w["15"] - w["all"])})
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(R, "corrected_small_sites.csv"), index=False)
    print(s.round(3).to_string(index=False), "\n")

    p = pd.read_csv(os.path.join(R, "privacy_noise_patients.csv"))
    shrink = math.sqrt(1 - N_TRAIN / N_POOL)
    rng = np.random.default_rng(0)
    out = []
    for arm in [c for c in p.columns if c not in ("patient", "outcome")]:
        for code, label in [("CL", "transplant"), ("D", "died"), ("C", "alive")]:
            raw = p.loc[p.outcome == code, arm].clip(1e-9, 1 - 1e-9).to_numpy()
            fix = norm.cdf(norm.ppf(raw) * shrink)
            lo, hi = np.percentile(rng.choice(fix, (4000, len(fix))).mean(1), [2.5, 97.5])
            out.append({"arm": arm, "outcome": label, "patients": len(raw), "auc_raw": raw.mean(),
                        "auc_corrected": fix.mean(), "ci_low": lo, "ci_high": hi, "max_corrected": fix.max()})
    e = pd.DataFrame(out)
    e.to_csv(os.path.join(R, "corrected_exposure.csv"), index=False)
    print(e.round(3).to_string(index=False), "\n")

    for eps in (1, 3, 8):
        mu = brentq(lambda m: delta_of(eps, m) - 1e-3, 1e-3, 20 if eps > 5 else 8)
        print(f"epsilon {eps} at delta 1e-3 = epsilon {brentq(lambda x: delta_of(x, mu) - 1e-4, 1e-6, 60):.2f} at delta 1e-4")


if __name__ == "__main__":
    main()
