"""
EXPLORATORY follow-up to experiments/rare_exposure.py (not pre-registered).

The pre-registered test found that more unusual patients are more exposed in
plaintext hospital updates. This checks whether that is explained by outcome
or hospital: unusual patients are disproportionately patients who died.

Reads results/rare_exposure/patients.csv; writes results/rare_exposure/exploratory.csv.
Run: python experiments/rare_exposure_followup.py
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results", "rare_exposure")
E = "exposure_hospital_update_plaintext_early_stopped_round"
STATUS = {0: "alive", 1: "transplant", 2: "died"}


def main():
    d = pd.read_csv(os.path.join(D, "patients.csv"))
    rows = []
    for col in ["status", "hospital"]:
        for k, g in d.groupby(col):
            r = spearmanr(g.unusual_within, g[E])
            rows.append({"analysis": f"within_{col}", "group": STATUS.get(k, k) if col == "status" else k,
                         "n": len(g), "spearman": r.correlation, "p_two_sided": r.pvalue,
                         "mean_exposure": g[E].mean()})
    x = pd.get_dummies(d[["status", "hospital"]].astype(str), drop_first=True).astype(float)
    x.insert(0, "const", 1.0)

    def resid(y):
        return y - x.values @ np.linalg.lstsq(x.values, y, rcond=None)[0]

    r = spearmanr(resid(d.unusual_within.values), resid(d[E].values))
    rows.append({"analysis": "partial_adjusted_for_status_and_hospital", "group": "all", "n": len(d),
                 "spearman": r.correlation, "p_two_sided": r.pvalue, "mean_exposure": d[E].mean()})
    q = pd.qcut(d.unusual_within, 5, labels=False)
    for k in range(5):
        g = d[q == k]
        rows.append({"analysis": "unusualness_fifth", "group": k + 1, "n": len(g), "spearman": np.nan,
                     "p_two_sided": np.nan, "mean_exposure": g[E].mean(),
                     "share_died": (g.status == 2).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D, "exploratory.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
