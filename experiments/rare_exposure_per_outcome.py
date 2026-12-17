"""
Exploratory follow-up to experiments/rare_exposure.py (not pre-registered).

The follow-up there measured exposure as a gap in log-probability, whose scale
differs between outcomes. This script asks the same question on a fair scale:
the membership-inference AUC computed separately for each outcome (alive,
transplant, died). An AUC within a group is threshold-free, so it is what an
attacker who sets a separate threshold per outcome would achieve.

For each split, members vs non-members are scored as in rare_exposure.py; the
AUC is computed within each outcome and averaged over the 20 splits. 95%
confidence intervals come from a bootstrap over patients (500 resamples),
which keeps each patient's 20 splits together.

Run after experiments/rare_exposure.py:
    python experiments/rare_exposure_per_outcome.py
Outputs: results/rare_exposure_followup/per_outcome_membership_auc.csv,
         results/rare_exposure_followup/per_outcome_differences.csv
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "rare_exposure")
OUT = os.path.join(ROOT, "results", "rare_exposure_followup")
NAMES = {0: "alive", 1: "transplant", 2: "died"}


def auc_by_repeat(d):
    out = [roc_auc_score(g.member, g.score) for _, g in d.groupby("repeat") if g.member.nunique() == 2]
    return np.mean(out) if out else np.nan


def boot(d, B=500, seed=0):
    rng = np.random.default_rng(seed)
    pids = d.pid.unique()
    by = {p: g for p, g in d.groupby("pid")}
    vals = [auc_by_repeat(pd.concat([by[p] for p in rng.choice(pids, len(pids), replace=True)],
                                    ignore_index=True)) for _ in range(B)]
    return np.nanpercentile(vals, [2.5, 97.5]), np.array(vals)


def main():
    sc = pd.read_csv(os.path.join(R, "scores.csv.gz"))
    sc = sc.merge(pd.read_csv(os.path.join(R, "patients.csv"))[["pid", "status"]], on="pid")
    rows, draws = [], {}
    for target in ["hospital_update_plaintext", "global_model"]:
        d0 = sc[(sc.when == "early_stopped_round") & (sc.target == target)]
        for cls in [None, 0, 1, 2]:
            d = d0 if cls is None else d0[d0.status == cls]
            ci, v = boot(d)
            draws[(target, cls)] = v
            rows.append({"target": target, "outcome": "all" if cls is None else NAMES[cls],
                         "n_patients": d.pid.nunique(), "membership_auc": auc_by_repeat(d),
                         "ci_low": ci[0], "ci_high": ci[1]})
    res = pd.DataFrame(rows)
    diff = []
    for target in ["hospital_update_plaintext", "global_model"]:
        for a, b in [(1, 0), (1, 2), (2, 0)]:
            dv = draws[(target, a)] - draws[(target, b)]
            m = lambda c: res[(res.target == target) & (res.outcome == NAMES[c])].membership_auc.iloc[0]
            diff.append({"target": target, "comparison": f"{NAMES[a]} - {NAMES[b]}",
                         "difference": m(a) - m(b), "ci_low": np.nanpercentile(dv, 2.5),
                         "ci_high": np.nanpercentile(dv, 97.5)})
    os.makedirs(OUT, exist_ok=True)
    res.to_csv(os.path.join(OUT, "per_outcome_membership_auc.csv"), index=False)
    pd.DataFrame(diff).to_csv(os.path.join(OUT, "per_outcome_differences.csv"), index=False)
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(diff).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
