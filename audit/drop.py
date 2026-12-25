"""
Where does the drop in T3 come from? Reported beside T3, never part of the decision.

T3 compares ordinary federated training (fedavg) with protected training at eps = 3.
Two things change at once: the training method (every patient's influence is clipped,
and training takes many small steps) and the noise. The arm dp_inf is the new method
WITHOUT noise, so it splits the drop:
    method   fedavg - dp_inf
    noise    dp_inf - dp_eps3
Only the noise gives a privacy guarantee, whatever its share of the measured drop.

  python -m audit.drop --cohort pbc
Output: results/audit/drop_<cohort>.csv
"""

import argparse
import os

import pandas as pd

from audit import stats
from audit.primary import AUC, EPS, OUT, VIEW, patients


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="pbc")
    ap.add_argument("--group", default="transplant")
    a = ap.parse_args()
    arms = {"fedavg": f"{a.cohort}_fedavg", "dp_inf": f"{a.cohort}_dp_inf", "dp": f"{a.cohort}_dp_eps{EPS:g}"}
    p = {k: patients(tag, VIEW) for k, tag in arms.items()}
    w = pd.DataFrame({k: v.loc[v.outcome == a.group, AUC] for k, v in p.items()}).dropna()
    rows = [{"quantity": f"exposure, {k}", "value": w[k].mean(), **dict(zip(("ci_low", "ci_high"), stats.bootstrap_mean_ci(w[k])))}
            for k in arms]
    for name, d in [("drop in T3", w.fedavg - w.dp), ("  from the training method", w.fedavg - w.dp_inf),
                    ("  from the noise", w.dp_inf - w.dp)]:
        lo, hi = stats.bootstrap_mean_ci(d)
        rows.append({"quantity": name, "value": d.mean(), "ci_low": lo, "ci_high": hi})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f"drop_{a.cohort}.csv"), index=False)
    print(f"{a.group}, {len(w)} patients")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
