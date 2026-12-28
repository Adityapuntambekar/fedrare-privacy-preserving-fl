"""
Why a neural network? Federated logistic regression beside it. Reported beside the
five main tests, never part of the decision.

In the pilot, logistic regression predicted transplant a little better than the
network and exposed those patients more. This puts both models side by side, on the
same splits and the same patients:
    accuracy   AUROC per outcome, corrected resampled interval over the splits
    exposure   corrected membership AUC per outcome, bootstrap over the patients
A positive difference means logistic regression has the higher value: better for
accuracy, worse for exposure. The intervals are not corrected for the number of rows.

Both models follow the same protocol. Logistic regression has its own settings for
noisy training (audit/dp_settings_logreg.json), chosen on invented patients by the
same rule. For ordinary training there are two rows. After the network's 2 rounds
logistic regression is hardly trained (transplant AUROC 0.51 on invented patients,
0.67 after 12), so the row to quote is the one with 12 rounds for logistic
regression against the network as it would be deployed. This was fixed before any
final run.

  python -m audit.second_model --cohort pbc
Needs: run_audit, analyse and utility for both models (audit/run_all.sh)
Output: results/audit/second_model_<cohort>.csv
"""

import argparse
import os

import pandas as pd

from audit import stats
from audit.primary import AUC, OUT, VIEW, patients, read
from audit.utility import RATIO

ROWS = [  # label, arm of the network, arm of logistic regression
    ("ordinary, both 2 rounds", "fedavg", "fedavg"),
    ("ordinary, 2 against 12 rounds", "fedavg", "fedavg12"),
    ("protected, no noise", "dp_inf", "dp_inf"),
    ("protected, eps = 3", "dp_eps3", "dp_eps3")]


def row(what, label, outcome, net, log, ci):
    return {"measure": what, "training": label, "outcome": outcome, "network": net, "logistic": log,
            "difference": log - net, "ci_low": ci[0], "ci_high": ci[1]}


def accuracy(cohort):
    net, log = (read(f"utility_{cohort}{s}").pivot(index="split", columns=["arm", "outcome"], values="auroc")
                for s in ("", "_logreg"))
    if not net.index.equals(log.index):
        raise ValueError("both models must be scored on the same splits")
    rows = []
    for label, a, b in ROWS:
        for o in log[b].columns:
            r = stats.nadeau_bengio(log[(b, o)] - net[(a, o)], RATIO)
            rows.append(row("AUROC", label, o, net[(a, o)].mean(), log[(b, o)].mean(), (r["ci_low"], r["ci_high"])))
    return rows


def exposure(cohort):
    rows = []
    for label, a, b in ROWS:
        net, log = patients(f"{cohort}_{a}", VIEW), patients(f"{cohort}_{b}_logreg", VIEW)
        for o in log.outcome.unique():
            w = pd.DataFrame({"net": net.loc[net.outcome == o, AUC], "log": log.loc[log.outcome == o, AUC]}).dropna()
            rows.append(row("exposure", label, o, w.net.mean(), w.log.mean(), stats.bootstrap_mean_ci(w.log - w.net)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="pbc")
    a = ap.parse_args()
    r = pd.DataFrame(accuracy(a.cohort) + exposure(a.cohort))
    r.to_csv(os.path.join(OUT, f"second_model_{a.cohort}.csv"), index=False)
    print(r.sort_values(["measure", "outcome"], kind="stable").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
