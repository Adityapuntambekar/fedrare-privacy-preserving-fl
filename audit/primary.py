"""
The five pre-specified tests, and nothing else.

Fixed before the first final run (docs/aime/PLAN.md, "Main tests"). Do not edit
after results exist; add new analyses elsewhere and call them exploratory. Each
is one-sided in the direction of the claim; Holm correction across the five; a
claim HOLDS if its adjusted p < 0.05.

  T1  Joining helps. PBC, hospitals shrunk to 15 patients: AUROC(death) of
      joining minus the hospital's best own model > 0. Nadeau-Bengio over splits.
  T2  Encryption alone is not enough. PBC, what a partner hospital sees (all
      global models): mean corrected per-patient AUC of transplant patients >
      other patients. Permutation within hospitals.
  T3  Protected training lowers it. Same view, transplant patients: AUC under
      FedAvg > AUC with clipping and noise at partner-hospital eps = 3. Paired
      Wilcoxon over patients. audit/drop.py splits the drop into method and noise.
  T4  Encryption pays for the noise. PBC at eps = 3: AUROC(transplant) with
      encryption (noise shared) > without (every hospital hides on its own).
      Nadeau-Bengio over splits.
  T5  It is rarity, not PBC. Fed-Heart-Disease, real hospitals: the same
      patients are more exposed when their group is 5% than when it is 50%.
      Paired Wilcoxon over patients.

T1 to T4 were seen in a pilot on the same PBC patients (experiments/pilot), so
they confirm it under stricter methods; they are not independent evidence. T5
has never been looked at.

Run: python -m audit.primary        Output: results/audit/primary_tests.csv
Rehearsal on invented patients: python -m audit.primary --rehearsal
"""

import argparse
import os

import pandas as pd
from scipy.stats import wilcoxon

from audit import stats
from audit.baselines import SMALL, compare, with_best_local
from audit.rarity import paired
from audit.run_audit import OUT
from audit.utility import RATIO

ALPHA, EPS = 0.05, 3.0
VIEW, AUC = "trajectory", "auc_fpc"
COHORT, RARITY = "pbc", "heart"


def read(name, **kw):
    return pd.read_csv(os.path.join(OUT, name + ".csv"), **kw)


def patients(tag, view):
    p = read(f"patients_{tag}")
    return p[p["view"] == view].set_index("pid")


def t1():
    r = compare(with_best_local(read(f"baselines_{COHORT}", dtype={"size": str})), str(SMALL), "join", "local", "greater")
    return r["mean"], r["p"]


def t2():
    p = patients(f"{COHORT}_fedavg", VIEW)
    return stats.stratified_permutation(p[AUC], p.outcome == "transplant", p.site)


def t3():
    a, b = patients(f"{COHORT}_fedavg", VIEW), patients(f"{COHORT}_dp_eps{EPS:g}", VIEW)
    keep = a.index[a.outcome == "transplant"]
    d = (a.loc[keep, AUC] - b.loc[keep, AUC]).dropna()
    return d.mean(), wilcoxon(d, alternative="greater").pvalue


def t4():
    u = read(f"utility_{COHORT}").pivot(index="split", columns=["arm", "outcome"], values="auroc")
    r = stats.nadeau_bengio(u[(f"dp_eps{EPS:g}", "transplant")] - u[(f"dp_open_eps{EPS:g}", "transplant")],
                            RATIO, "greater")
    return r["mean"], r["p"]


def t5():
    d, p = paired(read(f"rarity_{RARITY}"))
    return d.mean(), p


def main():
    global COHORT, RARITY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehearsal", action="store_true")
    rehearsal = ap.parse_args().rehearsal
    if rehearsal:
        COHORT = RARITY = "synthetic"
    rows = [{"test": name, "effect": e, "p": p} for name, (e, p) in
            [("T1 joining beats the best own model at 15", t1()), ("T2 transplant patients most exposed", t2()),
             ("T3 protected training lowers exposure", t3()), ("T4 encryption saves accuracy on transplant", t4()),
             ("T5 rarity raises exposure at real hospitals", t5())]]
    r = pd.DataFrame(rows)
    r["p_holm"] = stats.holm(r.p)
    r["holds"] = (r.p_holm < ALPHA) & (r.effect > 0)
    r.to_csv(os.path.join(OUT, "rehearsal_tests.csv" if rehearsal else "primary_tests.csv"), index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
