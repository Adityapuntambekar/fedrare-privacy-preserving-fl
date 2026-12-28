"""
What is encryption worth as the network grows?

T4 asked this for 4 hospitals and could not show a gain. But the noise a network
needs depends on how many hospitals share it. At the same guarantee:
  with encryption     the hospitals share one dose of noise, however many they are
  without encryption  the server sees every update by itself, so every hospital
                      needs a full dose, and K doses end up in the model
The model then carries sqrt(K - 1) times more noise: 1.7 times for 4 hospitals, 4
times for 17. A rare disease has few patients per hospital, so its network must be
large. The international PBC cohort has 17 centres (Murillo Perez et al., Hepatology 2018).

Design
  * The same patients and the same 100 splits as T4. Only the number of hospitals
    changes: 2, 4, 8, 17 and 32. epsilon = 3 for a partner hospital, delta = 1e-4.
  * Every step adds up the clipped gradients of ALL patients, so the model does not
    depend on which hospital holds whom (tests/test_audit.py checks this). The
    number of hospitals matters only through the noise, and that is what is varied.
  * Each arm gets its own best settings for every network size, chosen on invented
    patients. More noise calls for other settings, and an arm must not lose only
    because it was badly tuned.

Test, fixed before it was run on real patients (docs/aime/PLAN_HOSPITALS.md):
  H1  17 hospitals: AUROC(transplant) with encryption > without. Nadeau-Bengio over
      splits, one-sided, p < 0.05. Everything else here is descriptive.

  python -m audit.hospitals --tune               # once, on invented patients only
  python -m audit.hospitals --cohort synthetic   # rehearsal
  python -m audit.hospitals --cohort pbc
Outputs: audit/dp_settings_hospitals.json (tune);
         results/audit/hospitals_<cohort>{,_summary}.csv
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from audit import cohorts, dp, engine, stats
from audit.run_audit import OUT, SETTINGS
from audit.utility import PRACTICE, RATIO, make_splits, predict, score

EPS, MAIN = 3.0, 17
HOSPITALS = [2, 4, 8, 17, 32]
VIEW = {"with": "participant", "without": "server_no_he"}
GRID = {"steps": [10, 20, 50, 100, 200], "lr": [0.1, 0.3, 1.0], "C": [0.25, 0.5, 1.0, 2.0]}
FILE = SETTINGS.replace(".json", "_hospitals.json")


def probs(c, fits, K, arm, s, seeds, chunk=64):
    """K hospitals add noise z * C / sqrt(K) each. Their sum is one draw of z * C, which is what is added here."""
    everyone = [np.concatenate(fits, axis=1)]
    z = dp.noise_multiplier(EPS, s["steps"], K, view=VIEW[arm])

    def fn(X, y, f, sizes, gen, init_gen):
        return engine.train_dp(X, y, f, sizes, gen, init_gen, s["steps"], s["lr"], s["C"], z)[0]
    return predict(c, everyone, seeds, 0, chunk, fn)


def tune(splits=10, seeds=3):
    data = [(c, *make_splits(c, splits)) for c in map(cohorts.load, PRACTICE)]
    out, t0 = {}, time.time()
    for K in HOSPITALS:
        out[str(K)] = {}
        for arm in VIEW:
            res = []
            for v in itertools.product(*GRID.values()):
                s = dict(zip(GRID, v))
                auc = np.mean([score(c, probs(c, fits, K, arm, s, seeds), tests).groupby("outcome").auroc.mean().mean()
                               for c, fits, tests in data])
                res.append({**s, "macro_auroc": round(float(auc), 4)})
            out[str(K)][arm] = max(res, key=lambda r: r["macro_auroc"])
            print(f"[hospitals] {K} {arm}: {out[str(K)][arm]}, {time.time() - t0:.0f}s", flush=True)
    with open(FILE, "w") as f:
        json.dump({"chosen_on": "invented patients (audit/practice.py): " + ", ".join(PRACTICE),
                   "rule": "highest macro one-vs-rest AUROC, separately for each arm and network size",
                   "eps": EPS, "grid": GRID, "settings": out}, f, indent=2)


def compare(r, K, outcome, alternative="two-sided"):
    w = r[(r.hospitals == K) & (r.outcome == outcome)].pivot(index="split", columns="arm", values="auroc")
    return stats.nadeau_bengio(w["with"] - w["without"], RATIO, alternative)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=["pbc", "synthetic"])
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    if a.tune:
        return tune()
    if not a.cohort:
        ap.error("give --cohort or --tune")
    with open(FILE) as f:
        settings = json.load(f)["settings"]
    c = cohorts.load(a.cohort)
    fits, tests = make_splits(c, a.splits)
    r = pd.concat([score(c, probs(c, fits, K, arm, settings[str(K)][arm], a.seeds), tests).assign(hospitals=K, arm=arm)
                   for K in HOSPITALS for arm in VIEW], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(os.path.join(OUT, f"hospitals_{c.name}.csv"), index=False)
    rows = []
    for K, o in itertools.product(HOSPITALS, c.classes):
        t = compare(r, K, o)
        m = r[(r.hospitals == K) & (r.outcome == o)].groupby("arm").auroc.mean()
        rows.append({"hospitals": K, "outcome": o, "more_noise": np.sqrt(K - 1), "with": m["with"], "without": m["without"],
                     "difference": t["mean"], "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, f"hospitals_{c.name}_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))
    if c.rare is not None:
        t = compare(r, MAIN, c.classes[c.rare], "greater")
        print(f"[hospitals] H1, {MAIN} hospitals, {c.classes[c.rare]}: {t['mean']:+.3f}, one-sided p = {t['p']:.3g}")


if __name__ == "__main__":
    main()
