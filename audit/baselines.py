"""
Does a small hospital gain from JOINING, or only from USING, the federation?

For each hospital in turn, at its full size and shrunk to 15 training
patients, AUROC of the clinical endpoint on that hospital's own test patients:

  local     the best model it could train on its own patients only
  join      the federated model, with this hospital taking part
  freeride  the federated model of the other hospitals; it contributes no data
  tabpfn    TabPFN on its own patients only (--tabpfn). Shares nothing.

join - local     is what experiments/small_sites.py calls the gain.
join - freeride  is what taking part adds. A hospital that gains only from
                 using the model pays the privacy price of claim 2 for nothing.

Fairness to `local`: with 15 patients a hospital would not have to train a neural
network. It gets five candidates: the network at 6, 36 and 100 epochs, ridge
logistic regression and a random forest (the last two set up as in the pilot).
The one with the best mean AUROC on the test patients is `local`. That choice
favours `local`, so any gain found is conservative.

TabPFN runs in its own environment (see requirements-audit.txt). The original
v2 weights are requested because newer ones are non-commercial and need a
login; the first run downloads them.

  python -m audit.baselines --cohort pbc
  python -m audit.baselines --cohort pbc --tabpfn --splits 20
Outputs: results/audit/{baselines,tabpfn}_<cohort>.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score

from audit import cohorts, engine, stats
from audit.run_audit import OUT, ROUNDS
from audit.utility import RATIO, make_splits, predict

SMALL = 15
LOCAL_EPOCHS = [6, 36, 100]


def site_auroc(c, scores, test):
    """Mean over seeds of the endpoint AUROC; NaN if the test patients share one outcome."""
    t = c.y[test] == c.event
    if t.all() or not t.any():
        return np.nan
    return float(np.mean([roc_auc_score(t, s[test]) for s in scores]))


def settings_for(c, fits):
    """(hospital, size label, its training indices): natural size, and 15 where that is smaller."""
    for k in range(c.K):
        yield k, "all", fits[k]
        if fits[k].shape[1] > SMALL:
            yield k, str(SMALL), fits[k][:, :SMALL]  # split order is random, so this is a random subset


def run_networks(c, fits, tests, seeds, chunk):
    def fed(X, y, f, sizes, gen, init_gen):
        return engine.train_fedavg(X, y, f, sizes, gen, init_gen, rounds=ROUNDS["fedavg"])[0]

    rows = []
    for k, size, own in settings_for(c, fits):
        others = [f for i, f in enumerate(fits) if i != k]
        runs = {"join": (others + [own], fed), "freeride": (others, fed)}
        for e in LOCAL_EPOCHS:
            runs[f"local_{e}"] = ([own], lambda X, y, f, sizes, gen, init_gen, e=e: engine.train_fedavg(
                X, y, f, sizes, gen, init_gen, rounds=1, local_epochs=e)[0])
        for name, (f, fn) in runs.items():
            pr = predict(c, f, seeds, 0, chunk, fn)[..., c.event]
            rows += [{"split": j, "site": c.site_names[k], "size": size, "n_train": own.shape[1], "method": name,
                      "auroc": site_auroc(c, pr[j], tests[k][j])} for j in range(pr.shape[0])]
        print(f"[baselines] {c.site_names[k]} size {size} done", flush=True)
    return pd.DataFrame(rows)


def ridge(X, t):
    folds = min(5, int(np.bincount(t).min()))
    if folds >= 3:
        return LogisticRegressionCV(Cs=[.01, .03, .1, .3, 1], cv=folds, scoring="neg_log_loss", max_iter=2000).fit(X, t)
    return LogisticRegression(C=0.1, max_iter=2000).fit(X, t)


def forest(X, t):
    return RandomForestClassifier(300, min_samples_leaf=2, random_state=0).fit(X, t)


def run_simple(c, fits, tests):
    """The hospital's own model without a neural network: endpoint against the rest."""
    rows = []
    for k, size, own in settings_for(c, fits):
        for j in range(own.shape[0]):
            tr, te = own[j], tests[k][j]
            t = (c.y[tr] == c.event).astype(int)
            for name, fit in (("local_ridge", ridge), ("local_forest", forest)):
                s = np.full(len(c.y), 0.5)      # one outcome only: nothing to learn, AUROC 0.5
                if t.min() != t.max():
                    s[te] = fit(c.X[tr], t).predict_proba(c.X[te])[:, 1]
                rows.append({"split": j, "site": c.site_names[k], "size": size, "n_train": len(tr),
                             "method": name, "auroc": site_auroc(c, [s], te)})
    print("[baselines] ridge and forest done", flush=True)
    return pd.DataFrame(rows)


def run_tabpfn(c, fits, tests):
    os.environ.setdefault("TABPFN_MODEL_VERSION", "v2")  # must be set before the import
    from tabpfn import TabPFNClassifier

    rows = []
    for k, size, own in settings_for(c, fits):
        for j in range(own.shape[0]):
            tr, te = own[j], tests[k][j]
            if len(np.unique(c.y[tr])) < 2:
                s = np.zeros(len(te))  # one outcome only: nothing to learn, AUROC 0.5
            else:
                clf = TabPFNClassifier(device="cpu", random_state=j).fit(c.X[tr], c.y[tr])
                classes = list(clf.classes_)
                s = clf.predict_proba(c.X[te])[:, classes.index(c.event)] if c.event in classes else np.zeros(len(te))
            full = np.zeros(len(c.y))
            full[te] = s
            rows.append({"split": j, "site": c.site_names[k], "size": size, "n_train": len(tr),
                         "method": "tabpfn", "auroc": site_auroc(c, [full], te)})
        print(f"[baselines] tabpfn {c.site_names[k]} size {size} done", flush=True)
    return pd.DataFrame(rows)


def with_best_local(r):
    """Keep, per size, the hospital's own model with the best mean AUROC, renamed `local`."""
    keep = [r[~r.method.str.startswith("local_")]]
    for _, d in r[r.method.str.startswith("local_")].groupby("size"):
        best = d.groupby("method").auroc.mean().idxmax()
        keep.append(d[d.method == best].assign(method="local"))
    return pd.concat(keep, ignore_index=True)


def compare(r, size, a, b, alternative="two-sided"):
    """Corrected test of a - b at one size, averaging hospitals within each split."""
    w = r[r["size"] == size].pivot(index=["split", "site"], columns="method", values="auroc")
    return stats.nadeau_bengio((w[a] - w[b]).groupby("split").mean(), RATIO, alternative)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="pbc", choices=["pbc", "heart", "synthetic"])
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tabpfn", action="store_true", help="run only the TabPFN baseline")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    c = cohorts.load(a.cohort)
    fits, tests = make_splits(c, a.splits)
    os.makedirs(OUT, exist_ok=True)
    main_csv, tab_csv = (os.path.join(OUT, f"{n}_{c.name}.csv") for n in ("baselines", "tabpfn"))
    if a.tabpfn:
        run_tabpfn(c, fits, tests).to_csv(tab_csv, index=False)
    else:
        pd.concat([run_networks(c, fits, tests, a.seeds, a.chunk), run_simple(c, fits, tests)],
                  ignore_index=True).to_csv(main_csv, index=False)
    if not os.path.exists(main_csv):
        return
    every = pd.read_csv(main_csv, dtype={"size": str})
    print("own models, mean AUROC (the best one is `local`):")
    print(every[every.method.str.startswith("local_")].groupby(["size", "method"]).auroc.mean().unstack().round(3).to_string())
    r = with_best_local(every)
    pairs = [("join", "local"), ("join", "freeride")]
    if os.path.exists(tab_csv):
        r = pd.concat([r, pd.read_csv(tab_csv, dtype={"size": str})], ignore_index=True)
        pairs.append(("join", "tabpfn"))
    print(r.groupby(["size", "site", "method"]).auroc.mean().unstack().round(3).to_string())
    for size in r["size"].unique():
        for x, y in pairs:
            t = compare(r, size, x, y)
            print(f"[baselines] size {size}: {x} - {y} = {t['mean']:+.3f} "
                  f"[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}], p = {t['p']:.4g} over {t['n']} splits")


if __name__ == "__main__":
    main()
