"""
How small can a hospital be?

Shrinks one hospital at a time to fewer training patients and measures, at
that hospital, (a) how much it gains from joining the federation and (b) how
exposed its patients are in the plaintext update it sends. Same data, model,
training budget and evaluation protocol as experiments/evaluate.py (12 rounds
of 3 local epochs; single-site training gets the same 36 epochs; both stop on
validation patients), over 20 repeated splits.

Shrinking: after the usual train/test split, the hospital keeps a random
subset of N of its training patients (N = 15, 25, 40, or all, about 84); the
others are simply absent from that run. Its test patients are unchanged, so
every size is scored on the same people. The three other hospitals are left
whole. Feature scaling still uses all training patients' encrypted totals
(removed patients are never test patients, so nothing leaks).

  gain      AUROC for death on the shrunk hospital's own test patients:
            federated global model minus that hospital trained alone
  exposure  membership-inference AUC (loss threshold) against the shrunk
            hospital's plaintext update at the round chosen on validation
            patients; members = its training patients, non-members = its
            validation and test patients

PRE-SPECIFIED TEST (written and committed before the first run)
  Units: (hospital shrunk, split) pairs with both values defined.
    H1  gain at N = 15 > gain with all patients
    H2  exposure at N = 15 > exposure with all patients
  Each by a one-sided paired Wilcoxon signed-rank test. "Smallest sites gain
  most and leak most" HOLDS if both p < 0.05; otherwise each half is reported
  on its own. Means with 95% confidence intervals are reported for every
  size and per hospital, as description.

Run: python experiments/small_sites.py --repeats 20
Outputs: results/small_sites/{runs,summary}.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import (P, ROOT, CirrhosisMLP, get_weights, metrics, predict_proba,  # noqa: E402
                      set_weights, local_train, split_fit_val, to_loader,
                      train_early_stopped, val_loss, weighted_average)
from attacks import mia_auc  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "small_sites")
SIZES = [15, 25, 40, None]  # None = all of the hospital's training patients


def federated(fed, seed, rounds, local_epochs, lr, target):
    """Plaintext FedAvg (numerically identical to FedRare's CKKS aggregation),
    stopping on validation loss. Returns the global model at the chosen round
    and the target hospital's update from that round."""
    torch.manual_seed(seed)
    gw = get_weights(CirrhosisMLP())
    n = np.array([len(h["fit"]) for h in fed], float)
    frac = (n / n.sum()).tolist()
    n_val = np.array([len(h["val"]) for h in fed], float)
    loaders = [to_loader(h["fit"], shuffle=True) for h in fed]
    best = (np.inf, 0, None, None)
    for rnd in range(1, rounds + 1):
        client_w = []
        for loader in loaders:
            m = CirrhosisMLP(); set_weights(m, gw)
            local_train(m, loader, epochs=local_epochs, lr=lr)
            client_w.append(get_weights(m))
        gw = weighted_average(client_w, frac)
        g = CirrhosisMLP(); set_weights(g, gw)
        v = float(np.average([val_loss(g, h["val"]) for h in fed], weights=n_val))
        if v < best[0]:
            best = (v, rnd, gw, client_w[target])
    g = CirrhosisMLP(); set_weights(g, best[2])
    u = CirrhosisMLP(); set_weights(u, best[3])
    return g, u, best[1]


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    raw, _ = P.load_raw_dataset()
    rows = []
    for rep in range(args.repeats):
        seed = 1000 + rep
        base = P.build_federation(seed, raw)
        for target in range(len(base)):
            for size in SIZES:
                fed = []
                for i, h in enumerate(base):
                    tr = h["train"]
                    if i == target and size is not None:
                        tr = tr.sample(n=min(size, len(tr)), random_state=seed).reset_index(drop=True)
                    fit, val = split_fit_val(tr, seed)
                    fed.append({"fit": fit, "val": val, "test": h["test"]})
                t = fed[target]
                torch.manual_seed(rep)
                alone = CirrhosisMLP()
                train_early_stopped(alone, t["fit"], t["val"], args.rounds * args.local_epochs, args.lr)
                g, upd, rnd = federated(fed, rep, args.rounds, args.local_epochs, args.lr, target)
                y = t["test"][P.TARGET_COLUMN].to_numpy()
                a_alone = metrics(y, predict_proba(alone, t["test"]))["auroc_death"]
                a_fed = metrics(y, predict_proba(g, t["test"]))["auroc_death"]
                non = pd.concat([t["val"], t["test"]], ignore_index=True)
                rows.append({"repeat": rep, "hospital": target + 1,
                             "size": "all" if size is None else size, "n_train": len(t["fit"]) + len(t["val"]),
                             "chosen_round": rnd, "auroc_alone": a_alone, "auroc_federated": a_fed,
                             "gain": a_fed - a_alone, "exposure_mia_auc": mia_auc(upd, t["fit"], non)})
        d = pd.DataFrame(rows); d = d[d.repeat == rep]
        print(f"[small_sites] repeat {rep + 1}/{args.repeats}: gain at 15 {d[d['size'] == 15].gain.mean():+.3f}, "
              f"all {d[d['size'] == 'all'].gain.mean():+.3f}; exposure at 15 "
              f"{d[d['size'] == 15].exposure_mia_auc.mean():.3f}, all {d[d['size'] == 'all'].exposure_mia_auc.mean():.3f}")

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT_DIR, "runs.csv"), index=False)
    summ = []
    for (hosp, size), d in [((0, s), runs[runs["size"] == s]) for s in [15, 25, 40, "all"]] + \
            [((h, s), runs[(runs.hospital == h) & (runs["size"] == s)]) for h in range(1, 5) for s in [15, 25, 40, "all"]]:
        row = {"hospital": "all" if hosp == 0 else hosp, "size": size, "n_runs": len(d),
               "n_train_mean": d.n_train.mean()}
        for k in ["auroc_alone", "auroc_federated", "gain", "exposure_mia_auc"]:
            lo, hi = ci95(d[k])
            row.update({k: d[k].mean(), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
        summ.append(row)
    s = pd.DataFrame(summ)
    small = runs[runs["size"] == 15].set_index(["repeat", "hospital"])
    full = runs[runs["size"] == "all"].set_index(["repeat", "hospital"])
    tests = {}
    for k, name in [("gain", "H1"), ("exposure_mia_auc", "H2")]:
        p = pd.concat([small[k], full[k]], axis=1, keys=["small", "full"]).dropna()
        stat = wilcoxon(p["small"], p["full"], alternative="greater")
        tests[name] = (len(p), (p["small"] - p["full"]).mean(), stat.pvalue)
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    pd.DataFrame([{"test": k, "n_pairs": v[0], "mean_difference_small_minus_full": v[1], "p_one_sided": v[2]}
                  for k, v in tests.items()]).to_csv(os.path.join(OUT_DIR, "tests.csv"), index=False)
    print(s[s.hospital == "all"].round(3).to_string(index=False))
    for k, (n, diff, p) in tests.items():
        print(f"[small_sites] {k}: small minus full = {diff:+.4f} over {n} pairs, one-sided p = {p:.4g}")
    holds = all(v[2] < 0.05 and v[1] > 0 for v in tests.values())
    print(f"[small_sites] PRIMARY: {'HOLDS' if holds else 'NOT BOTH'} "
          f"(H1 {'yes' if tests['H1'][2] < 0.05 else 'no'}, H2 {'yes' if tests['H2'][2] < 0.05 else 'no'})")


if __name__ == "__main__":
    main()
