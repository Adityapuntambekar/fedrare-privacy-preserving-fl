"""
How much do common evaluation mistakes inflate federated-learning results?

Each condition adds one mistake to the correct protocol of
experiments/evaluate.py (plaintext FedAvg, which experiments/evaluate.py shows
is numerically identical to FedRare's encrypted FedAvg), over the same 20
repeated splits:

  correct            federated train-only preprocessing, model chosen by
                     validation loss, metrics on held-out test patients
  + leaky_preprocess imputation and scaling fitted on ALL patients (test
                     patients included, data pooled) before splitting
  + test_selection   the round reported is the one with the best TEST AUROC
  + training_metric  the reported numbers are each hospital's local model
                     on its OWN TRAINING patients (what FedRare's first
                     version logged as "accuracy")
  original_protocol  FedRare's first version: raw-scale labs, leaky
                     preprocessing, final round of 12, training metrics

Run: python experiments/pitfalls.py --repeats 20
Outputs: results/pitfalls/per_repeat.csv, summary.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import (P, ROOT, CirrhosisMLP, get_weights, metrics, predict_proba,  # noqa: E402
                      set_weights, local_train, split_fit_val, to_loader, val_loss,
                      weighted_average)

OUT_DIR = os.path.join(ROOT, "results", "pitfalls")


def build_leaky(seed, raw, log_labs):
    """The original, leaky pipeline: impute and scale on all 418 patients,
    then split each hospital with the same rows as the correct pipeline."""
    hospitals = P.assign_hospitals(P.encode(raw))
    pooled = pd.concat(hospitals, ignore_index=True)
    med = {c: pooled[c].median() for c in P.NUMERIC_COLUMNS}
    mode = {c: pooled[c].mode().iloc[0] for c in P.DISCRETE_COLUMNS}
    tf = P.log_transform if log_labs else (lambda d: d)
    filled = [tf(h.fillna({**med, **mode})) for h in hospitals]
    allf = pd.concat(filled, ignore_index=True)
    mean, std = allf[P.NUMERIC_COLUMNS].mean(), allf[P.NUMERIC_COLUMNS].std(ddof=0)
    out = []
    for h in filled:
        tr, te = P.split_hospital(h, seed)
        tr, te = tr.copy(), te.copy()
        for d in (tr, te):
            d[P.NUMERIC_COLUMNS] = (d[P.NUMERIC_COLUMNS] - mean) / std
            d[P.TARGET_COLUMN] = d[P.TARGET_COLUMN].astype(int)
        out.append({"train": tr.reset_index(drop=True), "test": te.reset_index(drop=True)})
    return out


def run_tracked(fed, seed, rounds, local_epochs, lr, use_val=True):
    """Plaintext FedAvg; per round: global model's pooled test metrics,
    federated validation loss, and local models' metrics on own training data."""
    torch.manual_seed(seed)
    gw = get_weights(CirrhosisMLP())
    fit_key = "fit" if use_val else "train"
    n = np.array([len(h[fit_key]) for h in fed], float)
    frac = (n / n.sum()).tolist()
    loaders = [to_loader(h[fit_key], shuffle=True) for h in fed]
    test = pd.concat([h["test"] for h in fed], ignore_index=True)
    y_test = test[P.TARGET_COLUMN].to_numpy()
    rows = []
    for rnd in range(1, rounds + 1):
        client_w, tr_y, tr_p = [], [], []
        for h, loader in zip(fed, loaders):
            m = CirrhosisMLP(); set_weights(m, gw)
            local_train(m, loader, epochs=local_epochs, lr=lr)
            client_w.append(get_weights(m))
            tr_y.append(h[fit_key][P.TARGET_COLUMN].to_numpy())
            tr_p.append(predict_proba(m, h[fit_key]))
        gw = weighted_average(client_w, frac)
        g = CirrhosisMLP(); set_weights(g, gw)
        te = metrics(y_test, predict_proba(g, test))
        tr = metrics(np.concatenate(tr_y), np.concatenate(tr_p))
        v = (float(np.average([val_loss(g, h["val"]) for h in fed],
                              weights=[len(h["val"]) for h in fed])) if use_val else np.nan)
        rows.append({"round": rnd, "val_loss": v,
                     "test_accuracy": te["accuracy"], "test_auroc": te["auroc_death"],
                     "train_accuracy": tr["accuracy"], "train_auroc": tr["auroc_death"]})
    return pd.DataFrame(rows)


def pick(log, by):
    if by == "val":
        return log.loc[log.val_loss.idxmin()]
    if by == "test":
        return log.loc[log.test_auroc.idxmax()]
    return log.iloc[-1]  # final round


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

    def rec(rep, cond, r, metric_set):
        rows.append({"repeat": rep, "condition": cond, "round": int(r["round"]),
                     "accuracy": r[f"{metric_set}_accuracy"], "auroc_death": r[f"{metric_set}_auroc"]})

    for rep in range(args.repeats):
        seed = 1000 + rep
        good = P.build_federation(seed, raw, log_labs=True)
        leaky = build_leaky(seed, raw, log_labs=True)
        orig = build_leaky(seed, raw, log_labs=False)
        for fed in (good, leaky):
            for h in fed:
                h["fit"], h["val"] = split_fit_val(h["train"], seed)

        lg = run_tracked(good, rep, args.rounds, args.local_epochs, args.lr)
        ll = run_tracked(leaky, rep, args.rounds, args.local_epochs, args.lr)
        lo = run_tracked(orig, rep, args.rounds, args.local_epochs, args.lr, use_val=False)

        rec(rep, "correct", pick(lg, "val"), "test")
        rec(rep, "leaky_preprocess", pick(ll, "val"), "test")
        rec(rep, "test_selection", pick(lg, "test"), "test")
        rec(rep, "training_metric", pick(lg, "val"), "train")
        rec(rep, "original_protocol", pick(lo, "final"), "train")
        rec(rep, "original_protocol_true_test", pick(lo, "final"), "test")
        d = pd.DataFrame([r for r in rows if r["repeat"] == rep]).set_index("condition")
        print(f"[pitfalls] repeat {rep + 1}/{args.repeats}: accuracy correct "
              f"{d.loc['correct', 'accuracy']:.3f} vs original protocol "
              f"{d.loc['original_protocol', 'accuracy']:.3f}")

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(OUT_DIR, "per_repeat.csv"), index=False)
    base = per[per.condition == "correct"].set_index("repeat")
    summ = []
    for cond, d in per.groupby("condition", sort=False):
        d = d.set_index("repeat")
        for k in ["accuracy", "auroc_death"]:
            diff = (d[k] - base[k]).dropna()
            p = wilcoxon(diff).pvalue if cond != "correct" and np.any(diff != 0) else np.nan
            summ.append({"condition": cond, "metric": k, "mean": d[k].mean(), "sd": d[k].std(),
                         "inflation_vs_correct": diff.mean(), "wilcoxon_p": p,
                         "repeats_inflated": int((diff > 0).sum()), "n": len(diff)})
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
