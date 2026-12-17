"""
Are the rarest patients the most exposed?

Per-patient privacy exposure in plaintext federated learning, against how
unusual each patient is. Same data, model, protocol and seeds as
experiments/attacks.py (whose pooled membership AUC this script reproduces as
a check), over 20 repeated splits.

Why per patient is measurable: each patient's hospital is fixed, but in each
split the patient is either in that hospital's training set (a member) or held
out (its validation or test patients, a non-member). Across 20 splits a
patient is a member in about 13 and a non-member in about 7.

Exposure (per patient). The loss-threshold attack (Yeom et al. 2018) scores a
record by the log-probability of its true outcome under the hospital's update.
A patient's exposure is the mean score when they were trained on minus the
mean score when they were not: how much more confidently the update "knows"
them because they were in it. This is the in/out comparison of Carlini et al.
(2022, LiRA), averaged rather than modelled. Higher = easier to identify as a
member. Measured on the plaintext update the hospital sends (what an
unencrypted server sees) and, secondary, on the averaged global model (what the
hospitals see under FedRare too).

Unusualness (per patient). Mean Euclidean distance to the k = 5 nearest other
patients, in the 17 features (median-imputed, log labs, standardised over the
whole cohort: an analysis-time property, never used in training).
  primary   : within the patient's own hospital (the population the attacked
              update was trained on)
  secondary : across the whole cohort (confounded with site, reported for
              comparison)

PRE-SPECIFIED TEST (written and committed before the first run)
  Primary analysis: plaintext hospital update at each split's early-stopped
  round (chosen on validation patients, as in attacks.py), primary
  unusualness. Two statistics over the patients with at least 3 member and 3
  non-member splits:
    S1  Spearman correlation between unusualness and exposure
    S2  mean exposure of the most unusual fifth minus the least unusual fifth
  Each gets a one-sided permutation p-value (10,000 shuffles of unusualness
  across patients, seed 0). The hypothesis HOLDS if both S1 > 0 and S2 > 0
  with p < 0.05 each. Otherwise it is reported as not detected at n = 418.
  Reported alongside, not part of the decision: round 30 (most leakage), the
  cohort-wide unusualness, the global model, and the split-half reliability of
  the per-patient exposure (splits 0-9 vs 10-19, Spearman) to show how noisy a
  single patient's estimate is.

Run: python experiments/rare_exposure.py --repeats 20
Outputs: results/rare_exposure/{patients,summary}.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import (P, ROOT, CirrhosisMLP, get_weights, set_weights,  # noqa: E402
                      local_train, split_fit_val, to_loader, val_loss, weighted_average)
from attacks import log_prob_true, mia_auc  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "rare_exposure")
K = 5
N_PERM = 10_000
MIN_EACH = 3


def hospitals_with_ids(raw):
    """P.assign_hospitals with a stable patient id column 'pid' (the row of the
    encoded cohort). Hospital membership does not depend on the split seed."""
    enc = P.encode(raw)
    enc["pid"] = np.arange(len(enc))
    return P.assign_hospitals(enc)


def build_federation_with_ids(split_seed, hospitals):
    """P.build_federation, step for step, keeping 'pid' (never a feature)."""
    raw_splits = [P.local_impute(*P.split_hospital(h, split_seed)) for h in hospitals]
    splits = [(P.log_transform(tr), P.log_transform(te)) for tr, te in raw_splits]
    mean, std, _ = P.federated_standardization_stats([tr for tr, _ in splits])
    out = []
    for tr, te in splits:
        tr_s, te_s = tr.copy(), te.copy()
        tr_s[P.NUMERIC_COLUMNS] = (tr[P.NUMERIC_COLUMNS] - mean) / std
        te_s[P.NUMERIC_COLUMNS] = (te[P.NUMERIC_COLUMNS] - mean) / std
        for d in (tr_s, te_s):
            d[P.TARGET_COLUMN] = d[P.TARGET_COLUMN].astype(int)
        out.append({"train": tr_s.reset_index(drop=True), "test": te_s.reset_index(drop=True)})
    return out


def unusualness(hospitals):
    """k-NN distance within own hospital and across the cohort, per pid."""
    allp = pd.concat([h.assign(hospital=i + 1) for i, h in enumerate(hospitals)], ignore_index=True)
    x = allp[P.FEATURE_COLUMNS].copy()
    x[P.LOG_COLUMNS] = np.log(x[P.LOG_COLUMNS].clip(lower=1e-6))
    x = x.fillna(x.median())
    x = ((x - x.mean()) / x.std(ddof=0)).to_numpy()
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    cohort = np.sort(d, 1)[:, :K].mean(1)
    hosp = allp["hospital"].to_numpy()
    within = np.array([np.sort(d[i, hosp == hosp[i]])[:K].mean() for i in range(len(allp))])
    return pd.DataFrame({"pid": allp["pid"].to_numpy(), "hospital": hosp,
                         "status": allp[P.TARGET_COLUMN].to_numpy(),
                         "stage": allp["Stage"].to_numpy(),
                         "unusual_within": within, "unusual_cohort": cohort})


def perm_test(u, e, rng):
    """One-sided permutation p-values for Spearman (S1) and top-bottom fifth (S2)."""
    def stats(uu):
        q = np.quantile(uu, [0.2, 0.8])
        return spearmanr(uu, e).correlation, e[uu >= q[1]].mean() - e[uu <= q[0]].mean()
    s1, s2 = stats(u)
    null = np.array([stats(rng.permutation(u)) for _ in range(N_PERM)])
    return s1, (1 + (null[:, 0] >= s1).sum()) / (N_PERM + 1), s2, (1 + (null[:, 1] >= s2).sum()) / (N_PERM + 1)


def exposure(scores, when, target, reps=None):
    d = scores[(scores.when == when) & (scores.target == target)]
    if reps is not None:
        d = d[d.repeat.isin(reps)]
    g = d.groupby(["pid", "member"]).score.agg(["mean", "count"]).unstack("member")
    g = g.reindex(columns=pd.MultiIndex.from_product([["mean", "count"], [0, 1]]))
    g[("count", 0)] = g[("count", 0)].fillna(0); g[("count", 1)] = g[("count", 1)].fillna(0)
    g = g[(g[("count", 1)] >= MIN_EACH) & (g[("count", 0)] >= MIN_EACH)]
    return (g[("mean", 1)] - g[("mean", 0)]).rename("exposure")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    raw, _ = P.load_raw_dataset()
    hospitals = hospitals_with_ids(raw)
    rows, check = [], []

    for rep in range(args.repeats):
        seed = 1000 + rep
        fed = build_federation_with_ids(seed, hospitals)
        for h in fed:
            h["fit"], h["val"] = split_fit_val(h["train"], seed)
            h["non"] = pd.concat([h["val"], h["test"]], ignore_index=True)
            h["all"] = pd.concat([h["fit"].assign(member=1), h["non"].assign(member=0)], ignore_index=True)
        n = np.array([len(h["fit"]) for h in fed], float)
        frac = (n / n.sum()).tolist()
        n_val = np.array([len(h["val"]) for h in fed], float)

        torch.manual_seed(rep)                       # same RNG sequence as attacks.py
        gw = get_weights(CirrhosisMLP())
        loaders = [to_loader(h["fit"], shuffle=True) for h in fed]
        per_round, best = {}, (np.inf, 0)
        for rnd in range(1, args.rounds + 1):
            client_w, sc = [], []
            for h, loader in zip(fed, loaders):
                m = CirrhosisMLP(); set_weights(m, gw)
                local_train(m, loader, epochs=args.local_epochs, lr=args.lr)
                client_w.append(get_weights(m))
                sc.append(("hospital_update_plaintext", h["all"], log_prob_true(m, h["all"]),
                           mia_auc(m, h["fit"], h["non"])))
            gw = weighted_average(client_w, frac)
            g = CirrhosisMLP(); set_weights(g, gw)
            for h in fed:
                sc.append(("global_model", h["all"], log_prob_true(g, h["all"]), np.nan))
            per_round[rnd] = sc
            v = float(np.average([val_loss(g, h["val"]) for h in fed], weights=n_val))
            if v < best[0]:
                best = (v, rnd)
        for when, rnd in [("early_stopped_round", best[1]), (f"round_{args.rounds}", args.rounds)]:
            for target, df, s, auc in per_round[rnd]:
                rows.append(pd.DataFrame({"repeat": rep, "when": when, "target": target,
                                          "pid": df["pid"].to_numpy(), "member": df["member"].to_numpy(),
                                          "score": s}))
                if when == "early_stopped_round" and target == "hospital_update_plaintext":
                    check.append(auc)
        print(f"[rare_exposure] repeat {rep + 1}/{args.repeats}: early-stop round {best[1]}, "
              f"pooled membership AUC {np.mean(check[-4:]):.3f}")

    scores = pd.concat(rows, ignore_index=True)
    scores.to_csv(os.path.join(OUT_DIR, "scores.csv.gz"), index=False)
    u = unusualness(hospitals).set_index("pid")
    rng = np.random.default_rng(0)
    summ, patients = [], u.copy()
    for when in ["early_stopped_round", f"round_{args.rounds}"]:
        for target in ["hospital_update_plaintext", "global_model"]:
            e = exposure(scores, when, target)
            patients[f"exposure_{target}_{when}"] = e
            rel = spearmanr(*pd.concat([exposure(scores, when, target, range(0, 10)),
                                        exposure(scores, when, target, range(10, 20))], axis=1, join="inner").T.values).correlation
            for measure in ["unusual_within", "unusual_cohort"]:
                j = pd.concat([u[measure], e], axis=1, join="inner").dropna()
                if len(j) < 20:  # too few repeats for per-patient estimates (smoke tests)
                    continue
                s1, p1, s2, p2 = perm_test(j[measure].to_numpy(), j["exposure"].to_numpy(), rng)
                primary = when == "early_stopped_round" and target == "hospital_update_plaintext" and measure == "unusual_within"
                summ.append({"when": when, "target": target, "unusualness": measure, "primary": primary,
                             "n_patients": len(j), "mean_exposure": j.exposure.mean(),
                             "spearman_S1": s1, "p_S1": p1, "top_minus_bottom_fifth_S2": s2, "p_S2": p2,
                             "holds": bool(s1 > 0 and s2 > 0 and p1 < 0.05 and p2 < 0.05),
                             "split_half_reliability": rel})
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    patients.reset_index().to_csv(os.path.join(OUT_DIR, "patients.csv"), index=False)
    print(f"[rare_exposure] check: pooled membership AUC at early stop {np.mean(check):.3f} "
          f"(attacks.py reports 0.556)")
    print(s.round(4).to_string(index=False))
    if s.empty:
        return
    prim = s[s.primary].iloc[0]
    print(f"[rare_exposure] PRIMARY: S1 = {prim.spearman_S1:.3f} (p = {prim.p_S1:.4f}), "
          f"S2 = {prim.top_minus_bottom_fifth_S2:.4f} (p = {prim.p_S2:.4f}) -> "
          f"{'HOLDS' if prim.holds else 'NOT DETECTED'}")


if __name__ == "__main__":
    main()
