"""
Is it rarity that exposes patients? A controlled test on real hospitals.

PBC has one rare outcome with 25 patients, so "transplant patients are the most
exposed" could be a quirk of that disease. Here the same patients are made rare
or common on purpose. In Fed-Heart-Disease about half the patients have heart
disease. We thin that group from 50% to 5% of every hospital, keep the number
of patients per hospital fixed, and measure how exposed the thinned group is to
a partner hospital. If rarity itself is the cause, exposure rises as the group
shrinks.

Design
  hospitals  those with at least 20 patients WITHOUT the outcome. Fixed rule;
             it leaves out Switzerland, which has 1.
  size       n = floor(patients without the outcome / 0.95), so that every
             level can be filled. The same n at every level.
  draws      for each level, many random cohorts of that make-up; in each, many
             federations are trained on a random half of every hospital, as in
             run_audit.py (arm fedavg, view `trajectory`).
  exposure   parametric per-patient membership AUC with the finite-pool
             correction, averaged per patient over the draws that hold them.
Pre-specified comparison (T5): patients with heart disease, 5% against 50%,
paired by patient, one-sided Wilcoxon.

Beside T5, not part of the decision: T5 treats patients as independent, but they
share the same random cohorts, so its p-value is somewhat too small. The check
`by_cohort` gives the average of every cohort, and an interval for the same
difference that resamples the patients AND the cohorts.

  python -m audit.rarity --cohort synthetic --draws 2 --models 64     (a check)
  python -m audit.rarity --cohort heart
Output: results/audit/rarity_<cohort>{,_summary,_cohorts,_check}.csv
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from audit import cohorts, engine, stats
from audit.analyse import in_out_stats
from audit.run_audit import OUT, train

LEVELS = [0.50, 0.25, 0.10, 0.05]
MIN_OTHERS = 20


def hospitals_and_sizes(rare, site, K):
    out = []
    for k in range(K):
        others, r = int((~rare & (site == k)).sum()), int((rare & (site == k)).sum())
        n = int(others / (1 - min(LEVELS)))
        if others >= MIN_OTHERS and r >= round(max(LEVELS) * n):
            out.append((k, n))
    return out


def draw_cohort(rare, site, plan, level, rng):
    """Patient indices of one random cohort in which the group makes up `level`."""
    idx = []
    for k, n in plan:
        r = max(1, round(level * n))
        idx += [rng.choice(np.where(rare & (site == k))[0], r, replace=False),
                rng.choice(np.where(~rare & (site == k))[0], n - r, replace=False)]
    return np.concatenate(idx)


def exposure(X, y, site, models, seed, arm="fedavg", chunk=64):
    """Corrected per-patient membership AUC in one cohort. site must be 0..K-1."""
    K, scores, member = int(site.max()) + 1, [], []
    sizes = engine.layer_sizes("mlp", X.shape[1], int(y.max()) + 1)
    Xt, yt, st = torch.as_tensor(X), torch.as_tensor(y).long(), torch.as_tensor(site).long()
    for s in range(0, models, chunk):
        M = min(chunk, models - s)
        gen = torch.Generator().manual_seed(seed * 1_000_003 + s + 1)
        shared = arm != "null"
        init_gen = torch.Generator().manual_seed(seed if shared else seed * 1_000_003 + s + 1)
        fits = []
        for k in range(K):
            own = torch.where(st == k)[0]
            fits.append(own[torch.rand(M, len(own), generator=gen).argsort(1)[:, :round(len(own) / 2)]])
        _, sc, _ = train(arm, Xt, yt, fits, sizes, gen, init_gen, K, site=st, shared_init=shared)
        A = torch.zeros(M, len(y), dtype=torch.bool)
        for f in fits:
            A.scatter_(1, f, True)
        scores.append(sc["final" if arm == "null" else "trajectory"].numpy())
        member.append(A.numpy())
    mi, vi, mo, vo = in_out_stats(np.concatenate(scores), np.concatenate(member))
    n = np.bincount(site)
    f_in, f_out = stats.fpc(np.round(n / 2), n)
    return stats.parametric_auc(mi, mo, vi / f_in[site], vo / f_out[site])


def paired(per, a=0.05, b=0.50):
    """Rare-group patients: exposure at level a minus level b."""
    w = per[per.group == "thinned"].pivot(index="patient", columns="level", values="auc")
    d = (w[a] - w[b]).dropna()
    return d, float(wilcoxon(d, alternative="greater").pvalue)


def by_cohort(long, a=0.05, b=0.50, n_boot=5000, seed=0):
    """(per-cohort averages, check) for the rare group. long: one row per level, draw and patient.

    The difference is the one of `paired`: each patient's average over the cohorts
    that hold them, at level a minus level b, averaged over patients seen at both.
    The bootstrap draws patients and, separately at each level, cohorts."""
    q = long[long.group == "thinned"]
    each = q.groupby(["level", "draw"], as_index=False).agg(patients=("patient", "size"), auc=("auc", "mean"))
    A, B = (q[q.level == v].pivot(index="patient", columns="draw", values="auc") for v in (a, b))
    both = A.index.intersection(B.index)
    A, B = A.loc[both].to_numpy(), B.loc[both].to_numpy()

    def average(M, w):  # per patient, over cohorts drawn w times; NaN if none of theirs was drawn
        n = (~np.isnan(M)) @ w
        return np.divide(np.nan_to_num(M) @ w, n, out=np.full(len(M), np.nan), where=n > 0)

    one, rng, boot = [np.ones(M.shape[1]) for M in (A, B)], np.random.default_rng(seed), []
    for _ in range(n_boot):
        wa, wb = (rng.multinomial(len(o), o / len(o)).astype(float) for o in one)
        d = (average(A, wa) - average(B, wb))[rng.integers(0, len(both), len(both))]
        boot.append(np.nanmean(d))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ca, cb = (each[each.level == v].auc for v in (a, b))
    return each, {"difference": float(np.mean(average(A, one[0]) - average(B, one[1]))), "ci_low": lo, "ci_high": hi,
                  "patients": len(both), "cohorts_per_level": A.shape[1],
                  # half of them if rarity does nothing. (Comparing with the HIGHEST cohort at b would
                  # mislead: cohorts at a hold fewer rare patients, so their averages scatter more.)
                  "cohorts_at_a_above_average_at_b": int((ca > cb.mean()).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="heart", choices=["heart", "synthetic"])
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--models", type=int, default=256)
    ap.add_argument("--arm", default="fedavg", choices=["fedavg", "null"])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    c = cohorts.load(a.cohort)
    rare = c.y == c.event
    y = rare.astype(int)
    plan = hospitals_and_sizes(rare, c.site, c.K)
    print("[rarity] hospitals and sizes:", [(c.site_names[k], n) for k, n in plan])
    new_site = {k: i for i, (k, _) in enumerate(plan)}
    rows, t0 = [], time.time()
    for level in LEVELS:
        for d in range(a.draws):
            idx = draw_cohort(rare, c.site, plan, level, np.random.default_rng([d, round(level * 100)]))
            site = np.array([new_site[k] for k in c.site[idx]])
            auc = exposure(c.X[idx], y[idx], site, a.models, seed=1000 * round(level * 100) + d, arm=a.arm)
            rows.append(pd.DataFrame({"level": level, "draw": d, "patient": c.pid[idx],
                                      "group": np.where(rare[idx], "thinned", "others"), "auc": auc}))
        print(f"[rarity] {level:.0%} done, {time.time() - t0:.0f}s", flush=True)
    long = pd.concat(rows)
    per = long.groupby(["level", "group", "patient"], as_index=False).auc.mean()
    out = []
    for (level, group), q in per.groupby(["level", "group"]):
        lo, hi = stats.bootstrap_mean_ci(q.auc)
        out.append({"level": level, "group": group, "patients": len(q), "auc": q.auc.mean(), "ci_low": lo, "ci_high": hi})
    s = pd.DataFrame(out)
    os.makedirs(OUT, exist_ok=True)
    name = f"rarity_{a.cohort}" + ("" if a.arm == "fedavg" else f"_{a.arm}")
    per.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    s.to_csv(os.path.join(OUT, name + "_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))
    d, p = paired(per)
    print(f"[rarity] thinned group, 5% minus 50%: {d.mean():+.3f} over {len(d)} patients, one-sided p = {p:.3g}")
    each, check = by_cohort(long)
    each.to_csv(os.path.join(OUT, name + "_cohorts.csv"), index=False)
    pd.DataFrame([check]).to_csv(os.path.join(OUT, name + "_check.csv"), index=False)
    print(f"[rarity] resampling patients and cohorts: {check['difference']:+.3f} "
          f"[{check['ci_low']:+.3f}, {check['ci_high']:+.3f}]; {check['cohorts_at_a_above_average_at_b']} of "
          f"{check['cohorts_per_level']} cohorts at 5% lie above the average at 50%")


if __name__ == "__main__":
    main()
