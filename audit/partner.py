"""
A stronger partner hospital. Reported beside T2 and T3, never part of the decision.

The main attack looks at every round's model. A partner hospital can do more. It
opens every round's total and knows its own part, so it can subtract that part
and is left with what the OTHER hospitals sent together. Here it asks, in every
round, how far the others' part points along the gradient of the patient it is
curious about: a hospital that trained on this patient pushed the model that way.

Everything else is as in run_audit.py and analyse.py: the same models, the same
random halves, LiRA with the finite-pool correction. The attacker is never the
patient's own hospital, so each patient has K - 1 possible attackers:
  partner  the average over them (a typical partner hospital)
  worst    the one that learns most about this patient

The privacy guarantee covers this attack too: it uses only what a partner
hospital sees, which is what epsilon is stated for. `limit` is the highest
exposure the guarantee allows any attack.

  python -m audit.partner --cohort pbc
Outputs: results/audit/partner_<cohort>{,_patients}.csv
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from audit import cohorts, dp, engine, stats
from audit.analyse import in_out_stats
from audit.primary import EPS
from audit.run_audit import OUT, draw_members, train

ARMS = [("fedavg", None), ("dp_inf", None), ("dp", EPS)]


def others(parts, k):
    """The round's total minus hospital k's own part."""
    rest = [p for j, p in enumerate(parts) if j != k]
    return [tuple(sum(p[layer][i] for p in rest) for i in (0, 1)) for layer in range(len(rest[0]))]


def attack(c, arm, eps=None, models=2048, chunk=64, seed=0):
    """Per-patient exposure to every possible partner: (K, patients), NaN for the own hospital."""
    X, y, site = torch.as_tensor(c.X), torch.as_tensor(c.y).long(), torch.as_tensor(c.site).long()
    sizes, K = engine.layer_sizes("mlp", X.shape[1], len(c.classes)), c.K
    sign = -1.0 if arm.startswith("fedavg") else 1.0   # an update walks against the gradient; a DP part is a gradient
    scores, member, info = [], [], {}
    for done in range(0, models, chunk):
        M = min(chunk, models - done)
        gen, init = torch.Generator().manual_seed(seed * 1_000_003 + done + 1), torch.Generator().manual_seed(seed)
        fits, _, n = draw_members(c, M, 0.5, 1.0, seed, gen)
        s = torch.zeros(K, M, len(y))

        def watch(model, parts):
            for k, a in enumerate(engine.alignment(model, X, y, [others(parts, k) for k in range(K)])):
                s[k] += sign * a

        _, _, info = train(arm, X, y, fits, sizes, gen, init, K, eps, shared_init=True, watch=watch)
        A = torch.zeros(M, len(y), dtype=torch.bool)
        for f in fits:
            A.scatter_(1, f, True)
        scores.append(s.numpy())
        member.append(A.numpy())
    S, A, n = np.concatenate(scores, 1), np.concatenate(member), np.array(n, float)
    f_in, f_out = (f[c.site] for f in stats.fpc(n[:, 0], n[:, 1]))
    auc = np.empty((K, len(c.y)))
    for k in range(K):
        mi, vi, mo, vo = in_out_stats(S[k], A)
        auc[k] = np.where(c.site == k, np.nan, stats.parametric_auc(mi, mo, vi / f_in, vo / f_out))
    return auc, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="pbc", choices=["pbc", "heart", "synthetic"])
    ap.add_argument("--models", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    c = cohorts.load(a.cohort)
    outcome, site = np.array(c.classes)[c.y], np.array(c.site_names)[c.site]
    pats, rows, t0 = [], [], time.time()
    for arm, eps in ARMS:
        auc, info = attack(c, arm, eps, a.models)
        name = arm if eps is None else f"{arm}_eps{eps:g}"
        limit = dp.auc_bound(dp.mu_total(info["z"], info["steps"], c.K, "participant", "replace_one")) if eps else np.nan
        p = pd.DataFrame({"pid": c.pid, "site": site, "outcome": outcome, "arm": name,
                          "partner": np.nanmean(auc, 0), "worst": np.nanmax(auc, 0)})
        pats.append(p)
        for g in c.classes:
            q = p[p.outcome == g]
            lo, hi = stats.bootstrap_mean_ci(q.partner)
            rows.append({"arm": name, "outcome": g, "patients": len(q), "partner": q.partner.mean(), "ci_low": lo,
                         "ci_high": hi, "worst": q.worst.mean(), "limit": limit})
        print(f"[partner] {name} done, {time.time() - t0:.0f}s", flush=True)
    r, p = pd.DataFrame(rows), pd.concat(pats)
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(os.path.join(OUT, f"partner_{c.name}.csv"), index=False)
    p.to_csv(os.path.join(OUT, f"partner_{c.name}_patients.csv"), index=False)
    print(r.round(3).to_string(index=False))
    if c.rare is None:
        return
    w = p.pivot(index="pid", columns="arm", values="partner").loc[c.pid]
    rare = c.y == c.rare
    diff, pv = stats.stratified_permutation(w.fedavg.to_numpy(), rare, c.site)
    d = (w.fedavg - w[f"dp_eps{EPS:g}"])[rare]
    lo, hi = stats.bootstrap_mean_ci(d)
    print(f"[partner] as T2: {c.classes[c.rare]} minus others {diff:+.3f}, p = {pv:.3g}")
    print(f"[partner] as T3: drop with protection {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], "
          f"p = {wilcoxon(d, alternative='greater').pvalue:.3g}")


if __name__ == "__main__":
    main()
