"""
Who is exposed? Per-patient and per-group membership risk from run_audit.py.

Attack: LiRA (Carlini et al. 2022) in the calibrated form of arXiv:2605.25819,
Sec. 4.2. From the shadow models, each patient gets the mean and variance of
their score when they were in training (IN) and when they were not (OUT). A
target model's score is standardised by the patient's OUT distribution and
signed by the direction of the gap, so one threshold gives every patient the
same false-positive rate.

Bias correction. All models draw from the same few hundred patients, which
shrinks score variances and inflates vulnerability. Every quantity is
reported twice: `raw`, and `fpc` with variances divided by the
finite-population factor (their "simple" correction). The paper quotes `fpc`.
With --decompose, their two-pool-size correction is added as a sensitivity
check, because the simple one can under-correct when half the pool is used.

Per patient: parametric AUC; TPR at 10% and 1% FPR over the target models,
where the patient was a member, with exact Clopper-Pearson intervals. Given
the cohort, target models are independent draws, so these are binomial counts.
Per group (outcome, hospital): mean over patients with a patient bootstrap;
the disparity test of Kulynych et al. (2022) over target models; and a
permutation test over patients within hospitals. The first asks whether the
gap is real for these patients, the second whether it goes beyond which
patients happened to be in the group.

  python -m audit.analyse pbc_fedavg pbc_dp_eps8 pbc_null
  python -m audit.analyse --decompose pbc_fedavg_fit0.25_pool1 pbc_fedavg_fit0.25_pool0.5
Outputs: results/audit/{patients,groups,disparity}_<tag>.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from audit import cohorts, dp, stats
from audit.run_audit import OUT

FPRS = [0.10, 0.01]


def load_scores(name):
    with np.load(os.path.join(OUT, "scores", name + ".npz")) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def in_out_stats(S, A):
    """Mean and variance (ddof 1) of each patient's score, IN and OUT."""
    S = S.astype(np.float64)
    out = []
    for mask in (A, ~A):
        n = mask.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(mask, S, 0).sum(0) / n
            var = np.where(mask, (S - mu) ** 2, 0).sum(0) / (n - 1)
        out += [np.where(n > 1, mu, np.nan), np.where(n > 1, var, np.nan)]
    return out  # mu_in, var_in, mu_out, var_out


def factors(d, cohort):
    """Per-patient finite-population factors, from their hospital's draw."""
    s = np.array(d["meta"]["hospital_fit_and_pool_sizes"], float)
    f_in, f_out = stats.fpc(s[:, 0], s[:, 1])
    return f_in[cohort.site], f_out[cohort.site]


def analyse_view(d, view, cohort):
    S, A, pool = d[f"score_{view}"], d["member"], d["pool"]
    half = len(S) // 2
    mu_in, v_in, mu_out, v_out = in_out_stats(S[:half], A[:half])
    T, B = S[half:].astype(np.float64), A[half:]
    sign = np.where(mu_in >= mu_out, 1.0, -1.0)
    n_in = B.sum(0)
    pat = pd.DataFrame({"pid": cohort.pid, "site": np.array(cohort.site_names)[cohort.site],
                        "outcome": np.array(cohort.classes)[cohort.y], "view": view,
                        "n_member_models": n_in})
    adv = {}
    f_in, f_out = factors(d, cohort)
    for corr, (fi, fo) in {"raw": (1.0, 1.0), "fpc": (f_in, f_out)}.items():
        pat[f"auc_{corr}"] = stats.parametric_auc(mu_in, mu_out, v_in / fi, v_out / fo)
        # rescale each score around its own mean (their Eq. 13), then standardise by OUT
        sd_out = np.sqrt(v_out / fo)
        centre = np.where(B, mu_in, mu_out)
        z = sign * (centre + (T - centre) / np.sqrt(np.where(B, fi, fo)) - mu_out) / sd_out
        for a in FPRS:
            hit = z > norm.isf(a)
            k = (hit & B).sum(0)
            lo, hi = stats.clopper_pearson(k, n_in)
            col = f"tpr{round(a * 100)}_{corr}"
            pat[col], pat[col + "_low"], pat[col + "_high"] = k / np.maximum(n_in, 1), lo, hi
            pat[f"fpr{round(a * 100)}_{corr}"] = (hit & ~B).sum(0) / np.maximum((~B).sum(0), 1)
            if a == FPRS[0]:
                adv[corr] = hit
    pat.loc[~pool, [c for c in pat.columns if c.startswith(("auc", "tpr", "fpr"))]] = np.nan
    return pat, adv, B


def group_advantage(hit, B, cohort, pool, groups):
    """v[i, z] = TPR - FPR on group z for target model i."""
    v = []
    for g in groups:
        m = g & pool
        with np.errstate(invalid="ignore", divide="ignore"):
            v.append((hit & B)[:, m].sum(1) / B[:, m].sum(1) - (hit & ~B)[:, m].sum(1) / (~B)[:, m].sum(1))
    return np.column_stack(v)


def analyse(name):
    d = load_scores(name)
    cohort = cohorts.load(d["meta"]["cohort"])
    pats, groups, disp = [], [], []
    bound = np.nan
    if d["meta"]["arm"] in ("dp", "dp_open"):  # IN and OUT models differ by swapping one patient
        bound = dp.auc_bound(dp.mu_total(d["meta"]["z"], d["meta"]["steps"], cohort.K,
                                         "outsider", "replace_one"))
    for view in [k[6:] for k in d if k.startswith("score_")]:
        pat, adv, B = analyse_view(d, view, cohort)
        pats.append(pat)
        for by, names in [("outcome", cohort.classes), ("site", cohort.site_names)]:
            masks = [(pat[by] == g).to_numpy() for g in names]
            for g, m in [("all", np.ones(len(pat), bool))] * (by == "outcome") + list(zip(names, masks)):
                q = pat[m]
                row = {"view": view, "by": by, "group": g, "patients": int(q.auc_raw.notna().sum()),
                       "dp_auc_bound": bound}
                for c in ["auc_fpc", "auc_raw", "tpr10_fpc", "fpr10_fpc", "tpr1_fpc", "fpr1_fpc"]:
                    row[c] = q[c].mean()
                    row[c + "_low"], row[c + "_high"] = stats.bootstrap_mean_ci(q[c])
                # patients whose own interval (Bonferroni over the cohort) lies above both the
                # nominal false-positive rate and the one they actually had
                ok = q.tpr10_fpc.notna()
                lo, _ = stats.clopper_pearson((q.tpr10_fpc * q.n_member_models).round()[ok],
                                              q.n_member_models[ok], alpha=0.05 / len(pat))
                row["patients_individually_exposed"] = int((lo > np.maximum(FPRS[0], q.fpr10_fpc[ok])).sum())
                groups.append(row)
            for corr in ("raw", "fpc"):
                v = group_advantage(adv[corr], B, cohort, d["pool"], masks)
                F, p, rows = stats.disparity_test(v, names)
                for r in rows:
                    disp.append({"view": view, "by": by, "correction": corr, "anova_F": F, "anova_p": p, **r})
        if cohort.rare is not None:
            for corr in ("raw", "fpc"):
                diff, p = stats.stratified_permutation(pat[f"auc_{corr}"], cohort.y == cohort.rare, cohort.site)
                disp.append({"view": view, "by": "outcome", "correction": corr, "difference": diff, "p": p,
                             "comparison": f"{cohort.classes[cohort.rare]} - others (patients permuted within hospital)"})
    for key, rows in [("patients", pd.concat(pats)), ("groups", pd.DataFrame(groups)), ("disparity", pd.DataFrame(disp))]:
        rows.to_csv(os.path.join(OUT, f"{key}_{name}.csv"), index=False)
    print(f"\n== {name}")
    print(pd.DataFrame(groups)[["view", "by", "group", "patients", "auc_raw", "auc_fpc", "auc_fpc_low",
                                "auc_fpc_high", "tpr10_fpc", "fpr10_fpc", "patients_individually_exposed"]]
          .round(3).to_string(index=False))


def decompose(name_a, name_b):
    """Sensitivity check: variance decomposition from two pool sizes."""
    a, b = load_scores(name_a), load_scores(name_b)
    cohort = cohorts.load(a["meta"]["cohort"])
    fit_a, fit_b = (np.array(d["meta"]["hospital_fit_and_pool_sizes"])[:, 0] for d in (a, b))
    if not np.array_equal(fit_a, fit_b):
        raise ValueError("both runs must train on the same number of patients")
    if a["meta"]["pool_frac"] == b["meta"]["pool_frac"]:
        raise ValueError("the runs must differ in pool size")
    ok = a["pool"] & b["pool"]
    rows = []
    for view in [k[6:] for k in a if k.startswith("score_")]:
        mi, vi, mo, vo = in_out_stats(a[f"score_{view}"], a["member"])
        _, wi, _, wo = in_out_stats(b[f"score_{view}"], b["member"])
        (fai, fao), (fbi, fbo) = factors(a, cohort), factors(b, cohort)
        est = {"raw": (vi, vo), "simple_fpc": (vi / fai, vo / fao),
               "decomposed_fpc": (stats.decomposed_fpc(vi, wi, fai, fbi), stats.decomposed_fpc(vo, wo, fao, fbo))}
        for corr, (x, z) in est.items():
            auc = np.where(ok, stats.parametric_auc(mi, mo, x, z), np.nan)
            for g, m in [("all", ok)] + [(n, ok & (cohort.y == i)) for i, n in enumerate(cohort.classes)]:
                rows.append({"view": view, "correction": corr, "group": g, "patients": int(np.isfinite(auc[m]).sum()),
                             "auc": np.nanmean(auc[m])})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f"fpc_sensitivity_{cohort.name}.csv"), index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--decompose", action="store_true")
    args = ap.parse_args()
    if args.decompose:
        if len(args.names) != 2:
            ap.error("--decompose needs exactly two runs")
        decompose(*args.names)
    else:
        for n in args.names:
            analyse(n)
