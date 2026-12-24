"""
Statistics for the audit. Pure numpy/scipy: no training, no data loading.

  nadeau_bengio           corrected resampled t-test (Nadeau & Bengio 2003)
  holm, benjamini_hochberg  multiple-comparison adjustment
  clopper_pearson         exact binomial interval
  disparity_test          Kulynych et al. (PoPETs 2022), Sec. 5: the target
                          model is the unit of replication
  stratified_permutation  the same question with the patient as the unit
  fpc, decomposed_fpc     shadow-model bias correction (Jalko et al.,
                          arXiv:2605.25819, Eq. 11 and Algorithm 1)
  parametric_auc          per-patient membership AUC (their Eq. 10)
"""

import numpy as np
from scipy.stats import beta, f as f_dist, norm, t as t_dist


# ---------------------------------------------------------------------------
# Comparing methods over repeated, overlapping train/test splits
# ---------------------------------------------------------------------------

def nadeau_bengio(diffs, test_train_ratio, alternative="two-sided"):
    """Corrected resampled t-test on per-split differences.

    A paired t-test divides the variance by J as if the J splits were
    independent. They share patients, so the variance term becomes
    (1/J + n_test/n_train) * s^2. NaN differences are dropped.
    """
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    J = len(d)
    if J < 2:
        return {"mean": np.nan, "t": np.nan, "p": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": J}
    mean = d.mean()
    se = np.sqrt((1.0 / J + test_train_ratio) * d.var(ddof=1))
    if se == 0:
        t = 0.0 if mean == 0 else np.sign(mean) * np.inf
    else:
        t = mean / se
    if alternative == "greater":
        p = t_dist.sf(t, J - 1)
    elif alternative == "less":
        p = t_dist.cdf(t, J - 1)
    else:
        p = 2 * t_dist.sf(abs(t), J - 1)
    h = t_dist.ppf(0.975, J - 1) * se
    return {"mean": mean, "t": t, "p": float(p), "ci_low": mean - h, "ci_high": mean + h, "n": J}


def holm(pvals):
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def benjamini_hochberg(pvals):
    """Benjamini-Hochberg adjusted p-values (controls the false discovery rate)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        running = min(running, p[i] * m / (m - k))
        adj[i] = running
    return adj


# ---------------------------------------------------------------------------
# Membership-inference uncertainty
# ---------------------------------------------------------------------------

def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided binomial interval; works elementwise. n = 0 gives (0, 1)."""
    k, n = np.broadcast_arrays(np.asarray(k, float), np.asarray(n, float))
    with np.errstate(invalid="ignore"):
        lo = np.where(k > 0, beta.ppf(alpha / 2, np.maximum(k, 1), n - k + 1), 0.0)
        hi = np.where(k < n, beta.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1)), 1.0)
    return lo, hi


def disparity_test(v, names):
    """Is vulnerability unequal across subgroups? (Kulynych et al. 2022)

    v[i, z] = attack advantage (TPR - FPR) on subgroup z for target model i.
    Two groups: one paired t-test. More: repeated-measures one-way ANOVA with
    the target model as the subject, then paired t-tests with a
    Benjamini-Hochberg correction.
    Returns (F, p_anova, rows); F and p_anova are NaN for two groups.
    """
    v = np.asarray(v, float)
    v = v[~np.isnan(v).any(1)]
    r, Z = v.shape
    F = p_anova = np.nan
    if Z > 2:
        grand = v.mean()
        ss_group = r * ((v.mean(0) - grand) ** 2).sum()
        ss_error = ((v - v.mean(0) - v.mean(1, keepdims=True) + grand) ** 2).sum()
        df1, df2 = Z - 1, (Z - 1) * (r - 1)
        F = (ss_group / df1) / (ss_error / df2)
        p_anova = float(f_dist.sf(F, df1, df2))
    rows = []
    for a in range(Z):
        for b in range(a + 1, Z):
            d = v[:, a] - v[:, b]
            se = d.std(ddof=1) / np.sqrt(r)
            t = d.mean() / se if se > 0 else 0.0
            rows.append({"comparison": f"{names[a]} - {names[b]}", "difference": d.mean(),
                         "t": t, "p": float(2 * t_dist.sf(abs(t), r - 1)), "n_models": r})
    for row, q in zip(rows, benjamini_hochberg([x["p"] for x in rows])):
        row["p_bh"] = q
    return F, p_anova, rows


def stratified_permutation(value, in_group, strata, n_perm=10_000, seed=0):
    """One-sided test that `value` is higher in the group than outside it.

    Group labels are shuffled across patients within each stratum (hospital),
    so a difference between hospitals cannot create the effect. Returns
    (observed difference in means, p).
    """
    value, in_group, strata = np.asarray(value, float), np.asarray(in_group, bool), np.asarray(strata)
    ok = ~np.isnan(value)
    value, in_group, strata = value[ok], in_group[ok], strata[ok]
    n1, n0 = in_group.sum(), (~in_group).sum()
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    total = value.sum()

    def diff(sum_in):
        return sum_in / n1 - (total - sum_in) / n0

    observed = diff(value[in_group].sum())
    rng = np.random.default_rng(seed)
    sums = np.zeros(n_perm)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        k = int(in_group[idx].sum())
        if k:
            pick = rng.random((n_perm, len(idx))).argsort(1)[:, :k]
            sums += value[idx][pick].sum(1)
    null = diff(sums)
    return float(observed), float((1 + (null >= observed - 1e-12).sum()) / (n_perm + 1))


def bootstrap_mean_ci(x, n_boot=5000, seed=0):
    """Percentile interval for a mean, resampling patients."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


# ---------------------------------------------------------------------------
# Shadow-model bias from a finite patient pool (arXiv:2605.25819)
# ---------------------------------------------------------------------------

def fpc(n_train, n_pool):
    """Finite-population factors (f_in, f_out).

    Models trained on n_train patients drawn without replacement from a pool
    of n_pool overlap, so per-patient score variances come out too small by
    about these factors, and vulnerability too large. "Simple FPC" divides
    the observed variance by the factor.
    """
    n_train, n_pool = np.asarray(n_train, float), np.asarray(n_pool, float)
    return 1 - (n_train - 1) / (n_pool - 1), 1 - n_train / (n_pool - 1)


def decomposed_fpc(var_a, var_b, f_a, f_b):
    """Algorithm 1: split the observed variance f * pop + rem using two pool
    sizes at the same training size. Returns the corrected variance pop + rem
    per patient (NaN where the decomposition is invalid) at ratio a."""
    var_a, var_b = np.asarray(var_a, float), np.asarray(var_b, float)
    pop = (var_a - var_b) / (f_a - f_b)
    rem = (f_a * var_b - f_b * var_a) / (f_a - f_b)
    V = pop + rem
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.clip(rem, 0, np.where(V > 0, V, np.nan))
        out = var_a * V / (f_a * (V - B) + B)
    return np.where(V > 0, out, np.nan)


def parametric_auc(mu_in, mu_out, var_in, var_out):
    """Per-patient membership AUC under Gaussian scores. The absolute gap is
    used because the attacker learns the direction from shadow models."""
    return norm.cdf(np.abs(mu_in - mu_out) / np.sqrt(var_in + var_out))
