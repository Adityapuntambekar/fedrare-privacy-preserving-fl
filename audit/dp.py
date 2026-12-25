"""
Exact privacy accounting for FedRare's DP training, per observer.

Mechanism. In every step each hospital h sends the encrypted sum of its
patients' clipped gradients (norm <= C) plus Gaussian noise with standard
deviation z*C/sqrt(K). The homomorphic sum over the K hospitals therefore
carries noise z*C. Batches are full, so there is no subsampling and no
amplification may be claimed.

Accounting. Each step is a Gaussian mechanism. T adaptive steps compose
exactly to a mu-GDP mechanism with
    mu = sqrt(T) * (sensitivity / C) / (z * share)
(Dong, Roth & Su 2022), and mu converts to (epsilon, delta) without slack:
    delta(eps) = Phi(-eps/mu + mu/2) - exp(eps) * Phi(-eps/mu - mu/2)

Who sees how much noise (`share` = the part of z*C the observer cannot remove):
    outsider      sees released models only                      1
    participant   a hospital, which knows its own noise          sqrt((K-1)/K)
    coalition     m hospitals pooling what they know             sqrt((K-m)/K)
    server_no_he  the server if updates were NOT encrypted:
                  it sees one hospital's noisy sum by itself     sqrt(1/K)
With encryption (and the split key of locks/split_key.py) the server sees
ciphertexts only. Comparing `server_no_he` with `participant` shows what
encryption buys: to give the same epsilon without it, the model must carry
sqrt(K-1) times more noise. The arm `dp_open` in run_audit.py measures the cost.

Adjacency, always at patient level (one patient = one record):
    zero_out     the patient's record is replaced by "no contribution";
                 sensitivity C. Hospital sizes are public in FedRare.
    replace_one  the patient is swapped for another; sensitivity 2C.
Every epsilon in FedRare is zero_out unless stated. The same noise gives a larger
number under replace_one: 3.0 becomes 6.9 with the settings in dp_settings.json.

Everything here covers the gradients only. The rest of the pipeline must not
touch private data either: audit/cohorts.py uses public constants for scaling
and imputation, the number of steps is fixed in advance, and hyperparameters
are chosen on synthetic patients (audit/utility.py --tune).

Print the table for the paper:  python -m audit.dp --steps 50
"""

import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

DELTA = 1e-4                      # well below 1/418 and 1/740
SENSITIVITY = {"zero_out": 1.0, "replace_one": 2.0}   # in units of C


def delta_of_eps(mu, eps):
    return float(norm.cdf(-eps / mu + mu / 2) - np.exp(eps + norm.logcdf(-eps / mu - mu / 2)))


def eps_of_mu(mu, delta=DELTA):
    if mu <= 0 or delta_of_eps(mu, 0.0) <= delta:
        return 0.0
    hi = 1.0
    while delta_of_eps(mu, hi) > delta:
        hi *= 2
    return float(brentq(lambda e: delta_of_eps(mu, e) - delta, 0.0, hi, xtol=1e-10))


def mu_of_eps(eps, delta=DELTA):
    """Largest mu whose guarantee is still (eps, delta)."""
    hi = 1.0
    while eps_of_mu(hi, delta) < eps:
        hi *= 2
    return float(brentq(lambda m: eps_of_mu(m, delta) - eps, 1e-6, hi, xtol=1e-10))


def noise_share(view, K, m=1):
    if view == "outsider":
        return 1.0
    if view == "participant":
        return float(np.sqrt((K - 1) / K))
    if view == "coalition":
        if not 0 <= m < K:
            raise ValueError("a coalition must leave at least one hospital outside it")
        return float(np.sqrt((K - m) / K))
    if view == "server_no_he":
        return float(np.sqrt(1 / K))
    raise ValueError(f"unknown view {view!r}")


def mu_total(z, steps, K, view="participant", adjacency="zero_out", m=1):
    return float(np.sqrt(steps) * SENSITIVITY[adjacency] / (z * noise_share(view, K, m)))


def noise_multiplier(eps, steps, K, delta=DELTA, view="participant", adjacency="zero_out"):
    """z such that `view` gets exactly (eps, delta). The paper calibrates to the
    participating hospital, the strongest single observer under encryption."""
    return float(np.sqrt(steps) * SENSITIVITY[adjacency] / (mu_of_eps(eps, delta) * noise_share(view, K)))


def auc_bound(mu):
    """No membership test can beat this AUC against a mu-GDP mechanism."""
    return float(norm.cdf(mu / np.sqrt(2)))


def table(eps_grid, steps, K, delta=DELTA):
    rows = []
    for eps in eps_grid:
        z = noise_multiplier(eps, steps, K, delta)
        row = {"target_eps_participant": eps, "z": z}
        views = [("outsider", 1), ("participant", 1), ("server_no_he", 1)]
        views += [("coalition", m) for m in range(2, K)]
        for view, m in views:
            name = f"coalition_{m}" if view == "coalition" else view
            row[f"eps_{name}"] = eps_of_mu(mu_total(z, steps, K, view, "zero_out", m), delta)
        row["eps_participant_replace_one"] = eps_of_mu(
            mu_total(z, steps, K, "participant", "replace_one"), delta)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--hospitals", type=int, default=4)
    ap.add_argument("--delta", type=float, default=DELTA)
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 8])
    a = ap.parse_args()
    for row in table(a.eps, a.steps, a.hospitals, a.delta):
        print("  ".join(f"{k}={v:.3f}" for k, v in row.items()))


if __name__ == "__main__":
    main()
