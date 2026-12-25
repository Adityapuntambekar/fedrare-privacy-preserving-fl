"""
Trains the target and shadow models and saves every patient's membership score.

Design. In each model, every hospital trains on a random half of its patients,
drawn without replacement and independently of the other models, so each
patient is a member in about half of the models. The first half of the models
are the attacker's shadow models, the second half the attacked targets
(audit/analyse.py). Rounds are fixed in advance rather than early-stopped,
because stopping on validation patients would be one more release of patient
data.

Arms:
  fedavg    FedRare's protocol, 2 rounds: the median early-stopped round in
            results/attacks/early_stopping.csv, so what would be deployed
            (logistic regression learns more slowly: its rounds were chosen on
            invented patients, see dp_settings.json)
  fedavg12  the full 12-round budget, i.e. without early stopping
  dp        DP training, (eps, delta) as faced by a PARTICIPATING hospital
  dp_open   the same guarantee WITHOUT encryption: every hospital must hide from
            the server by itself, so the model carries sqrt(K-1) times more noise
  dp_inf    the same algorithm without noise: separates the effect of noise
            from that of clipping and full-batch steps
  null      untrained models. True leakage is zero, so anything the analysis
            finds here is bias (the null-model check of Kulynych et al. 2022)

Examples:
  python -m audit.run_audit --cohort pbc --arm fedavg
  python -m audit.run_audit --cohort pbc --arm dp --eps 8
The same with a simpler model, logistic regression:
  python -m audit.run_audit --cohort pbc --arm dp --eps 3 --arch logreg
Pool-size runs for the bias correction (same training size, two pool sizes):
  python -m audit.run_audit --cohort pbc --arm fedavg --fit-frac 0.25 --pool-frac 1
  python -m audit.run_audit --cohort pbc --arm fedavg --fit-frac 0.25 --pool-frac 0.5

--threads limits CPU use so another job can keep running.
Output: results/audit/scores/<tag>.npz
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from audit import cohorts, dp, engine

OUT = os.path.join(cohorts.ROOT, "results", "audit")
SETTINGS = os.path.join(cohorts.ROOT, "audit", "dp_settings.json")
ARMS = ["fedavg", "fedavg12", "dp", "dp_open", "dp_inf", "null"]
NOISY = ("dp", "dp_open")
ROUNDS = {"fedavg": 2, "fedavg12": 12}


def dp_settings(arch="mlp"):
    """Chosen on invented patients, separately for the network and for logistic regression."""
    if not os.path.exists(SETTINGS):
        raise FileNotFoundError("audit/dp_settings.json is missing. Choose the DP hyperparameters on "
                                "synthetic patients first: python -m audit.utility --tune")
    with open(SETTINGS) as f:
        s = json.load(f)
    return s if arch == "mlp" else s[arch]


def tag(cohort, arm, eps=None, arch="mlp", fit_frac=0.5, pool_frac=1.0):
    t = f"{cohort}_{arm}"
    if arm in NOISY:
        t += f"_eps{eps:g}"
    if arch != "mlp":
        t += f"_{arch}"
    if (fit_frac, pool_frac) != (0.5, 1.0):
        t += f"_fit{fit_frac:g}_pool{pool_frac:g}"
    return t


def train(arm, X, y, fits, sizes, gen, init_gen, K, eps=None, site=None, shared_init=False, arch="mlp", watch=None):
    """One batch of models for any arm. Returns (params, scores, info)."""
    if arm in ROUNDS:
        rounds = ROUNDS[arm] if arch == "mlp" else dp_settings(arch)["fedavg_rounds"]
        p, s = engine.train_fedavg(X, y, fits, sizes, gen, init_gen, rounds=rounds,
                                   shared_init=shared_init, site=site, watch=watch)
        return p, s, {"rounds": rounds}
    if arm == "null":
        p = engine.init_params(fits[0].shape[0], sizes, init_gen, shared_init)
        return p, {"final": engine.margin(engine.logits_all(p, X), y)}, {}
    h = dp_settings(arch)
    if arm == "dp_open":
        h = h["without_encryption"]
        z = dp.noise_multiplier(eps, h["steps"], K, view="server_no_he")
    else:
        z = 0.0 if arm == "dp_inf" else dp.noise_multiplier(eps, h["steps"], K)
    p, s = engine.train_dp(X, y, fits, sizes, gen, init_gen, h["steps"], h["lr"], h["C"], z,
                           shared_init=shared_init, site=site, watch=watch)
    return p, s, {**{k: h[k] for k in ("steps", "lr", "C")}, "z": z}


def draw_members(cohort, M, fit_frac, pool_frac, seed, gen):
    """(fits, pool): per hospital an (M, n_fit) index tensor, and which patients
    can be drawn at all. The pool is fixed across models."""
    rng = np.random.default_rng(seed)
    fits, pool, sizes = [], np.zeros(len(cohort.y), bool), []
    for k in range(cohort.K):
        idx = cohort.members(k)
        n_fit, n_pool = round(fit_frac * len(idx)), round(pool_frac * len(idx))
        if not 1 < n_fit < n_pool:
            raise ValueError(f"{cohort.site_names[k]}: cannot draw {n_fit} members from a pool of {n_pool}")
        chosen = torch.as_tensor(np.sort(rng.choice(idx, n_pool, replace=False)))
        pool[chosen.numpy()] = True
        fits.append(chosen[torch.rand(M, n_pool, generator=gen).argsort(1)[:, :n_fit]])
        sizes.append((n_fit, n_pool))
    return fits, pool, sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=["pbc", "pbc-trial", "heart", "synthetic"])
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--eps", type=float)
    ap.add_argument("--arch", default="mlp", choices=list(engine.ARCHS))
    ap.add_argument("--models", type=int, default=2048, help="shadow + target models")
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--pool-frac", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=64, help="models trained together; lower it if memory is short")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch's default)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if (a.arm in NOISY) != (a.eps is not None):
        ap.error("--eps is required for --arm dp and dp_open, and only allowed there")
    if a.threads:
        torch.set_num_threads(a.threads)

    c = cohorts.load(a.cohort)
    X, y, site = torch.as_tensor(c.X), torch.as_tensor(c.y).long(), torch.as_tensor(c.site).long()
    sizes = engine.layer_sizes(a.arch, X.shape[1], len(c.classes))
    scores, member, info, t0 = {}, [], {}, time.time()
    done = 0
    while done < a.models:
        M = min(a.chunk, a.models - done)
        gen = torch.Generator().manual_seed(a.seed * 1_000_003 + done + 1)
        # same starting weights in every chunk: participants know the broadcast initial model.
        # The null arm needs different ones, or its scores would not vary at all.
        shared = a.arm != "null"
        init_gen = torch.Generator().manual_seed(a.seed if shared else a.seed * 1_000_003 + done + 1)
        fits, pool, n_sizes = draw_members(c, M, a.fit_frac, a.pool_frac, a.seed, gen)
        _, s, info = train(a.arm, X, y, fits, sizes, gen, init_gen, c.K, a.eps, site, shared, a.arch)
        A = torch.zeros(M, len(y), dtype=torch.bool)
        for f in fits:
            A.scatter_(1, f, True)
        member.append(A.numpy())
        for k, v in s.items():
            scores.setdefault(k, []).append(v.numpy().astype(np.float32))
        done += M
        print(f"[run_audit] {done}/{a.models} models, {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)
    name = tag(a.cohort, a.arm, a.eps, a.arch, a.fit_frac, a.pool_frac)
    meta = {**vars(a), **info, "hospital_fit_and_pool_sizes": n_sizes}
    np.savez_compressed(os.path.join(OUT, "scores", name + ".npz"), member=np.concatenate(member), pool=pool,
                        meta=json.dumps(meta), **{f"score_{k}": np.concatenate(v) for k, v in scores.items()})
    print(f"[run_audit] wrote {name}.npz: {json.dumps(meta)}")


if __name__ == "__main__":
    main()
