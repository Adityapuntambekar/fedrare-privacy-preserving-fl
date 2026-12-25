"""
What does protection cost, and which outcome pays?

Trains every arm on the same repeated 80/20 splits (stratified by outcome
within each hospital, as in experiments/evaluate.py) and scores one-vs-rest
AUROC and average precision for each outcome on the pooled held-out patients.
Each split is averaged over several training seeds, so DP noise is not
mistaken for a difference between splits.

Why ranking metrics and not F1 or accuracy: only 25 of 418 patients had a
transplant, about 5 per test set, and the existing models almost never predict
that class. An F1 near zero without privacy cannot show what privacy costs.

  python -m audit.utility --tune           # once, on SYNTHETIC patients only
  python -m audit.utility --cohort pbc
  python -m audit.utility --cohort pbc --arch logreg     # a simpler model, reported beside the main tests
Outputs: audit/dp_settings.json (tune);
         results/audit/utility_<cohort>{,_logreg}{,_summary}.csv
"""

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from audit import cohorts, dp, engine, stats
from audit.run_audit import OUT, SETTINGS, train

TEST_SIZE = 0.2
RATIO = TEST_SIZE / (1 - TEST_SIZE)          # n_test / n_train for the corrected test
TUNE_EPS = 3.0
ROUND_GRID = [2, 4, 8, 12, 20, 30, 50]        # plain federated training of the simpler model
GRID = {"steps": [20, 50, 100, 200], "lr": [0.3, 1.0, 3.0], "C": [0.5, 1.0, 2.0]}
PRACTICE = ["synthetic-1", "synthetic-2", "synthetic-3"]     # three invented cohorts, so no single one decides


def make_splits(c, J, seed0=1000):
    """Per hospital: (J, n_fit) and (J, n_test) index arrays."""
    fits, tests = [], []
    for k in range(c.K):
        idx = c.members(k)
        pairs = []
        for j in range(J):
            try:
                pairs.append(train_test_split(idx, test_size=TEST_SIZE, random_state=seed0 + j, stratify=c.y[idx]))
            except ValueError:  # an outcome too rare to stratify at this hospital
                pairs.append(train_test_split(idx, test_size=TEST_SIZE, random_state=seed0 + j))
        fits.append(np.stack([p[0] for p in pairs]))
        tests.append(np.stack([p[1] for p in pairs]))
    return fits, tests


def predict(c, fits, seeds, seed, chunk, train_fn, arch="mlp"):
    """Probabilities (J, seeds, patients, classes). train_fn(X, y, fits, sizes, gen, init_gen) -> params."""
    X, y = torch.as_tensor(c.X), torch.as_tensor(c.y).long()
    sizes = engine.layer_sizes(arch, X.shape[1], len(c.classes))
    J = fits[0].shape[0]
    rep = [torch.as_tensor(np.repeat(f, seeds, axis=0)) for f in fits]
    out = []
    for s in range(0, J * seeds, chunk):
        gen = torch.Generator().manual_seed(seed * 1_000_003 + s + 1)
        init_gen = torch.Generator().manual_seed(seed * 1_000_003 + s + 500_000)
        p = train_fn(X, y, [f[s:s + chunk] for f in rep], sizes, gen, init_gen)
        out.append(torch.softmax(engine.logits_all(p, X), 2).numpy())
    return np.concatenate(out).reshape(J, seeds, len(y), -1)


def arm_probs(c, arm, eps, fits, seeds, seed=0, chunk=64, settings=None, arch="mlp"):
    def fn(X, y, f, sizes, gen, init_gen):
        if settings is not None:  # tuning
            z = dp.noise_multiplier(eps, settings["steps"], c.K,
                                    view="server_no_he" if arm == "dp_open" else "participant")
            return engine.train_dp(X, y, f, sizes, gen, init_gen, settings["steps"], settings["lr"],
                                   settings["C"], z)[0]
        return train(arm, X, y, f, sizes, gen, init_gen, c.K, eps, arch=arch)[0]
    return predict(c, fits, seeds, seed, chunk, fn, arch)


def score(c, probs, tests):
    """Per split and outcome: AUROC and average precision, averaged over seeds."""
    test = np.concatenate(tests, axis=1)
    rows = []
    for j in range(probs.shape[0]):
        y = c.y[test[j]]
        for z, name in enumerate(c.classes):
            t = y == z
            if t.all() or not t.any():
                continue
            pr = probs[j][:, test[j], z]
            rows.append({"split": j, "outcome": name, "n_positive": int(t.sum()),
                         "auroc": np.mean([roc_auc_score(t, q) for q in pr]),
                         "avg_precision": np.mean([average_precision_score(t, q) for q in pr])})
    return pd.DataFrame(rows)


def tune(splits, seeds, chunk, arch="mlp"):
    """Each arm gets its own best settings, so neither is favoured."""
    data = [(c, *make_splits(c, splits)) for c in map(cohorts.load, PRACTICE)]
    if arch != "mlp":                            # added to the network's settings, which stay as they are
        best, grid = tune_arm(data, "dp", seeds, chunk, arch)
        rounds = tune_rounds(data, seeds, chunk, arch)
        with open(SETTINGS) as f:
            s = json.load(f)
        s[arch] = {k: best[k] for k in ("steps", "lr", "C")} | {
            "fedavg_rounds": max(rounds, key=lambda r: r["macro_auroc"])["rounds"], "round_grid": rounds, "grid": grid}
        with open(SETTINGS, "w") as f:
            json.dump(s, f, indent=2)
        print(f"[tune] added {arch} to {SETTINGS}: {best}")
        return
    best, grids = {}, {}
    for arm in ("dp", "dp_open"):
        best[arm], grids[arm] = tune_arm(data, arm, seeds, chunk)
    keep = ("steps", "lr", "C")
    with open(SETTINGS, "w") as f:
        json.dump({k: best["dp"][k] for k in keep} |
                  {"without_encryption": {k: best["dp_open"][k] for k in keep},
                   "chosen_on": "invented patients (audit/practice.py): " + ", ".join(PRACTICE), "eps_when_tuning": TUNE_EPS,
                   "rule": "highest macro one-vs-rest AUROC, separately for each arm", "grid": grids}, f, indent=2)
    print(f"[tune] wrote {SETTINGS}: {best}")


def tune_arm(data, arm, seeds, chunk, arch="mlp"):
    res = []
    for steps, lr, C in itertools.product(*GRID.values()):
        s = {"steps": steps, "lr": lr, "C": C}
        auc = np.mean([score(c, arm_probs(c, arm, TUNE_EPS, fits, seeds, chunk=chunk, settings=s, arch=arch), tests)
                      .groupby("outcome").auroc.mean().mean() for c, fits, tests in data])
        res.append({**s, "macro_auroc": round(float(auc), 4)})
        print(f"[tune] {arm} {res[-1]}", flush=True)
    return max(res, key=lambda r: r["macro_auroc"]), res


def tune_rounds(data, seeds, chunk, arch):
    res = []
    for n in ROUND_GRID:
        def fn(X, y, f, sizes, gen, init_gen, n=n):
            return engine.train_fedavg(X, y, f, sizes, gen, init_gen, rounds=n)[0]
        auc = np.mean([score(c, predict(c, fits, seeds, 0, chunk, fn, arch), tests).groupby("outcome").auroc.mean().mean()
                       for c, fits, tests in data])
        res.append({"rounds": n, "macro_auroc": round(float(auc), 4)})
        print(f"[tune] fedavg {res[-1]}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=["pbc", "pbc-trial", "heart", "synthetic"])
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "logreg"])
    ap.add_argument("--splits", type=int)
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 8])
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.tune:
        return tune(a.splits or 10, a.seeds or 3, a.chunk, a.arch)
    if not a.cohort:
        ap.error("give --cohort or --tune")

    c = cohorts.load(a.cohort)
    fits, tests = make_splits(c, a.splits or 100)
    parts = []
    arms = [("fedavg", None), ("dp_inf", None)] + [(k, e) for k in ("dp", "dp_open") for e in a.eps]
    if a.arch != "mlp":
        arms = [("fedavg", None), ("dp", TUNE_EPS)]
    out_name = f"utility_{c.name}" + ("" if a.arch == "mlp" else f"_{a.arch}")
    for arm, eps in arms:
        d = score(c, arm_probs(c, arm, eps, fits, a.seeds or 5, chunk=a.chunk, arch=a.arch), tests)
        parts.append(d.assign(arm=arm if eps is None else f"{arm}_eps{eps:g}"))
        print(f"[utility] {parts[-1].arm.iloc[0]}: " +
              ", ".join(f"{o}={v:.3f}" for o, v in d.groupby("outcome").auroc.mean().items()), flush=True)
    r = pd.concat(parts, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(os.path.join(OUT, out_name + ".csv"), index=False)

    rows = []
    for metric in ["auroc", "avg_precision"]:
        w = r.pivot(index="split", columns=["arm", "outcome"], values=metric)
        for arm in r.arm.unique():
            for o in c.classes:
                if (arm, o) not in w or ("fedavg", o) not in w:
                    continue
                cost = stats.nadeau_bengio(w[("fedavg", o)] - w[(arm, o)], RATIO)
                rows.append({"metric": metric, "arm": arm, "outcome": o, "mean": w[(arm, o)].mean(),
                             "cost_vs_fedavg": cost["mean"], "cost_ci_low": cost["ci_low"],
                             "cost_ci_high": cost["ci_high"], "p": cost["p"],
                             # AUROC has a floor of 0.5, so an outcome that starts lower can lose less
                             "share_of_signal_lost": cost["mean"] / (w[("fedavg", o)].mean() - 0.5)
                             if metric == "auroc" else np.nan})
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, out_name + "_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))
    network = os.path.join(OUT, f"utility_{c.name}.csv")
    if a.arch != "mlp" and os.path.exists(network):
        n = pd.read_csv(network)
        for arm in r.arm.unique():
            for o in c.classes:
                x, y = (d[(d.arm == arm) & (d.outcome == o)].set_index("split").auroc for d in (r, n))
                t = stats.nadeau_bengio(x - y, RATIO)
                print(f"[utility] {arm}, {o}: {a.arch} - network = {t['mean']:+.3f} "
                      f"[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}], p = {t['p']:.3g}")


if __name__ == "__main__":
    main()
