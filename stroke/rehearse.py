"""
Runs the four tests of PLAN.md on invented patients.

  python -m stroke.rehearse --forecast        the forecasts, from published counts (forecasts.csv)
  python -m stroke.rehearse --tune            choose settings, on invented patients only (settings.json)
  python -m stroke.rehearse --seed 1          one full rehearsal; add --curved for a disease that no straight-line model fits
  python -m stroke.rehearse --seed 1 --broken a world where the rule is false, to see that H1 can fail
"""
import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm, t as t_dist
from sklearn.metrics import roc_auc_score

from stroke import invented as I, methods as m

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "settings.json")
PATIENTS = 14000                     # about what the test countries should hold
SIZES = {"all hospitals": 1, "8 networks": 8, "40 networks": 40}
OUTCOMES = {"good6": 1 - I.RATES["bad6"], "death14": I.RATES["death14"], "recur14": I.RATES["recur14"], "bleed14": I.RATES["bleed14"]}
LISTS = {"23 inputs": m.LONG, "8 inputs": m.SHORT}
MIN_EVENTS = 10                      # in training, on average per network, for a cell of H1
SKIP_H1, SKIP_H2 = 4, 10             # a network with fewer patients with the outcome than this is skipped
TOO_LOW, TOO_HIGH, MARGIN_LOSS = 0.02, 0.05, 0.02   # the forecast may miss by this much; too low is the dangerous side


def population(seed, curved=False, n=PATIENTS):
    X, risk = I.patients(n, seed, curved)
    risk["good6"] = -risk["bad6"]
    return X, {o: I.outcome(risk[o], r, seed)[0] for o, r in OUTCOMES.items()}, I.hospitals(n, seed)


def networks(site, parts, seed=0):
    """Hospitals dealt at random into `parts` separate networks; returns the patients of each."""
    k = np.random.default_rng([21, seed]).permutation(site.max() + 1) % parts
    return [np.flatnonzero(k[site] == j) for j in range(parts)]


def recode(site):
    return np.unique(site, return_inverse=True)[1]


def folds(y, k, g):
    f = np.empty(len(y), int)
    for v in (0, 1):
        i = g.permutation(np.flatnonzero(y == v))
        f[i] = np.arange(len(i)) % k
    return f


def corrected_t(d, ratio, alternative="greater"):
    """Nadeau-Bengio: repeated splits share patients."""
    se = np.sqrt((1 / len(d) + ratio) * d.var(ddof=1))
    h = t_dist.ppf(.975, len(d) - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, t_dist.sf(d.mean() / se, len(d) - 1)


# --- H1: exposure is known before training ------------------------------------------------------------------------------

def h1(X, Y, site, models=512, broken=False):
    rows = []
    for (lab, cols), (size, parts), o in itertools.product(LISTS.items(), SIZES.items(), OUTCOMES):
        y, nets = Y[o], networks(site, SIZES[size])
        if np.mean([y[i].sum() for i in nets]) / 2 < MIN_EVENTS:
            continue
        seen, told, hosp, rival, old, told_nets = [], [], [], [], [], []
        for j, i in enumerate(nets):
            if y[i].sum() < SKIP_H1:
                continue
            Z = m.design(X[i], cols)
            if broken:              # a careless model: 20 extra inputs nobody declared
                Z = np.column_stack([Z, np.random.default_rng(j).normal(size=(len(i), 20)).astype(np.float32)])
            e = y[i] == 1
            seen.append(m.exposure(Z, y[i], recode(site[i]), models, j)[e])
            n = e.sum() / 2
            told_nets.append(j)
            told.append(np.full(e.sum(), m.forecast(len(cols), e.mean(), n)))
            rival.append(np.full(e.sum(), m.auc_of(np.sqrt((len(cols) + 1) / (len(i) / 2)))))
            old.append(np.full(e.sum(), m.auc_of(2.47 / np.sqrt(n))))
            hosp.append(site[i][e] if parts == 1 else np.full(e.sum(), j))
        seen, told, hosp, rival, old = map(np.concatenate, (seen, told, hosp, rival, old))
        d = seen - told
        sums = np.bincount(recode(hosp), d - d.mean())           # patients of one hospital (or one network) belong together
        G = len(sums)
        se = np.sqrt((sums ** 2).sum() * G / (G - 1)) / len(d)
        p = max(t_dist.sf((d.mean() + TOO_HIGH) / se, G - 1), t_dist.cdf((d.mean() - TOO_LOW) / se, G - 1))
        rows.append({"inputs": lab, "size": size, "outcome": o, "events in training": len(d) / 2 / len(told_nets), "forecast": told.mean(), "measured": seen.mean(),
                     "difference": d.mean(), "se": se, "p": p, "miss_total_count": abs(seen.mean() - rival.mean()), "miss_old_rule": abs(seen.mean() - old.mean()), "skipped networks": parts - len(told_nets)})
    return rows


# --- H2: fewer inputs protect the rare, at no real loss --------------------------------------------------------------------

def ordinary_gain(X, y, j, repeats):
    """AUROC of ordinary logistic regression with 8 inputs minus 23, in one small network, on the folds of H2."""
    v = {lab: [] for lab in LISTS}
    for r in range(repeats):
        f = folds(y, 5, np.random.default_rng([31, j, r]))
        B = np.stack([(f != k) for k in range(5)]).astype(np.float32)
        for lab, cols in LISTS.items():
            Z = m.design(X, cols)
            W = m.logistic(Z, y, B).astype(float)
            v[lab] += [roc_auc_score(y[f == k], Z[f == k] @ W[k]) for k in range(5)]
    return np.mean(v["8 inputs"]) - np.mean(v["23 inputs"])


def h2(X, Y, site, setting, eps=3.0, parts=40, repeats=4, seeds=3, outcome="death14", lists=LISTS):
    y, gain, level, safer, plain = Y[outcome], [], [], [], []
    for j, i in enumerate(networks(site, parts)):
        K, a = len(np.unique(site[i])), {}
        if y[i].sum() < SKIP_H2:
            continue
        for lab, cols in lists.items():
            Z, v = m.design(X[i], cols), []
            for r in range(repeats):
                f = folds(y[i], 5, np.random.default_rng([31, j, r]))
                for k in range(5):
                    tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
                    v += [roc_auc_score(y[i][te], m.protected(Z, y[i], tr, te, eps, K, True, setting[lab], np.random.default_rng([j, r, k, q]), False)[0]) for q in range(seeds)]
            a[lab] = np.mean(v)
        if len(lists) == 1:
            level.append(a[lab])
            continue
        gain.append(a["8 inputs"] - a["23 inputs"])
        level.append([a["8 inputs"], a["23 inputs"]])
        e = [m.exposure(m.design(X[i], c), y[i], recode(site[i]), 256, j)[y[i] == 1].mean() for c in lists.values()]
        plain.append(ordinary_gain(X[i], y[i], j, repeats))
        safer.append(e[0] - e[1])                                # 23 inputs minus 8: how much exposure the short list saves
    if len(lists) == 1:
        return np.mean(level)
    d = np.array(gain)
    lower, no_worse, better = corrected_t(np.array(safer), 0.0), corrected_t(d + MARGIN_LOSS, 0.0), corrected_t(d, 0.0)
    o = np.array(plain)
    plain_no_worse = corrected_t(o + MARGIN_LOSS, 0.0)
    return {"exposure": lower, "accuracy": better, "ordinary": corrected_t(o, 0.0),
            "p": max(lower[3], no_worse[3], plain_no_worse[3]), "networks": len(d), "skipped": parts - len(d), "auroc": np.mean(level, 0)}


# --- H3 and H4: the whole network -----------------------------------------------------------------------------------------

def whole(X, Y, site, S, splits=50, seeds=2):
    """Same 80/20 splits for every arm. H3: death14 at eps 1, with against without encryption. H4: loss at eps 3 against ordinary training."""
    K, U, S8, g = site.max() + 1, m.design(X, m.LONG), m.design(X, m.SHORT), {}
    for o in ("death14", "good6"):
        y, out = Y[o], {k: [] for k in ("ordinary", "ordinary_8_inputs", "eps3", "eps1", "eps1_open")}
        for j in range(splits):
            f = folds(y, 5, np.random.default_rng([41, j]))
            tr, te = np.flatnonzero(f != 0), np.flatnonzero(f == 0)
            for arm, Z in (("ordinary", U), ("ordinary_8_inputs", S8)):
                w = m.logistic(Z, y, (f != 0)[None].astype(np.float32))[0].astype(float)
                out[arm].append(m.calibration(1 / (1 + np.exp(-Z[te] @ w)), y[te]))
            for arm, e, enc in (("eps3", 3.0, True), ("eps1", 1.0, True), ("eps1_open", 1.0, False)):
                q = [m.calibration(p, y[te], score) for score, p in (m.protected(U, y, tr, te, e, K, enc, S[arm], np.random.default_rng([j, s])) for s in range(seeds))]
                out[arm].append({k: np.mean([v[k] for v in q]) for k in q[0]})
        g[o] = {arm: {k: np.array([v[k] for v in rows]) for k in rows[0]} for arm, rows in out.items()}
    return g


GRID = [{"ridge": r, "scale": s} for r in (1, 3, 10, 30, 100, 300, 1000, 3000) for s in (0.3, 1.0)]
ARMS = {"eps3": (3.0, True), "eps1": (1.0, True), "eps1_open": (1.0, False)}


def tune_one(job):
    """AUROC of every setting for one arm on one invented population."""
    arm, seed = job
    X, Y, site = population(seed)
    if arm in LISTS:
        return [h2(X, Y, site, {arm: h}, repeats=1, seeds=2, lists={arm: LISTS[arm]}) for h in GRID]
    (e, enc), U, out = ARMS[arm], m.design(X, m.LONG), []
    split = {o: folds(Y[o], 5, np.random.default_rng(1)) for o in ("death14", "good6")}
    for h in GRID:
        out.append(np.mean([roc_auc_score(Y[o][f == 0], m.protected(U, Y[o], np.flatnonzero(f != 0), np.flatnonzero(f == 0), e, site.max() + 1, enc, h,
                                                                 np.random.default_rng(q), False)[0]) for o, f in split.items() for q in range(4)]))
    return out


def tune():
    """Highest AUROC on invented populations 900 to 902, separately for every arm, so no side is badly tuned."""
    jobs = [(a, s) for a in [*LISTS, *ARMS] for s in (900, 901, 902)]
    with ProcessPoolExecutor(5) as pool:
        got = dict(zip(jobs, pool.map(tune_one, jobs)))
    mean = {a: np.mean([got[(a, s)] for s in (900, 901, 902)], 0) for a in [*LISTS, *ARMS]}
    pick = {a: GRID[int(np.argmax(v))] for a, v in mean.items()}
    for a, v in mean.items():
        print(a, pick[a], "AUROC", " ".join(f"{x:.3f}" for x in v))
    with open(SETTINGS, "w") as f:
        json.dump({a: pick[a] for a in ARMS} | {"small networks": {a: pick[a] for a in LISTS},
                  "chosen_on": "invented populations 900 to 902 (stroke/invented.py)"}, f, indent=2)


class OneCore:
    """Runs the parts one after another in this process."""
    def submit(self, f, *args):
        value = f(*args)
        return type("Done", (), {"result": lambda self: value})()


def forecasts():
    """What H1 will be held to. Counts are the published rates times PATIENTS; the count step replaces them with the real ones."""
    rows = ["inputs,size,outcome,events_in_training,events_per_input,forecast"]
    for (lab, cols), (size, parts), (o, rate) in itertools.product(LISTS.items(), SIZES.items(), OUTCOMES.items()):
        n = PATIENTS * rate / 2 / parts
        if n >= MIN_EVENTS:
            rows.append(f"{len(cols)},{size},{o},{n:.0f},{n / len(cols):.1f},{m.forecast(len(cols), rate, n):.3f}")
    with open(os.path.join(HERE, "forecasts.csv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--forecast", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--curved", action="store_true")
    ap.add_argument("--broken", action="store_true")
    ap.add_argument("--one-core", action="store_true", help="slower, but leaves the computer free")
    a = ap.parse_args()
    if a.tune:
        return tune()
    if a.forecast:
        return forecasts()
    from audit.stats import holm
    S, t0 = json.load(open(SETTINGS)), time.time()
    X, Y, site = population(a.seed, a.curved)
    print(f"population {a.seed}{' curved' if a.curved else ''}: {len(X)} patients, {site.max() + 1} hospitals, " + ", ".join(f"{o} {y.sum()}" for o, y in Y.items()))
    pool = OneCore() if a.one_core else ProcessPoolExecutor(3)
    jobs = [pool.submit(h1, X, Y, site, 512, a.broken)] + ([] if a.broken else [pool.submit(h2, X, Y, site, S["small networks"]), pool.submit(whole, X, Y, site, S)])
    cells = jobs[0].result()
    for r in cells:
        print("H1", " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()))
    err = [np.mean([abs(r["difference"]) for r in cells]), np.mean([r["miss_total_count"] for r in cells]), np.mean([r["miss_old_rule"] for r in cells])]
    print("H1 networks skipped:", sum(r["skipped networks"] for r in cells))
    print(f"H1 average miss: forecast {err[0]:.3f}, counting all patients instead {err[1]:.3f}, old rule 2.47/sqrt(n) {err[2]:.3f}; {len(cells)} cells, measured minus forecast from {min(r['difference'] for r in cells):+.3f} to {max(r['difference'] for r in cells):+.3f}")
    p = {"H1": max(r["p"] for r in cells)}
    if a.broken:
        return print("H1 in a broken world: p =", round(p["H1"], 4))
    q, g = jobs[1].result(), jobs[2].result()
    whole8 = g["death14"]["ordinary_8_inputs"]["auroc"] - g["death14"]["ordinary"]["auroc"]
    p["H2"] = max(q["p"], corrected_t(whole8 + MARGIN_LOSS, .25)[3])
    print("H2 with 8 inputs instead of 23: exposure lower by {:.3f} [{:.3f}, {:.3f}]".format(*q["exposure"]) + ", accuracy {:+.3f} [{:+.3f}, {:+.3f}]".format(*q["accuracy"]) +
          f"; {q['networks']} networks, {q['skipped']} skipped, AUROC {q['auroc'][0]:.3f} and {q['auroc'][1]:.3f}; better, not only as good: p {q['accuracy'][3]:.4f}")
    print("H2 ordinary model, 8 minus 23 inputs: small networks {:+.3f} [{:+.3f}, {:+.3f}]".format(*q["ordinary"]) + ", whole network {:+.3f} [{:+.3f}, {:+.3f}]".format(*corrected_t(whole8, .25)))
    d = corrected_t(g["death14"]["eps1"]["auroc"] - g["death14"]["eps1_open"]["auroc"], .25)
    p["H3"] = d[3]
    print(f"H3 encryption adds {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    p["H4"] = 0
    for o in g:
        d = corrected_t(MARGIN_LOSS - (g[o]["ordinary"]["auroc"] - g[o]["eps3"]["auroc"]), .25)
        p["H4"] = max(p["H4"], d[3])
        print(f"H4 loss {o} {MARGIN_LOSS - d[0]:+.3f} [{MARGIN_LOSS - d[2]:+.3f}, {MARGIN_LOSS - d[1]:+.3f}]")
        for arm in g[o]:
            print("CAL", o, arm, " ".join(f"{k} {np.median(v):.3f}" for k, v in g[o][arm].items()))
    adj = holm(list(p.values()))
    print("TESTS " + "  ".join(f"{k} p {v:.4f} adj {h:.4f} {'holds' if h < .05 else 'fails'}" for (k, v), h in zip(p.items(), adj)), f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
