"""
Everything the stroke plan measures (PLAN.md). Used on invented patients until the plan is merged.

  forecast        exposure expected from counts alone, before any training
  exposure        measured exposure: LiRA on fully trained logistic regression
  protected       one encrypted summary per hospital, plus a second one that calibrates
  calibration     how well predicted risks match what happened
"""
import os
import sys

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audit import dp, stats  # noqa: E402  (read only: nothing in audit/ is changed)

DELTA = 1e-5            # below 1 / 19,435
RIDGE = 1.0             # ordinary logistic regression, fixed
CALIBRATION_SHARE = 0.1  # part of the privacy budget (of mu squared) spent on calibration
BINS = 40
# columns of the invented and of the real inputs, in this order
INPUTS = ["AGE", "RSBP", "RDELAY", "SEX", "RSLEEP", "RATRIAL", "RCT", "RVISINF", "RHEP24", "RASP3", "RDEF1", "RDEF2", "RDEF3",
          "RDEF4", "RDEF5", "RDEF6", "RDEF7", "RDEF8", "RCONSC=D", "RCONSC=U", "STYPE=TACS", "STYPE=PACS", "STYPE=POCS"]
LONG = list(range(23))
SHORT = [INPUTS.index(v) for v in ("AGE", "RCONSC=D", "RCONSC=U", "RDEF2", "RDEF3", "RDEF4", "RDEF6", "RATRIAL")]  # from the PLAN score


def design(X, cols):
    return np.column_stack([np.ones(len(X)), X[:, cols]]).astype(np.float32)


def auc_of(d):
    return norm.cdf(np.asarray(d) / np.sqrt(2))


def forecast(inputs, share, n):
    """Exposure of a group from counts alone: `n` patients of the group in training, who are `share` of all patients there."""
    return auc_of(np.sqrt((inputs + 1) * (1 - share) / n))


# --- ordinary logistic regression, trained to the end -----------------------------------------------------------------

def logistic(U, y, B, ridge=RIDGE, steps=12):
    """Newton's method for many models at once; B (models, patients) says who is in training. Every step needs only sums over hospitals."""
    d = U.shape[1]
    iu = np.triu_indices(d)
    P = U[:, iu[0]] * U[:, iu[1]]
    W = np.zeros((len(B), d), np.float32)
    W[:, 0] = np.log(y.mean() / (1 - y.mean()))
    L = np.eye(d, dtype=np.float32) * ridge
    L[0, 0] = 1e-3
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(W @ U.T, -30, 30)))
        g = (B * (y - p)) @ U - W @ L
        h = (B * p * (1 - p)) @ P
        H = np.zeros((len(B), d, d))
        H[:, iu[0], iu[1]] = h
        H[:, iu[1], iu[0]] = h
        W = W + np.clip(np.linalg.solve(H + L, g[..., None])[..., 0], -3, 3).astype(np.float32)
    return W


def halves(site, models, g):
    """A random half of every hospital's patients, for each model."""
    B = np.zeros((models, len(site)), np.float32)
    r = g.random((models, len(site)), dtype=np.float32)
    for s in np.unique(site):
        i = np.flatnonzero(site == s)
        k = len(i) // 2
        np.put_along_axis(B, i[np.argpartition(r[:, i], k, 1)[:, :k]], 1, 1)
    return B


def exposure(U, y, site, models=512, seed=0, fit=logistic):
    """Corrected membership AUC of every patient. Signed: training on a patient should raise the score of their true
    outcome, so models that learned nothing give 0.5 on average, however many patients there are."""
    g = np.random.default_rng([11, seed])
    s_in, s_out, q_in, q_out, n_in = np.zeros((5, len(y)))
    for _ in range(models // 128):
        B = halves(site, 128, g)
        S = (fit(U, y, B) @ U.T) * (2 * y - 1)
        n_in += B.sum(0)
        s_in += (B * S).sum(0)
        s_out += ((1 - B) * S).sum(0)
        q_in += (B * S * S).sum(0)
        q_out += ((1 - B) * S * S).sum(0)
    n_out = models // 128 * 128 - n_in
    a, b = s_in / n_in, s_out / n_out
    v_in, v_out = (q_in / n_in - a * a) * n_in / (n_in - 1), (q_out / n_out - b * b) * n_out / (n_out - 1)
    size = np.bincount(site)
    f_in, f_out = stats.fpc(size // 2, size)
    return norm.cdf((a - b) / np.sqrt(v_in / f_in[site] + v_out / f_out[site]))


# --- protected training -----------------------------------------------------------------------------------------------

def noise(eps, K, encrypted, part):
    """Noise for a guarantee of eps against a partner hospital, spending `part` of the budget."""
    if eps is None:
        return 0.0
    view = "participant" if encrypted else "server_no_he"
    return 1 / (dp.mu_of_eps(eps, DELTA) * np.sqrt(part) * dp.noise_share(view, K))


def platt(s, y, w):
    b, Z = np.array([0.0, 1.0]), np.column_stack([np.ones(len(s)), s])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        H = (Z * (np.abs(w) * p * (1 - p))[:, None]).T @ Z + 1e-2 * np.eye(2)
        b = b + np.clip(np.linalg.solve(H, Z.T @ (w * (y - p)) - 1e-2 * (b - [0, 1])), -1, 1)
    return b


def protected(U, y, train, test, eps, K, encrypted, setting, g, calibrate=True):
    """Scores and calibrated risks for the test patients. A patient's contribution to each summary has length at most 1."""
    ridge, scale, a = setting["ridge"], setting["scale"], 0.4
    b = np.sqrt(1 - a * a)
    V = np.column_stack([U[:, 0], scale * U[:, 1:]]).astype(float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    T, d = V[train], V.shape[1]
    A, B = a * T.T @ T, b * T.T @ y[train].astype(float)
    z = noise(eps, K, encrypted, 1 - CALIBRATION_SHARE)
    if z > 0:
        G = np.triu(g.normal(0, z, (d, d)), 1) / np.sqrt(2)
        A, B = A + G + G.T + np.diag(g.normal(0, z, d)), B + g.normal(0, z, d)
    v, Q = np.linalg.eigh(A / a)
    w = (Q / (np.clip(v, 0, None) + ridge)) @ (Q.T @ (B / b))
    if not calibrate:                    # ranking only; the calibration budget stays reserved
        return V[test] @ w, None
    spread = np.sqrt(max(w @ (A / a) @ w / len(train), 1e-12))      # from the released summary, so it costs nothing
    edges = np.linspace(-2 * spread, 4 * spread, BINS + 1)
    c = np.zeros((BINS, 2))
    np.add.at(c, (np.clip(np.digitize(T @ w, edges) - 1, 0, BINS - 1), y[train]), 1.0)
    z = noise(eps, K, encrypted, CALIBRATION_SHARE)
    c = c + (g.normal(0, z, c.shape) if z > 0 else 0)
    mid = (edges[:-1] + edges[1:]) / 2 / spread
    # a negative slope would turn the ranking upside down, so noise is not allowed to produce one
    q = np.maximum(platt(np.r_[mid, mid], np.r_[np.zeros(BINS), np.ones(BINS)], np.r_[c[:, 0], c[:, 1]]), [-np.inf, 0])
    s = V[test] @ w
    return s, 1 / (1 + np.exp(-np.clip(q[0] + q[1] * s / spread, -30, 30)))


# --- calibration and usefulness ---------------------------------------------------------------------------------------

def calibration(p, y, score=None, thresholds=(0.05, 0.10, 0.20)):
    """AUROC comes from the score itself: calibration must not change who ranks above whom."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    slope = platt(np.log(p / (1 - p)), y, np.ones(len(y)))[1]
    tenths = np.array_split(np.argsort(p), 10)
    out = {"auroc": roc_auc_score(y, p if score is None else score), "slope": slope, "observed_expected": y.mean() / p.mean(),
           "error": np.mean([abs(y[i].mean() - p[i].mean()) for i in tenths])}
    for t in thresholds:
        hit = p >= t
        out[f"benefit_{t:g}"] = (hit & (y == 1)).mean() - (hit & (y == 0)).mean() * t / (1 - t)
        out[f"benefit_all_{t:g}"] = y.mean() - (1 - y.mean()) * t / (1 - t)
    return out
