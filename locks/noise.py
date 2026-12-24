"""
Lock 2: noise that is added before encryption, so nobody sees the clean total.
Lock 3: training scores that travel inside the same ciphertext.

One round = one training step. Each hospital
  1. computes every patient's gradient and clips it, so that no patient can
     move the total by more than C,
  2. adds its share of the noise, standard deviation z*C/sqrt(K),
  3. encrypts the noisy sum with the joint key (lock 1).
The opened total carries noise z*C. audit/dp.py turns (z, rounds, K) into
epsilon for every observer. Without encryption every hospital would have to hide
from the server on its own. Sharing the noise instead leaves sqrt(K-1) times less
of it in the model for the same epsilon (1.7 times less with K = 4).

Scores. FedRare used to report accuracy, loss and F1 in plain text, which no
encryption or noise covered. Now a patient's record is one vector: the clipped
gradient plus s if the model classifies the patient correctly. Its length is
still at most C, so the score costs no extra privacy budget. One round's score
is very noisy; `smooth_score` averages the last rounds.
"""

import math
import os

import numpy as np
import torch
from scipy.special import ndtri

from audit.engine import clipped_grad_sums, forward, init_params

SCORE_SHARE = 0.2        # s / C: how much of a patient's allowed length the score uses (costs 2% of the gradient)


def secure_normal(size):
    """Standard normal draws from the operating system's cryptographic generator."""
    u = np.frombuffer(os.urandom(8 * size), dtype=np.uint64)
    return ndtri((u.astype(np.float64) + 0.5) / 2.0 ** 64)


def flatten(layers):
    return np.concatenate([t[0].numpy().ravel().astype(np.float64) for layer in layers for t in layer])


def unflatten(v, like):
    out, i = [], 0
    for layer in like:
        new = []
        for t in layer:
            n = t[0].numel()
            new.append(torch.as_tensor(v[i:i + n].reshape(t[0].shape), dtype=t.dtype)[None])
            i += n
        out.append(tuple(new))
    return out


def start_model(sizes, seed=0):
    """The initial model. It is public: every hospital builds the same one."""
    return init_params(1, sizes, torch.Generator().manual_seed(seed))


@torch.no_grad()
def contribution(params, X, y, C, z, K, n_total, score_share=SCORE_SHARE):
    """One hospital's noisy vector: [clipped gradient sum, s * correct] / n_total."""
    s = score_share * C
    g = flatten(clipped_grad_sums(params, X[None], y[None], math.sqrt(C ** 2 - s ** 2)))
    correct = float((forward(params, X[None])[0].argmax(1) == y).sum())
    v = np.append(g, s * correct)
    if z > 0:
        v = v + z * C / math.sqrt(K) * secure_normal(v.size)
    return v / n_total


def apply_total(params, total, lr, C, score_share=SCORE_SHARE):
    """Everyone's update from the opened total. Returns (new model, noisy accuracy)."""
    step = unflatten(total[:-1], params)
    new = [tuple(w - lr * d for w, d in zip(p, q)) for p, q in zip(params, step)]
    return new, float(total[-1] / (score_share * C)) if score_share else float("nan")


def smooth_score(scores, last=20):
    return float(np.mean(scores[-last:])) if len(scores) else float("nan")


def score_error(C, z, n_total, last, score_share=SCORE_SHARE):
    """Standard deviation of the smoothed accuracy that comes from the noise."""
    return z * C / (score_share * C) / n_total / math.sqrt(last)
