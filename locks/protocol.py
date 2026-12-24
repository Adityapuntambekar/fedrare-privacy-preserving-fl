"""
The whole protected training, with every message as bytes.

Hospital and Server are separate objects that only exchange bytes, so what each
party sees is exactly what is passed to it. locks/flower_app.py runs the same
objects over the network.

One round:
  hospital -> server   encrypted noisy vector                   (locks 2, 3)
  server -> hospitals  the encrypted total
  hospital -> server   a sealed opening piece                   (lock 1)
  server -> hospitals  everyone's sealed pieces
  hospital             opens the total and updates the model

Try it on invented patients:  python -m locks.protocol --cohort synthetic --eps 3
"""

import argparse
import json
import time

import numpy as np
import torch

from audit import cohorts, dp, engine
from locks import noise, split_key


class Hospital:
    def __init__(self, key, X, y, sizes, n_total, C, z, lr, score_share=noise.SCORE_SHARE):
        self.key, self.X, self.y = key, torch.as_tensor(X), torch.as_tensor(y).long()
        self.n_total, self.C, self.z, self.lr, self.score_share = n_total, C, z, lr, score_share
        self.model = noise.start_model(sizes)
        self.size = sum(t[0].numel() for layer in self.model for t in layer) + 1
        self.scores = []

    def contribute(self):
        v = noise.contribution(self.model, self.X, self.y, self.C, self.z, self.key.n, self.n_total, self.score_share)
        return self.key.encrypt(v)

    def open_piece(self, total, rnd):
        return self.key.open_piece(total, rnd)

    def finish_round(self, pieces, rnd):
        self.model, score = noise.apply_total(self.model, self.key.combine(pieces, self.size, rnd),
                                              self.lr, self.C, self.score_share)
        self.scores.append(score)


class Server:
    """Holds the public context only. `seen` counts the bytes that pass through."""

    def __init__(self, cc):
        self.cc, self.seen = cc, 0

    def add(self, blobs):
        self.seen += sum(map(len, blobs))
        return split_key.add(self.cc, blobs)

    def relay(self, pieces):
        self.seen += sum(map(len, pieces))
        return pieces


def run(X, y, fits, sizes, steps, lr, C, z, key_pairs=None):
    """fits: one index array of training patients per hospital. Returns (hospitals, report)."""
    cc, keys = key_pairs or split_key.ceremony(len(fits))
    n_total = sum(len(f) for f in fits)
    H = [Hospital(k, X[f], y[f], sizes, n_total, C, z, lr) for k, f in zip(keys, fits)]
    server, t0 = Server(cc), time.perf_counter()
    for rnd in range(steps):
        blobs = [h.contribute() for h in H]
        total = server.add(blobs)
        pieces = server.relay([h.open_piece(total, rnd) for h in H])
        for h in H:
            h.finish_round(pieces, rnd)
    sec = time.perf_counter() - t0
    return H, {"rounds": steps, "seconds_per_round": sec / steps, "upload_kb_per_round": len(blobs[0]) / 1024,
               "piece_kb_per_round": len(pieces[0]) / 1024,
               "accuracy_reported": noise.smooth_score(H[0].scores),
               "accuracy_noise_sd": noise.score_error(C, z, n_total, min(20, steps))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="synthetic", choices=["synthetic", "pbc", "heart"])
    ap.add_argument("--eps", type=float, default=3.0)
    a = ap.parse_args()
    from audit.run_audit import dp_settings
    c, h = cohorts.load(a.cohort), dp_settings()
    sizes = engine.layer_sizes("mlp", c.X.shape[1], len(c.classes))
    z = dp.noise_multiplier(a.eps, h["steps"], c.K)
    fits = [c.members(k) for k in range(c.K)]
    H, rep = run(c.X, c.y, fits, sizes, h["steps"], h["lr"], h["C"], z)
    true = float((engine.logits_all(H[0].model, torch.as_tensor(c.X))[0].argmax(1).numpy() == c.y).mean())
    print(json.dumps({k: round(float(v), 4) for k, v in {**rep, "accuracy_true": true, "z": z}.items()}, indent=2))


if __name__ == "__main__":
    main()
