"""
The three locks over the network, with Flower.

Each Flower round does one training step in two exchanges:
  fit       hospitals open the previous total (if any), update the model, and
            send their encrypted noisy vector; the server adds the ciphertexts
  evaluate  the server sends the encrypted total; hospitals answer with their
            sealed opening pieces, which the server passes on in the next fit
So N training steps take N + 1 Flower rounds; the last one only opens and saves.
The server never receives a model, a score or a patient number per outcome.

Start (each hospital has only its own folder under keys/split/; run the first line again before every
training, because a key is used once):
  python -m locks.split_key --hospitals 4
  python -m locks.flower_app server   --cohort synthetic --eps 3
  python -m locks.flower_app hospital --id 1 --cohort synthetic --eps 3     (and 2, 3, 4)
Each hospital writes its final model to results/locks/hospital_<id>.npz.
"""

import argparse
import os

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")   # Flower reports usage to its makers unless told not to

import numpy as np
from flwr.client import NumPyClient, start_client
from flwr.common import EvaluateIns, FitIns, ndarrays_to_parameters
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import Strategy

from audit import cohorts, dp, engine
from audit.run_audit import dp_settings
from locks import noise, split_key
from locks.protocol import Hospital, Server

EMPTY = ndarrays_to_parameters([np.zeros(1, dtype=np.float32)])   # Flower wants a parameter list; unused
OUT = os.path.join(split_key.ROOT, "results", "locks")


class ThreeLocks(Strategy):
    def __init__(self, server, K, steps):
        self.server, self.K, self.steps = server, K, steps
        self.total, self.pieces = None, None

    def _everyone(self, client_manager):
        client_manager.wait_for(self.K)
        clients = list(client_manager.all().values())
        if len(clients) != self.K:
            raise RuntimeError(f"the split key needs exactly {self.K} hospitals online, found {len(clients)}")
        return clients

    def initialize_parameters(self, client_manager):
        return EMPTY

    def configure_fit(self, server_round, parameters, client_manager):
        cfg = {"round": server_round}
        if self.pieces is not None:
            cfg |= {"total": self.total, **{f"piece_{i}": p for i, p in enumerate(self.pieces)}}
        return [(c, FitIns(EMPTY, cfg)) for c in self._everyone(client_manager)]

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != self.K:
            raise RuntimeError(f"round {server_round}: {len(results)} of {self.K} hospitals answered; "
                               "the total cannot be opened without all of them")
        if server_round <= self.steps:
            self.total = self.server.add([r.metrics["update"] for _, r in results])
        else:
            self.total = None
        return EMPTY, {}

    def configure_evaluate(self, server_round, parameters, client_manager):
        if self.total is None:
            return []
        return [(c, EvaluateIns(EMPTY, {"round": server_round, "total": self.total}))
                for c in self._everyone(client_manager)]

    def aggregate_evaluate(self, server_round, results, failures):
        if self.total is None:
            return None, {}
        by_id = {int(r.metrics["index"]): r.metrics["piece"] for _, r in results}
        if failures or sorted(by_id) != list(range(self.K)):
            raise RuntimeError(f"round {server_round}: missing opening pieces")
        self.pieces = self.server.relay([by_id[i] for i in range(self.K)])
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


class HospitalApp(NumPyClient):
    def __init__(self, hospital, steps, out):
        self.h, self.steps, self.out = hospital, steps, out

    def get_parameters(self, config):
        return [np.zeros(1, dtype=np.float32)]

    def fit(self, parameters, config):
        rnd = int(config["round"])
        if "total" in config:
            self.h.finish_round([config[f"piece_{i}"] for i in range(self.h.key.n)], rnd - 1)
        if rnd > self.steps:
            os.makedirs(os.path.dirname(self.out), exist_ok=True)
            np.savez(self.out, weights=noise.flatten(self.h.model), scores=self.h.scores)
            return self.get_parameters({}), 1, {}
        # the example count is a constant: hospital sizes are not sent
        return self.get_parameters({}), 1, {"update": self.h.contribute()}

    def evaluate(self, parameters, config):
        piece = self.h.open_piece(config["total"], int(config["round"]))
        return 0.0, 1, {"index": self.h.key.index, "piece": piece}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("role", choices=["server", "hospital"])
    ap.add_argument("--id", type=int, help="hospital number, from 1")
    ap.add_argument("--cohort", default="synthetic", choices=["synthetic", "pbc", "heart"])
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--steps", type=int, help="training steps (default: audit/dp_settings.json)")
    ap.add_argument("--address", default="127.0.0.1:8080")
    a = ap.parse_args()
    s = dp_settings()
    steps = a.steps or s["steps"]
    if a.role == "server":
        cc = split_key.load_server()
        n = sum(d.startswith("hospital_") for d in os.listdir(split_key.KEY_DIR))
        strategy = ThreeLocks(Server(cc), n, steps)
        start_server(server_address=a.address, config=ServerConfig(num_rounds=steps + 1), strategy=strategy)
        print(f"[server] done: {strategy.server.seen / 1024 / steps / n:.0f} KB per hospital and round, nothing opened")
        return
    split_key.claim(a.id)                         # one key, one training
    key, c = split_key.load_hospital(a.id), cohorts.load(a.cohort)
    own = c.members(a.id - 1)                     # a real hospital would load its own file here
    h = Hospital(key, c.X[own], c.y[own], engine.layer_sizes("mlp", c.X.shape[1], len(c.classes)), len(c.y),
                 s["C"], dp.noise_multiplier(a.eps, steps, key.n), s["lr"])
    out = os.path.join(OUT, f"hospital_{a.id}.npz")
    start_client(server_address=a.address, client=HospitalApp(h, steps, out).to_client())
    print(f"[hospital {a.id}] final model saved; noisy training accuracy {noise.smooth_score(h.scores):.2f} "
          f"(sd {noise.score_error(s['C'], h.z, len(c.y), min(20, steps)):.2f})")


if __name__ == "__main__":
    main()
