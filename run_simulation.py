"""
One-command Flower simulation quickstart for FedRare.

This is the VERIFIED, recommended way to run the full federated learning
pipeline in this project (see README.md "How to run"). It uses Flower's
classic `start_simulation` API (4 virtual hospital clients + 1 server, all
in one process via Ray), running HomomorphicFedAvg with real TenSEAL CKKS
encryption end-to-end.

`flwr run .` (the newer Flower "FAB app" runner, configured via
pyproject.toml) is also provided for projects on a Flower deployment with a
full SuperLink/runtime-dependency-installation setup, but that path pulls a
heavyweight isolated `uv sync` environment on first run and was not the path
used to produce the verified results in this repo -- see README's "Known
limitations" section.

Usage:
    python run_simulation.py --rounds 12 --local-epochs 3 [--no-fhe]
"""

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "server"))

from flwr.simulation.legacy_app import start_simulation
from flwr.server import ServerConfig

# Flower's own logger prints a full History object at the end of a run,
# which includes our encrypted layer bytes (they travel inside the metrics
# dict -- see server/strategy.py). That's correct behavior, just noisy to
# read, so we cap Flower's own log output here and rely on the concise
# print statements below (and results/training_log_*.csv) for feedback.
logging.getLogger("flwr").setLevel(logging.WARNING)

from hospital_node.client_app import HospitalClient
from server.server_app import build_strategy, write_training_log

N_HOSPITALS = 4
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    parser = argparse.ArgumentParser(description="Run the FedRare Flower simulation.")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--no-fhe", action="store_true",
                         help="Disable TenSEAL CKKS encryption (plain FedAvg, for comparison).")
    args = parser.parse_args()

    use_fhe = not args.no_fhe

    def client_fn(context):
        partition_id = context.node_config.get("partition-id", 0)
        hospital_id = int(partition_id) + 1
        client = HospitalClient(hospital_id, use_fhe=use_fhe, local_epochs=args.local_epochs)
        return client.to_client()

    log_rows = []
    round_start_times = {"t0": time.perf_counter()}
    strategy = build_strategy(use_fhe, min_clients=N_HOSPITALS,
                               log_rows=log_rows, round_start_times=round_start_times)

    print(f"[run_simulation] Starting Flower simulation: {N_HOSPITALS} hospitals, "
          f"{args.rounds} rounds, use_fhe={use_fhe}")

    start_simulation(
        client_fn=client_fn,
        num_clients=N_HOSPITALS,
        config=ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1},
        ray_init_args={"include_dashboard": False, "logging_level": "ERROR"},
    )

    suffix = "fhe" if use_fhe else "plain"
    write_training_log(log_rows, os.path.join(RESULTS_DIR, f"training_log_{suffix}.csv"))
    print(f"[run_simulation] Done. Final held-out test accuracy: "
          f"{log_rows[-1]['test_accuracy']:.4f} "
          f"(training accuracy {log_rows[-1]['train_accuracy']:.4f})")


if __name__ == "__main__":
    main()
