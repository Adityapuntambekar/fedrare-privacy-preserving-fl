"""
FL server orchestration: runs N rounds of federated training using the
HomomorphicFedAvg strategy, and logs per-round metrics (accuracy, loss,
FHE timing overhead, payload sizes) to results/training_log.csv.

Two ways to run:
  1. As a standalone process pointed at a bind address, e.g.:
       python server/server_app.py --rounds 10 --server-address 0.0.0.0:8080
     This is how the `fl-server` Docker container launches (see docker/).
  2. Indirectly, via Flower's simulation API in results/run_benchmark.py,
     which imports `build_strategy` from this module to stay consistent
     between the "real" server and the benchmark's simulated server.
"""

import argparse
import csv
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flwr.server import start_server, ServerConfig

from hospital_node.model import CirrhosisMLP, get_weights
from strategy import HomomorphicFedAvg
import crypto_utils as cu

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def build_strategy(use_fhe: bool, min_clients: int, log_rows: List[Dict],
                    round_start_times: Dict) -> HomomorphicFedAvg:
    """Construct the HomomorphicFedAvg strategy, wiring up an on_round_metrics
    callback that appends a row to `log_rows` for every completed round (used
    both by the standalone server process and by the benchmark script)."""
    layer_shapes = [w.shape for w in get_weights(CirrhosisMLP())]

    def on_round_metrics(server_round: int, metrics: Dict) -> None:
        row = {
            "round": server_round,
            "mode": "fhe" if use_fhe else "plain_fedavg",
            # Accuracy of each hospital's locally-updated model on its OWN
            # TRAINING data (optimistic -- kept only as a training signal).
            "train_accuracy": metrics.get("avg_accuracy", None),
            "train_loss": metrics.get("avg_loss", None),
            # Filled in by on_round_eval_metrics below: the aggregated global
            # model evaluated on every hospital's HELD-OUT test patients.
            "test_accuracy": None,
            "test_loss": None,
            "encryption_time_ms": metrics.get("avg_encryption_time_ms", 0.0),
            "aggregation_time_ms": metrics.get("aggregation_time_ms", 0.0),
            "decryption_time_ms": metrics.get("avg_decryption_time_ms", 0.0),
            "bytes_sent_encrypted": metrics.get("bytes_sent_encrypted", 0),
            "bytes_sent_plaintext_equiv": metrics.get("bytes_sent_plaintext_equiv", 0),
            "wall_time_s": time.perf_counter() - round_start_times.get("t0", time.perf_counter()),
        }
        log_rows.append(row)
        round_start_times["t0"] = time.perf_counter()
        print(f"[server_app] round {server_round} ({row['mode']}): "
              f"train_acc={row['train_accuracy']:.3f}, "
              f"agg_time_ms={row['aggregation_time_ms']:.2f}")

    def on_round_eval_metrics(server_round: int, metrics: Dict) -> None:
        for row in log_rows:
            if row["round"] == server_round:
                row["test_accuracy"] = metrics.get("accuracy")
                row["test_loss"] = metrics.get("loss")
                print(f"[server_app] round {server_round}: held-out test_acc="
                      f"{row['test_accuracy']:.3f}")

    strategy = HomomorphicFedAvg(
        public_context_path=cu.CONTEXT_PUBLIC_PATH,
        layer_shapes=layer_shapes,
        use_fhe=use_fhe,
        min_fit_clients=min_clients,
        min_available_clients=min_clients,
        min_evaluate_clients=min_clients,
        on_round_metrics=on_round_metrics,
        on_round_eval_metrics=on_round_eval_metrics,
    )
    return strategy


def write_training_log(log_rows: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "round", "mode", "test_accuracy", "test_loss", "train_accuracy",
        "train_loss", "encryption_time_ms",
        "aggregation_time_ms", "decryption_time_ms", "bytes_sent_encrypted",
        "bytes_sent_plaintext_equiv", "wall_time_s",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in log_rows:
            writer.writerow(row)
    print(f"[server_app] Training log written to {path}")


def main():
    parser = argparse.ArgumentParser(description="Run the FedRare FL server as a standalone process.")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--server-address", type=str, default="0.0.0.0:8080")
    parser.add_argument("--min-clients", type=int, default=4)
    parser.add_argument("--no-fhe", action="store_true")
    args = parser.parse_args()

    use_fhe = not args.no_fhe
    print(f"[server_app] Starting FL server on {args.server_address}, "
          f"rounds={args.rounds}, use_fhe={use_fhe}, min_clients={args.min_clients}")

    log_rows: List[Dict] = []
    round_start_times = {"t0": time.perf_counter()}
    strategy = build_strategy(use_fhe, args.min_clients, log_rows, round_start_times)

    start_server(
        server_address=args.server_address,
        config=ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    suffix = "fhe" if use_fhe else "plain"
    out_path = os.path.join(RESULTS_DIR, f"training_log_{suffix}.csv")
    write_training_log(log_rows, out_path)


if __name__ == "__main__":
    main()
