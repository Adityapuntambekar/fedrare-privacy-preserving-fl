"""
Benchmark script: runs the SAME federated training task (4 hospitals, same
number of rounds) twice -- once with TenSEAL CKKS homomorphic encryption
(HomomorphicFedAvg, use_fhe=True) and once as ordinary plaintext FedAvg
(use_fhe=False) -- using Flower's simulation engine, and compares:

  1. Final model accuracy (should be ~identical -- proves FHE doesn't hurt
     model quality, since CKKS is only *approximately* homomorphic but the
     approximation error is far smaller than normal training noise).
  2. Per-round wall-clock time (FHE should show a clear, measurable overhead
     from encryption/homomorphic aggregation/decryption).
  3. Payload size per round (encrypted ciphertexts are much larger than the
     raw float32 weights they protect).

Outputs:
  results/benchmark_results.csv   -- one row per (mode, round)
  results/charts/accuracy_over_rounds.png
  results/charts/per_round_time.png
  results/charts/payload_size.png

Run: python results/run_benchmark.py --rounds 12
"""

import argparse
import csv
import os
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "server"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "hospital_node"))

import logging

from flwr.simulation.legacy_app import start_simulation
from flwr.server import ServerConfig
from flwr.common import Context

# Keep console output readable -- see run_simulation.py for why this is needed.
logging.getLogger("flwr").setLevel(logging.WARNING)

from hospital_node.client_app import HospitalClient
from server.server_app import build_strategy, write_training_log

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
N_HOSPITALS = 4


def make_client_fn(use_fhe: bool, local_epochs: int):
    def client_fn(context: Context):
        partition_id = context.node_config.get("partition-id", 0)
        hospital_id = int(partition_id) + 1
        client = HospitalClient(hospital_id, use_fhe=use_fhe, local_epochs=local_epochs)
        return client.to_client()
    return client_fn


def run_mode(use_fhe: bool, n_rounds: int, local_epochs: int) -> List[Dict]:
    mode_name = "fhe" if use_fhe else "plain_fedavg"
    print(f"\n{'=' * 70}\nRunning simulation: mode={mode_name}, rounds={n_rounds}\n{'=' * 70}")

    log_rows: List[Dict] = []
    round_start_times = {"t0": time.perf_counter()}
    strategy = build_strategy(use_fhe, min_clients=N_HOSPITALS,
                               log_rows=log_rows, round_start_times=round_start_times)

    client_fn = make_client_fn(use_fhe, local_epochs)

    start_simulation(
        client_fn=client_fn,
        num_clients=N_HOSPITALS,
        config=ServerConfig(num_rounds=n_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1},
        ray_init_args={"include_dashboard": False, "logging_level": "ERROR"},
    )

    for row in log_rows:
        row["mode"] = mode_name
    return log_rows


def save_csv(all_rows: List[Dict], path: str) -> None:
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
        for row in all_rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    print(f"[benchmark] Saved {path}")


def make_charts(fhe_rows: List[Dict], plain_rows: List[Dict]) -> None:
    os.makedirs(CHARTS_DIR, exist_ok=True)

    # --- Chart 1: accuracy over rounds, both modes overlaid ---
    plt.figure(figsize=(7, 5))
    plt.plot([r["round"] for r in fhe_rows], [r["test_accuracy"] for r in fhe_rows],
              marker="o", label="HomomorphicFedAvg (CKKS FHE)")
    plt.plot([r["round"] for r in plain_rows], [r["test_accuracy"] for r in plain_rows],
              marker="s", label="Plain FedAvg (no encryption)")
    plt.xlabel("Federated round")
    plt.ylabel("Held-out test accuracy (all hospitals)")
    plt.title("Model accuracy over rounds: FHE vs plaintext FedAvg")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(CHARTS_DIR, "accuracy_over_rounds.png")
    plt.savefig(p1, dpi=150)
    plt.close()
    print(f"[benchmark] Saved chart {p1}")

    # --- Chart 2: per-round wall time, bar chart comparison ---
    # Round 1 in EACH mode includes one-time Ray actor-pool startup cost
    # (several seconds), which would dwarf the actual FHE-vs-plaintext signal
    # if plotted on a linear scale together with later rounds. We show round 1
    # separately (annotated) and focus the main chart on rounds 2+, where the
    # steady-state per-round cost -- the number that actually matters for a
    # real deployment -- is visible.
    rounds = [r["round"] for r in fhe_rows][1:]
    fhe_times = [r["wall_time_s"] for r in fhe_rows][1:]
    plain_times = [r["wall_time_s"] for r in plain_rows][1:]
    x = np.arange(len(rounds))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, fhe_times, width, label="FHE (CKKS)")
    plt.bar(x + width / 2, plain_times, width, label="Plain FedAvg")
    plt.xlabel("Federated round (round 1 excluded -- dominated by one-time\nRay simulation startup cost, see note below)")
    plt.ylabel("Wall-clock time per round (s)")
    plt.title("Per-round wall time: FHE overhead vs plaintext\n(steady-state rounds 2+)")
    plt.xticks(x, rounds)
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    r1_fhe, r1_plain = fhe_rows[0]["wall_time_s"], plain_rows[0]["wall_time_s"]
    plt.figtext(0.5, -0.02,
                f"Round 1 (incl. Ray startup, excluded above): "
                f"FHE={r1_fhe:.2f}s, Plain={r1_plain:.2f}s",
                ha="center", fontsize=8, style="italic")
    plt.tight_layout()
    p2 = os.path.join(CHARTS_DIR, "per_round_time.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[benchmark] Saved chart {p2}")

    # --- Chart 3: payload size comparison (encrypted vs plaintext-equivalent) ---
    avg_fhe_bytes = np.mean([r["bytes_sent_encrypted"] for r in fhe_rows])
    avg_fhe_plain_equiv = np.mean([r["bytes_sent_plaintext_equiv"] for r in fhe_rows])
    avg_plain_bytes = np.mean([r["bytes_sent_encrypted"] for r in plain_rows])  # == plaintext size

    labels = ["Plain FedAvg\n(plaintext weights)", "HomomorphicFedAvg\n(CKKS ciphertexts)"]
    values = [avg_plain_bytes, avg_fhe_bytes]
    plt.figure(figsize=(6, 5))
    bars = plt.bar(labels, [v / 1024 for v in values], color=["#4C72B0", "#DD8452"])
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                  f"{v/1024:.1f} KB", ha="center", va="bottom")
    plt.ylabel("Avg bytes sent per round, per hospital (KB)")
    plt.title("Payload size: encrypted vs plaintext weight updates")
    plt.tight_layout()
    p3 = os.path.join(CHARTS_DIR, "payload_size.png")
    plt.savefig(p3, dpi=150)
    plt.close()
    print(f"[benchmark] Saved chart {p3}")

    overhead_ratio = avg_fhe_bytes / avg_plain_bytes if avg_plain_bytes else float("nan")
    print(f"[benchmark] Avg payload -- plain: {avg_plain_bytes/1024:.1f} KB, "
          f"FHE: {avg_fhe_bytes/1024:.1f} KB, overhead ratio: {overhead_ratio:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--local-epochs", type=int, default=3)
    args = parser.parse_args()

    fhe_rows = run_mode(use_fhe=True, n_rounds=args.rounds, local_epochs=args.local_epochs)
    plain_rows = run_mode(use_fhe=False, n_rounds=args.rounds, local_epochs=args.local_epochs)

    all_rows = fhe_rows + plain_rows
    save_csv(all_rows, os.path.join(RESULTS_DIR, "benchmark_results.csv"))
    make_charts(fhe_rows, plain_rows)

    final_fhe_acc = fhe_rows[-1]["test_accuracy"]
    final_plain_acc = plain_rows[-1]["test_accuracy"]
    # Exclude round 1 from the steady-state average (it includes one-time Ray
    # actor-pool startup cost common to BOTH modes, which would otherwise
    # mask the actual per-round FHE overhead).
    avg_fhe_time = np.mean([r["wall_time_s"] for r in fhe_rows[1:]])
    avg_plain_time = np.mean([r["wall_time_s"] for r in plain_rows[1:]])
    time_overhead_pct = (avg_fhe_time - avg_plain_time) / avg_plain_time * 100 if avg_plain_time else float("nan")
    avg_fhe_agg_ms = np.mean([r["aggregation_time_ms"] for r in fhe_rows])
    avg_plain_agg_ms = np.mean([r["aggregation_time_ms"] for r in plain_rows])
    avg_fhe_bytes = np.mean([r["bytes_sent_encrypted"] for r in fhe_rows])
    avg_plain_bytes = np.mean([r["bytes_sent_encrypted"] for r in plain_rows])
    payload_overhead_x = avg_fhe_bytes / avg_plain_bytes if avg_plain_bytes else float("nan")

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"Final test accuracy   -- FHE: {final_fhe_acc:.4f}   Plain FedAvg: {final_plain_acc:.4f}")
    print(f"Avg steady-state round time (rounds 2+) -- FHE: {avg_fhe_time:.3f}s   "
          f"Plain FedAvg: {avg_plain_time:.3f}s  (+{time_overhead_pct:.1f}%)")
    print(f"Avg server aggregation time -- FHE: {avg_fhe_agg_ms:.2f}ms   "
          f"Plain FedAvg: {avg_plain_agg_ms:.2f}ms  ({avg_fhe_agg_ms/avg_plain_agg_ms:.1f}x)")
    print(f"Avg payload size/round (all 4 hospitals) -- FHE: {avg_fhe_bytes/1024:.1f} KB   "
          f"Plain FedAvg: {avg_plain_bytes/1024:.1f} KB  ({payload_overhead_x:.1f}x overhead)")


if __name__ == "__main__":
    main()
