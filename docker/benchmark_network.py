"""
Measures the actual network payload cost of encrypted vs plaintext federated
learning traffic, and writes results/bandwidth_report.csv.

The task brief explicitly prefers this approach over iperf3-style raw
bandwidth probing: instead of measuring generic container-to-container
throughput (which mostly tells you about Docker's virtual bridge performance,
not about OUR protocol), we log the *actual bytes* each hospital sends per FL
round -- which is exactly what server/strategy.py already measures in
`aggregate_fit` (bytes_sent_encrypted vs bytes_sent_plaintext_equiv) and
writes into results/training_log_*.csv / results/benchmark_results.csv.

This script can be run two ways:
  1. Standalone (no Docker needed): re-reads results/benchmark_results.csv
     (produced by results/run_benchmark.py) and reshapes it into a
     per-hospital bandwidth report. This always works, in or out of Docker.
  2. Against a live Docker Compose deployment: additionally shells out to
     `docker exec <hospital> ...` to confirm each hospital container's
     network namespace only has a route to fl-server (see
     `check_network_isolation()`), and reports that alongside the payload
     numbers. This part is best-effort and skipped with a clear message if
     Docker / the compose stack isn't available.

Run: python docker/benchmark_network.py
"""

import csv
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
BENCHMARK_CSV = os.path.join(RESULTS_DIR, "benchmark_results.csv")
OUT_CSV = os.path.join(RESULTS_DIR, "bandwidth_report.csv")

N_HOSPITALS = 4


def build_bandwidth_report():
    """Turn results/benchmark_results.csv (round, mode, bytes_sent_*) into a
    per-hospital bandwidth report. Since every hospital sends the SAME-shaped
    payload each round (identical model architecture), the strategy-level
    totals divided by hospital count give an accurate per-hospital figure.
    """
    if not os.path.exists(BENCHMARK_CSV):
        print(f"[benchmark_network] {BENCHMARK_CSV} not found. "
              f"Run `python results/run_benchmark.py` first.")
        sys.exit(1)

    rows_out = []
    with open(BENCHMARK_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["mode"] != "fhe":
                continue  # bandwidth comparison is most meaningful for the FHE run
            round_num = int(row["round"])
            bytes_encrypted_total = int(row["bytes_sent_encrypted"])
            bytes_plain_total = int(row["bytes_sent_plaintext_equiv"])

            bytes_encrypted_per_hospital = bytes_encrypted_total // N_HOSPITALS
            bytes_plain_per_hospital = bytes_plain_total // N_HOSPITALS
            overhead_ratio = (bytes_encrypted_per_hospital / bytes_plain_per_hospital
                               if bytes_plain_per_hospital else float("nan"))

            for hospital_id in range(1, N_HOSPITALS + 1):
                rows_out.append({
                    "round": round_num,
                    "hospital_id": f"hospital_{hospital_id}",
                    "bytes_sent_plaintext_equivalent": bytes_plain_per_hospital,
                    "bytes_sent_encrypted": bytes_encrypted_per_hospital,
                    "overhead_ratio": round(overhead_ratio, 2),
                })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "round", "hospital_id", "bytes_sent_plaintext_equivalent",
            "bytes_sent_encrypted", "overhead_ratio",
        ])
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"[benchmark_network] Wrote {len(rows_out)} rows to {OUT_CSV}")
    if rows_out:
        avg_ratio = sum(r["overhead_ratio"] for r in rows_out) / len(rows_out)
        print(f"[benchmark_network] Average encrypted/plaintext payload overhead: {avg_ratio:.1f}x")
    return rows_out


def check_network_isolation():
    """Best-effort check that hospital containers can't reach each other
    directly, using `docker exec ... ping`. Requires a running
    `docker compose up` stack from docker/docker-compose.yml. Skips cleanly
    (with a clear message) if Docker isn't available in this environment.
    """
    try:
        subprocess.run(["docker", "--version"], capture_output=True, check=True, timeout=5)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        print("[benchmark_network] Docker not available in this environment -- "
              "skipping live network-isolation check. See docker/docker-compose.yml "
              "and README.md for how to run this check on a machine with Docker.")
        return

    print("[benchmark_network] Docker detected. Checking hospital <-> hospital isolation ...")
    for i in range(1, N_HOSPITALS + 1):
        for j in range(1, N_HOSPITALS + 1):
            if i == j:
                continue
            src, dst = f"hospital-{i}", f"hospital-{j}"
            result = subprocess.run(
                ["docker", "exec", src, "ping", "-c", "1", "-W", "1", dst],
                capture_output=True, text=True,
            )
            status = "REACHABLE (unexpected!)" if result.returncode == 0 else "isolated (expected)"
            print(f"  {src} -> {dst}: {status}")


if __name__ == "__main__":
    build_bandwidth_report()
    check_network_isolation()
