"""
`ServerApp` entrypoint used by Flower's project runner (`flwr run .`), per the
`[tool.flwr.app.components]` section of pyproject.toml. This wraps the same
`HomomorphicFedAvg` strategy / `build_strategy()` factory used by the
standalone process (server/server_app.py) and the benchmark script
(results/run_benchmark.py), so all three entrypoints stay perfectly
consistent with each other.

Run the whole FL simulation with a single command from the project root:
    flwr run .
"""

import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flwr.common import Context
from flwr.server import ServerApp, ServerAppComponents, ServerConfig

from server_app import build_strategy, write_training_log

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def server_fn(context: Context) -> ServerAppComponents:
    num_rounds = int(context.run_config.get("num-server-rounds", 12))
    use_fhe = bool(context.run_config.get("use-fhe", True))
    min_clients = int(context.node_config.get("num-supernodes", 4)) if context.node_config else 4

    log_rows: List[Dict] = []
    round_start_times = {"t0": time.perf_counter()}
    strategy = build_strategy(use_fhe, min_clients=min_clients,
                               log_rows=log_rows, round_start_times=round_start_times)

    # Persist the training log once the run finishes. Flower doesn't give us
    # an explicit "on shutdown" hook here, so we write incrementally-safe by
    # re-writing the CSV after every round via the strategy's own callback
    # wrapper below (cheap for our tiny ~12-round runs).
    original_callback = strategy.on_round_metrics

    def wrapped_callback(server_round, metrics):
        original_callback(server_round, metrics)
        suffix = "fhe" if use_fhe else "plain"
        write_training_log(log_rows, os.path.join(RESULTS_DIR, f"training_log_{suffix}.csv"))

    strategy.on_round_metrics = wrapped_callback

    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)
