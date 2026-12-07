"""
HomomorphicFedAvg: a custom Flower Strategy that performs secure, encrypted
federated averaging using TenSEAL CKKS homomorphic encryption.

Design (client-side encryption, server-side ciphertext-only aggregation):
  1. Each hospital client trains locally, then ENCRYPTS its own updated model
     weights (layer by layer) with the shared CKKS context before sending
     anything over the network. Plaintext weights never leave the client.
  2. The client ships the encrypted layers to the server as serialized bytes
     inside Flower's `metrics` dict (metrics values may be bytes, per Flower's
     typing), together with `num_examples` used for weighting. The `parameters`
     field of the FitRes is filled with a tiny dummy array -- Flower requires
     it structurally, but it is never used; the *real* payload is the
     encrypted bytes in metrics.
  3. The SERVER (this strategy's `aggregate_fit`) deserializes each client's
     ciphertext layers using the PUBLIC CKKS context (no secret key -> the
     server structurally cannot decrypt), then homomorphically computes a
     weighted average: sum_i( enc_layer_i * (n_i / n_total) ), entirely on
     ciphertexts, via `crypto_utils.weighted_sum_encrypted`.
  4. The aggregated encrypted layers are serialized and broadcast back to
     clients (again via the dummy-parameters + bytes-metrics trick, this time
     in `configure_fit`'s FitIns for the *next* round). Each client decrypts
     the aggregated global model locally with its copy of the secret key and
     continues training from it next round.

This mirrors the pattern used by the Flower community's "FedHomo" example
(https://flower.ai/apps/alecatalfamo/fedhomo) at a conceptual level (encrypt
client-side, aggregate ciphertexts server-side, decrypt client-side) but the
implementation here (per-layer CKKS vectors, metrics-as-bytes transport,
plain-FedAvg fallback flag) is written from scratch for this project.

A `--no-fhe` fallback mode (`use_fhe=False`) runs ordinary plaintext FedAvg
for benchmarking comparison -- see results/run_benchmark.py.
"""

import time
from logging import WARNING
from typing import Dict, List, Optional, Tuple

import numpy as np

from flwr.common import (
    EvaluateRes,
    FitIns,
    FitRes,
    Metrics,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import Strategy

import crypto_utils as cu

# A tiny dummy array used to satisfy Flower's `Parameters` field when the
# real payload travels as bytes inside `metrics` instead.
_DUMMY_PARAMETERS = ndarrays_to_parameters([np.zeros(1, dtype=np.float32)])


def enc_layers_to_metrics(serialized_layers: List[bytes]) -> Dict[str, Scalar]:
    """Pack a list of serialized CKKS ciphertext layers into a Flower metrics dict."""
    metrics: Dict[str, Scalar] = {"n_layers": len(serialized_layers)}
    for i, layer_bytes in enumerate(serialized_layers):
        metrics[f"enc_layer_{i}"] = layer_bytes
    return metrics


def metrics_to_enc_layers(metrics: Dict[str, Scalar]) -> List[bytes]:
    """Unpack serialized CKKS ciphertext layers from a Flower metrics dict."""
    n_layers = int(metrics["n_layers"])
    return [metrics[f"enc_layer_{i}"] for i in range(n_layers)]


class HomomorphicFedAvg(Strategy):
    """Secure federated averaging where the server only ever touches ciphertexts.

    Args:
        public_context_path: path to the CKKS context WITHOUT the secret key
            (loaded once and reused for every homomorphic op the server does).
        layer_shapes: shapes of each model layer, needed to size the initial
            dummy global model and for bookkeeping/logging.
        use_fhe: if False, falls back to ordinary plaintext FedAvg (weights
            travel as normal Flower Parameters, no encryption at all) -- used
            for the benchmark comparison in results/run_benchmark.py.
        fraction_fit / min_fit_clients / min_available_clients: standard
            Flower participation knobs, same meaning as in FedAvg.
        on_round_metrics: optional callback invoked with a dict of extra
            per-round timing/size metrics collected by this strategy
            (encryption/aggregation/decryption timings are measured
            client-side and server-side respectively; this hook lets
            server_app.py log them to results/training_log.csv).
    """

    def __init__(
        self,
        public_context_path: str,
        layer_shapes: List[Tuple[int, ...]],
        use_fhe: bool = True,
        fraction_fit: float = 1.0,
        min_fit_clients: int = 2,
        min_available_clients: int = 2,
        min_evaluate_clients: int = 2,
        on_round_metrics=None,
        on_round_eval_metrics=None,
    ) -> None:
        super().__init__()
        self.use_fhe = use_fhe
        self.layer_shapes = layer_shapes
        self.fraction_fit = fraction_fit
        self.min_fit_clients = min_fit_clients
        self.min_available_clients = min_available_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.on_round_metrics = on_round_metrics
        # Called with the HELD-OUT test metrics of the aggregated global model
        # (federated evaluation), so logs report test, not training, accuracy.
        self.on_round_eval_metrics = on_round_eval_metrics

        self.public_context = None
        if self.use_fhe:
            self.public_context = cu.load_context(public_context_path)

        # Bytes transferred this round (for the bandwidth/payload benchmark).
        self.last_round_bytes_sent = 0
        self.last_round_bytes_plaintext_equiv = 0

        # Holds the most recently aggregated ENCRYPTED global model (list of
        # serialized CKKS layer bytes), so configure_fit/configure_evaluate
        # can hand it to clients via FitIns/EvaluateIns.config on the *next*
        # round. None until round 1's aggregate_fit has run.
        self._latest_encrypted_layers: Optional[List[bytes]] = None

    # ------------------------------------------------------------------
    # Required Strategy interface
    # ------------------------------------------------------------------

    def initialize_parameters(self, client_manager: ClientManager) -> Optional[Parameters]:
        # Real initial weights are set by the first client that reports in;
        # returning None lets Flower ask clients for their own init on round 1.
        return None

    def configure_fit(self, server_round: int, parameters: Parameters,
                       client_manager: ClientManager) -> List[Tuple[ClientProxy, FitIns]]:
        sample_size = max(self.min_fit_clients, int(len(client_manager.all()) * self.fraction_fit))
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=self.min_fit_clients)

        config: Dict[str, Scalar] = {"server_round": server_round, "use_fhe": self.use_fhe}
        if self.use_fhe and self._latest_encrypted_layers is not None:
            # Hand clients the ENCRYPTED aggregated global model from the
            # previous round so they can decrypt it locally and continue
            # training from it. The server itself never touches plaintext.
            config["n_layers"] = len(self._latest_encrypted_layers)
            for i, layer_bytes in enumerate(self._latest_encrypted_layers):
                config[f"enc_layer_{i}"] = layer_bytes

        fit_ins = FitIns(parameters, config)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        total_examples = sum(fit_res.num_examples for _, fit_res in results)
        weights_fraction = [fit_res.num_examples / total_examples for _, fit_res in results]

        bytes_sent_encrypted = 0
        bytes_sent_plaintext_equiv = 0
        agg_start = time.perf_counter()

        if self.use_fhe:
            # -- Secure path: aggregate ciphertexts, server never decrypts --
            per_client_layers = []
            for _, fit_res in results:
                serialized_layers = metrics_to_enc_layers(fit_res.metrics)
                bytes_sent_encrypted += sum(len(b) for b in serialized_layers)
                enc_layers = cu.deserialize_encrypted_layers(self.public_context, serialized_layers)
                per_client_layers.append(enc_layers)

            aggregated_enc = cu.weighted_sum_encrypted(per_client_layers, weights_fraction)
            aggregation_time_ms = (time.perf_counter() - agg_start) * 1000

            serialized_agg = cu.serialize_encrypted_layers(aggregated_enc)
            self._latest_encrypted_layers = serialized_agg  # for next round's configure_fit/evaluate
            agg_metrics = enc_layers_to_metrics(serialized_agg)
            agg_metrics["aggregation_time_ms"] = aggregation_time_ms

            # Plaintext-equivalent size: what the SAME weights would have cost
            # to send if we'd shipped raw float32 arrays instead of ciphertexts.
            for shape in self.layer_shapes:
                bytes_sent_plaintext_equiv += int(np.prod(shape)) * 4  # float32
            bytes_sent_plaintext_equiv *= len(results)

            aggregated_parameters = _DUMMY_PARAMETERS  # real payload is in metrics
        else:
            # -- Plaintext fallback path: ordinary FedAvg for comparison --
            weighted_ndarrays = None
            for (_, fit_res), frac in zip(results, weights_fraction):
                ndarrays = parameters_to_ndarrays(fit_res.parameters)
                bytes_sent_encrypted += sum(arr.nbytes for arr in ndarrays)  # "encrypted" col == plaintext here
                bytes_sent_plaintext_equiv += sum(arr.nbytes for arr in ndarrays)
                scaled = [arr * frac for arr in ndarrays]
                if weighted_ndarrays is None:
                    weighted_ndarrays = scaled
                else:
                    weighted_ndarrays = [a + b for a, b in zip(weighted_ndarrays, scaled)]

            aggregation_time_ms = (time.perf_counter() - agg_start) * 1000
            aggregated_parameters = ndarrays_to_parameters(weighted_ndarrays)
            agg_metrics = {"aggregation_time_ms": aggregation_time_ms}

        self.last_round_bytes_sent = bytes_sent_encrypted
        self.last_round_bytes_plaintext_equiv = bytes_sent_plaintext_equiv
        agg_metrics["bytes_sent_encrypted"] = bytes_sent_encrypted
        agg_metrics["bytes_sent_plaintext_equiv"] = bytes_sent_plaintext_equiv

        # Aggregate client-reported train metrics (accuracy/loss/F1/timings)
        # for logging -- simple weighted average by num_examples.
        fit_metric_keys = [
            k for k, v in results[0][1].metrics.items()
            if isinstance(v, (int, float)) and not k.startswith("enc_layer")
            and k not in ("n_layers",)
        ]
        for key in fit_metric_keys:
            values = [fit_res.metrics.get(key, 0.0) for _, fit_res in results]
            agg_metrics[f"avg_{key}"] = float(np.average(values, weights=weights_fraction))

        if self.on_round_metrics is not None:
            self.on_round_metrics(server_round, dict(agg_metrics))

        return aggregated_parameters, agg_metrics

    def configure_evaluate(self, server_round: int, parameters: Parameters,
                            client_manager: ClientManager) -> List[Tuple[ClientProxy, "EvaluateIns"]]:
        from flwr.common import EvaluateIns
        sample_size = max(self.min_evaluate_clients, int(len(client_manager.all()) * self.fraction_fit))
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=self.min_evaluate_clients)
        config: Dict[str, Scalar] = {"server_round": server_round, "use_fhe": self.use_fhe}
        if self.use_fhe and self._latest_encrypted_layers is not None:
            config["n_layers"] = len(self._latest_encrypted_layers)
            for i, layer_bytes in enumerate(self._latest_encrypted_layers):
                config[f"enc_layer_{i}"] = layer_bytes
        evaluate_ins = EvaluateIns(parameters, config)
        return [(client, evaluate_ins) for client in clients]

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List,
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        if not results:
            return None, {}

        total_examples = sum(r.num_examples for _, r in results)
        weighted_loss = sum(r.loss * r.num_examples for _, r in results) / total_examples
        weighted_acc = sum(r.metrics.get("accuracy", 0.0) * r.num_examples for _, r in results) / total_examples

        agg_metrics: Dict[str, Scalar] = {"accuracy": weighted_acc}
        for class_idx in range(3):
            key = f"f1_class_{class_idx}"
            vals = [r.metrics.get(key, 0.0) for _, r in results]
            weights = [r.num_examples for _, r in results]
            agg_metrics[key] = float(np.average(vals, weights=weights))

        if self.on_round_eval_metrics is not None:
            self.on_round_eval_metrics(server_round, {"loss": weighted_loss, **agg_metrics})

        return weighted_loss, agg_metrics

    def evaluate(self, server_round: int, parameters: Parameters):
        # We rely on federated (client-side) evaluation via aggregate_evaluate
        # instead of a centralized server-side evaluate function, since the
        # server (especially in FHE mode) never holds decrypted weights.
        return None
