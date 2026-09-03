"""
Hospital Flower client: loads one hospital's local, private data partition,
trains the shared MLP locally for a few epochs, then reports its update back
to the server -- ENCRYPTED with TenSEAL CKKS so the server never sees
plaintext weights (unless run with --no-fhe, for benchmarking).

Two ways to run a hospital client:
  1. Flower simulation (`flwr run .` or `start_simulation` in
     results/run_benchmark.py) -- many virtual clients in one process, used
     for fast experimentation and the benchmark script.
  2. As a standalone OS process pointed at a real server address, e.g.:
       python hospital_node/client_app.py --hospital-id 1 \
           --server-address fl-server:8080
     This is exactly how each `hospital-N` Docker container in
     docker/docker-compose.yml launches its client.
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))

from hospital_node.model import CirrhosisMLP, get_weights, set_weights
from hospital_node.task import load_hospital_data, train, test
import crypto_utils as cu

from flwr.client import NumPyClient, ClientApp, start_client
from flwr.common import Context


DEFAULT_LOCAL_EPOCHS = 3
DEFAULT_LR = 0.01


class HospitalClient(NumPyClient):
    """A single hospital's Flower client.

    `use_fhe=True` (default): encrypts its weight update with the shared CKKS
    context before sending it to the server, and decrypts the aggregated
    global model it receives back. `use_fhe=False`: ordinary plaintext
    FedAvg, used only for the benchmark comparison.
    """

    def __init__(self, hospital_id: int, use_fhe: bool = True,
                 local_epochs: int = DEFAULT_LOCAL_EPOCHS,
                 secret_context_path: str = None):
        self.hospital_id = hospital_id
        self.use_fhe = use_fhe
        self.local_epochs = local_epochs

        self.model = CirrhosisMLP()
        self.train_loader, self.test_loader, self.n_train, self.n_test = \
            load_hospital_data(hospital_id)

        self.secret_context = None
        if self.use_fhe:
            path = secret_context_path or cu.CONTEXT_WITH_SECRET_PATH
            self.secret_context = cu.load_context(path)

    # -- Flower NumPyClient interface --------------------------------

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return get_weights(self.model)

    def fit(self, parameters: List[np.ndarray], config: Dict
            ) -> Tuple[List[np.ndarray], int, Dict]:
        server_round = config.get("server_round", 0)

        # --- 1. Load the (decrypted, if FHE) global model from the server ---
        if self.use_fhe and server_round > 1:
            # From round 2 onward, `parameters` is a dummy placeholder; the
            # real aggregated global model arrives ENCRYPTED inside `config`
            # (Flower's FitIns.config also allows bytes values), which we
            # decrypt locally with our secret key before continuing training.
            decrypt_start = time.perf_counter()
            serialized_layers = _extract_enc_layers_from_config(config)
            enc_layers = cu.deserialize_encrypted_layers(self.secret_context, serialized_layers)
            shapes = [w.shape for w in get_weights(self.model)]
            decrypted = cu.decrypt_weights(enc_layers, shapes)
            decrypt_time_ms = (time.perf_counter() - decrypt_start) * 1000
            set_weights(self.model, decrypted)
        else:
            decrypt_time_ms = 0.0
            set_weights(self.model, parameters)

        # --- 2. Train locally on this hospital's PRIVATE data -------------
        train(self.model, self.train_loader, epochs=self.local_epochs, lr=DEFAULT_LR)

        # --- 3. Evaluate locally (reported as training-round metrics) -----
        train_loss, train_acc, train_f1 = test(self.model, self.train_loader)

        updated_weights = get_weights(self.model)

        # --- 4. Encrypt before sending (the whole point of this project) --
        metrics: Dict = {
            "accuracy": train_acc,
            "loss": train_loss,
            "hospital_id": self.hospital_id,
            **train_f1,
        }

        if self.use_fhe:
            encrypt_start = time.perf_counter()
            enc_layers = cu.encrypt_weights(self.secret_context, updated_weights)
            serialized = cu.serialize_encrypted_layers(enc_layers)
            encrypt_time_ms = (time.perf_counter() - encrypt_start) * 1000

            metrics["n_layers"] = len(serialized)
            for i, layer_bytes in enumerate(serialized):
                metrics[f"enc_layer_{i}"] = layer_bytes
            metrics["encryption_time_ms"] = encrypt_time_ms
            metrics["decryption_time_ms"] = decrypt_time_ms

            # Return a tiny dummy array as `parameters` -- the real payload
            # travels via `metrics` above so the server only ever handles
            # ciphertext bytes, never plaintext floats.
            dummy = [np.zeros(1, dtype=np.float32)]
            return dummy, self.n_train, metrics
        else:
            metrics["encryption_time_ms"] = 0.0
            metrics["decryption_time_ms"] = 0.0
            return updated_weights, self.n_train, metrics

    def evaluate(self, parameters: List[np.ndarray], config: Dict
                 ) -> Tuple[float, int, Dict]:
        server_round = config.get("server_round", 0)

        if self.use_fhe:
            serialized_layers = _extract_enc_layers_from_config(config)
            if serialized_layers is not None:
                enc_layers = cu.deserialize_encrypted_layers(self.secret_context, serialized_layers)
                shapes = [w.shape for w in get_weights(self.model)]
                decrypted = cu.decrypt_weights(enc_layers, shapes)
                set_weights(self.model, decrypted)
            # else: keep whatever weights the model already has from fit()
        else:
            if parameters and parameters[0].size > 1:
                set_weights(self.model, parameters)

        loss, accuracy, f1_dict = test(self.model, self.test_loader)
        metrics = {"accuracy": accuracy, "hospital_id": self.hospital_id, **f1_dict}
        return loss, self.n_test, metrics


def _extract_enc_layers_from_config(config: Dict):
    """Helper: pull serialized CKKS layer bytes out of a FitIns/EvaluateIns
    config dict, if present (see server/strategy.py for how they're packed)."""
    if "n_layers" not in config:
        return None
    n_layers = int(config["n_layers"])
    return [config[f"enc_layer_{i}"] for i in range(n_layers)]


# --------------------------------------------------------------------------
# Flower ClientApp factory (used by `flwr run .` simulation and by the
# simulation helper in results/run_benchmark.py)
# --------------------------------------------------------------------------

def client_fn(context: Context) -> NumPyClient:
    """Instantiate the right hospital's client based on the simulation's
    partition-id, as assigned by Flower's simulation engine."""
    partition_id = context.node_config.get("partition-id", 0)
    hospital_id = int(partition_id) + 1  # hospital_1..hospital_4 (1-indexed dirs)
    use_fhe = bool(context.run_config.get("use-fhe", True))
    local_epochs = int(context.run_config.get("local-epochs", DEFAULT_LOCAL_EPOCHS))
    client = HospitalClient(hospital_id, use_fhe=use_fhe, local_epochs=local_epochs)
    return client.to_client()


app = ClientApp(client_fn=client_fn)


# --------------------------------------------------------------------------
# Standalone process entrypoint, e.g. for the Docker multi-hospital deployment:
#   python hospital_node/client_app.py --hospital-id 1 --server-address fl-server:8080
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run one hospital's Flower client as a standalone process.")
    parser.add_argument("--hospital-id", type=int, required=True, help="1..4")
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--no-fhe", action="store_true", help="Disable homomorphic encryption (plaintext FedAvg)")
    parser.add_argument("--local-epochs", type=int, default=DEFAULT_LOCAL_EPOCHS)
    args = parser.parse_args()

    use_fhe = not args.no_fhe
    print(f"[hospital_{args.hospital_id}] Starting standalone client. "
          f"server={args.server_address} use_fhe={use_fhe}")

    client = HospitalClient(args.hospital_id, use_fhe=use_fhe, local_epochs=args.local_epochs)
    start_client(server_address=args.server_address, client=client.to_client())


if __name__ == "__main__":
    main()
