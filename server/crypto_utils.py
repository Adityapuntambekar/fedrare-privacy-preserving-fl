"""
TenSEAL CKKS homomorphic-encryption helpers shared by the hospital clients and
the FL server.

CKKS (Cheon-Kim-Kim-Song) is an approximate homomorphic encryption scheme that
supports addition and multiplication directly on encrypted floating-point
vectors. That's exactly what we need for secure aggregation: each hospital
encrypts its locally-trained model weights, and the server can compute a
*weighted average of ciphertexts* (scalar-multiply by a plaintext weight,
then add) WITHOUT ever decrypting anything. Only clients (who hold the secret
key) can decrypt the final aggregated result.

Key management simplification (see README "Known limitations"): for this
research/demo project, a single shared CKKS context containing the secret key
is generated once and distributed to every hospital client. This lets every
client decrypt the aggregated global model at the end of each round. In a real
production deployment the secret key must NEVER be given to the server, and
ideally not even shared identically across all clients -- see README for what
a production system would do differently (threshold/multi-key HE, or a
separate trusted key-holder service).
"""

import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import tenseal as ts

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_DIR = os.path.join(os.path.dirname(THIS_DIR), "keys")

CONTEXT_WITH_SECRET_PATH = os.path.join(KEYS_DIR, "ckks_context_secret.bin")
CONTEXT_PUBLIC_PATH = os.path.join(KEYS_DIR, "ckks_context_public.bin")
SHAPES_PATH = os.path.join(KEYS_DIR, "layer_shapes.pkl")

# CKKS parameters as specified by the project brief: 8192-degree polynomial
# ring, a 4-part coefficient modulus chain [60,40,40,60] (gives 2 levels of
# multiplicative depth headroom, plenty for our sum + scalar-multiply
# aggregation which only needs 1 multiplicative level), and a 2^40 global
# scale for encoding precision.
POLY_MODULUS_DEGREE = 8192
COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]
GLOBAL_SCALE = 2 ** 40


# Number of real-valued slots in one CKKS ciphertext (poly_modulus_degree / 2).
# The whole 3,331-parameter model fits in a single ciphertext.
SLOTS_PER_CIPHERTEXT = POLY_MODULUS_DEGREE // 2

# "model": pack the whole flattened model into as few ciphertexts as possible
#          (1 for this model) -- the default, ~6x smaller payloads.
# "layer": one ciphertext per weight tensor (the original design, kept so the
#          benchmark can show the difference).
DEFAULT_PACKING = "model"


def create_context() -> ts.Context:
    """Create a brand-new CKKS context.

    No Galois (rotation) keys are generated: secure aggregation only needs
    ciphertext addition and plaintext-scalar multiplication, neither of which
    uses rotations. Leaving them out shrinks the server's public context from
    ~34 MB to well under 1 MB and avoids shipping key material nobody uses.
    """
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=COEFF_MOD_BIT_SIZES,
    )
    context.global_scale = GLOBAL_SCALE
    return context


def save_context(context: ts.Context, path: str, save_secret_key: bool) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serialized = context.serialize(save_secret_key=save_secret_key)
    with open(path, "wb") as f:
        f.write(serialized)


def load_context(path: str) -> ts.Context:
    with open(path, "rb") as f:
        data = f.read()
    return ts.context_from(data)


def save_layer_shapes(shapes: List[Tuple[int, ...]]) -> None:
    os.makedirs(KEYS_DIR, exist_ok=True)
    with open(SHAPES_PATH, "wb") as f:
        pickle.dump(shapes, f)


def load_layer_shapes() -> List[Tuple[int, ...]]:
    with open(SHAPES_PATH, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# Flatten / unflatten helpers
# --------------------------------------------------------------------------

def flatten_weights(weights: List[np.ndarray]) -> Tuple[np.ndarray, List[Tuple[int, ...]]]:
    """Flatten a list of numpy arrays (one per model layer) into a single 1-D
    vector, remembering each layer's original shape so it can be reconstructed
    later. Used by the default "model" packing in encrypt_weights.
    """
    shapes = [w.shape for w in weights]
    flat = np.concatenate([w.flatten() for w in weights])
    return flat, shapes


def unflatten_weights(flat: np.ndarray, shapes: List[Tuple[int, ...]]) -> List[np.ndarray]:
    weights = []
    idx = 0
    for shape in shapes:
        size = int(np.prod(shape))
        weights.append(flat[idx:idx + size].reshape(shape))
        idx += size
    return weights


# --------------------------------------------------------------------------
# Encrypt / decrypt a full set of model weights (list of per-layer arrays)
# --------------------------------------------------------------------------

def encrypt_weights(context: ts.Context, weights: List[np.ndarray],
                    packing: str = DEFAULT_PACKING) -> List[ts.CKKSVector]:
    """Encrypt a model's weights into a list of CKKS ciphertexts.

    packing="model" (default): flatten the whole model into one vector and cut
        it into chunks of SLOTS_PER_CIPHERTEXT values. Every ciphertext costs
        the same number of bytes no matter how many slots are filled, so
        filling slots densely is what keeps the payload small: this model
        (3,331 parameters, 4,096 slots) travels as ONE ciphertext instead of 6.
    packing="layer": one ciphertext per weight tensor (original design).

    The server-side aggregation is identical either way: it averages the i-th
    ciphertext of every client, whatever that ciphertext contains.
    """
    if packing == "layer":
        chunks = [layer.ravel() for layer in weights]
    elif packing == "model":
        flat, _ = flatten_weights(weights)
        chunks = [flat[i:i + SLOTS_PER_CIPHERTEXT]
                  for i in range(0, flat.size, SLOTS_PER_CIPHERTEXT)]
    else:
        raise ValueError(f"unknown packing {packing!r}")
    return [ts.ckks_vector(context, c.astype(np.float64).tolist()) for c in chunks]


def decrypt_weights(encrypted_chunks: List[ts.CKKSVector],
                    shapes: List[Tuple[int, ...]],
                    packing: str = DEFAULT_PACKING) -> List[np.ndarray]:
    """Decrypt ciphertexts produced by encrypt_weights and restore layer shapes."""
    if packing == "layer":
        return [np.array(enc.decrypt(), dtype=np.float32)[:int(np.prod(shape))].reshape(shape)
                for enc, shape in zip(encrypted_chunks, shapes)]
    if packing == "model":
        flat = np.concatenate([np.array(enc.decrypt(), dtype=np.float32)
                               for enc in encrypted_chunks])
        return unflatten_weights(flat, shapes)
    raise ValueError(f"unknown packing {packing!r}")


# --------------------------------------------------------------------------
# Serialization helpers (so encrypted layers can travel as Flower metrics /
# bytes payloads between client <-> server)
# --------------------------------------------------------------------------

def serialize_encrypted_layers(encrypted_layers: List[ts.CKKSVector]) -> List[bytes]:
    return [layer.serialize() for layer in encrypted_layers]


def deserialize_encrypted_layers(context: ts.Context,
                                  serialized_layers: List[bytes]) -> List[ts.CKKSVector]:
    return [ts.ckks_vector_from(context, data) for data in serialized_layers]


# --------------------------------------------------------------------------
# Homomorphic weighted aggregation (server-side, NEVER sees plaintext)
# --------------------------------------------------------------------------

def weighted_sum_encrypted(
    layer_lists: List[List[ts.CKKSVector]],
    weights_fraction: List[float],
) -> List[ts.CKKSVector]:
    """Compute a weighted average of encrypted per-client weight vectors.

    CKKS supports plaintext-scalar multiplication of a ciphertext, and
    ciphertext + ciphertext addition, both WITHOUT decryption. So:

        aggregated_layer = sum_i ( encrypted_layer_i * (n_i / n_total) )

    is exactly a weighted average, computed entirely on ciphertexts. This is
    the core "secure aggregation" operation: the server calls this function
    but never has the secret key, so it cannot decrypt anything it touches.

    Args:
        layer_lists: layer_lists[client_idx][layer_idx] = encrypted layer.
        weights_fraction: per-client weight (n_i / n_total), summing to ~1.0.
    Returns:
        One list of aggregated encrypted layers (same layer structure as input).
    """
    n_clients = len(layer_lists)
    n_layers = len(layer_lists[0])
    aggregated = []

    for layer_idx in range(n_layers):
        # Start from the first client's layer scaled by its weight ...
        agg_layer = layer_lists[0][layer_idx] * weights_fraction[0]
        # ... then homomorphically add each subsequent client's scaled layer.
        for client_idx in range(1, n_clients):
            scaled = layer_lists[client_idx][layer_idx] * weights_fraction[client_idx]
            agg_layer = agg_layer + scaled
        aggregated.append(agg_layer)

    return aggregated
