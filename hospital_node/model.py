"""
The shared diagnostic model architecture, used identically by every hospital
client and (in encrypted-parameter form) by the server.

Kept intentionally tiny (a 3-layer MLP) so that:
  - it trains to completion in seconds on CPU,
  - flattening/encrypting/decrypting its weights with TenSEAL is fast enough
    to demo interactively,
  - it's easy for a CS student to read end-to-end.
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn

# 17 clinical features -> 3-class Status prediction (C / CL / D)
N_FEATURES = 17
N_CLASSES = 3


class CirrhosisMLP(nn.Module):
    """A small feed-forward network: 17 -> 64 -> 32 -> 3."""

    def __init__(self, n_features: int = N_FEATURES, n_classes: int = N_CLASSES,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def get_weights(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of numpy arrays (standard Flower convention).

    Order matches model.state_dict() insertion order, which is deterministic
    for a given architecture, so set_weights() can zip them back correctly.
    """
    return [val.detach().cpu().numpy() for val in model.state_dict().values()]


def set_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
    """Load a list of numpy arrays (in state_dict order) back into the model."""
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)


if __name__ == "__main__":
    # quick sanity check
    model = CirrhosisMLP()
    weights = get_weights(model)
    print("Layer shapes:", [w.shape for w in weights])
    total_params = sum(w.size for w in weights)
    print("Total parameters:", total_params)
    set_weights(model, weights)
    print("get/set_weights round-trip OK")
