"""
Shared "task" helpers used by every hospital's Flower client: loading a
hospital's local CSV partition into PyTorch tensors/DataLoaders, and the local
train/test loop. Keeping this logic out of client_app.py mirrors the standard
Flower project layout (task.py = ML logic, client_app.py = Flower plumbing).
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

from hospital_node.model import CirrhosisMLP, N_CLASSES

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARTITIONS_DIR = os.path.join(os.path.dirname(THIS_DIR), "data", "partitions")

FEATURE_COLUMNS = [
    "Drug", "Age", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema",
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos", "SGOT",
    "Tryglicerides", "Platelets", "Prothrombin", "Stage",
]
TARGET_COLUMN = "Status"


def load_hospital_data(hospital_id: int, batch_size: int = 16
                        ) -> Tuple[DataLoader, DataLoader, int, int]:
    """Load hospital_{hospital_id}'s train/test CSVs into DataLoaders.

    Returns (train_loader, test_loader, n_train, n_test).
    """
    hosp_dir = os.path.join(PARTITIONS_DIR, f"hospital_{hospital_id}")
    train_df = pd.read_csv(os.path.join(hosp_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(hosp_dir, "test.csv"))

    def to_tensors(df: pd.DataFrame):
        x = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float32)
        y = torch.tensor(df[TARGET_COLUMN].values, dtype=torch.long)
        return TensorDataset(x, y)

    train_ds = to_tensors(train_df)
    test_ds = to_tensors(test_df)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, len(train_ds), len(test_ds)


def train(model: nn.Module, train_loader: DataLoader, epochs: int,
          lr: float = 0.01, device: str = "cpu") -> None:
    """Local training loop run by a hospital client for a few epochs per round."""
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()


def test(model: nn.Module, test_loader: DataLoader, device: str = "cpu"
          ) -> Tuple[float, float, dict]:
    """Evaluate on a hospital's local test set.

    Returns (avg_loss, accuracy, per_class_f1_dict).
    Per-class F1 matters here because the target classes are imbalanced
    (C >> D >> CL), so accuracy alone can be misleading -- a model could get
    decent accuracy while completely failing the rare CL class.
    """
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * x.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())

    n = len(all_labels)
    avg_loss = total_loss / max(n, 1)
    accuracy = accuracy_score(all_labels, all_preds) if n else 0.0

    f1_per_class = f1_score(
        all_labels, all_preds, labels=list(range(N_CLASSES)),
        average=None, zero_division=0,
    )
    f1_dict = {f"f1_class_{i}": float(f1_per_class[i]) for i in range(N_CLASSES)}

    return float(avg_loss), float(accuracy), f1_dict
