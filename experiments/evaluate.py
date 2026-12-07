"""
FedRare evaluation harness: does federation help, and what does encryption cost?

For every repeat (a different train/test split seed) this script trains and
evaluates the methods below under an identical MAXIMUM budget (12 rounds x 3
local epochs = 36 passes over the local data). Each hospital's training
patients are further split 80/20 into fit/validation; every method keeps the
checkpoint (epoch or round) with the lowest validation loss -- for federated
methods the validation loss is computed by each hospital on its own
validation patients and only the scalar is shared. Test patients are never
used for any choice.

  local         each hospital trains alone on its own patients
  central       all training patients pooled in one place (privacy-violating
                upper bound -- what federation tries to approach)
  fedavg        plaintext federated averaging
  fedavg_ckks   federated averaging where every update is CKKS-encrypted and
                the server aggregates ciphertexts only (FedRare)
  mayo          the Mayo PBC risk score (Dickson et al., 1989), the clinical
                standard -- no training, used for the death-prediction AUROC

fedavg and fedavg_ckks start from the same initial weights and see the same
mini-batches, so any difference between them is caused purely by CKKS
approximation error.

The federated loop here runs in-process (no Flower/Ray), using the exact same
model, local training function, preprocessing and crypto code as the Flower
deployment in run_simulation.py / docker/, so that many repeats are cheap.

Metrics are computed on the pooled held-out test patients of all four
hospitals and per hospital:
  auroc_death   one-vs-rest AUROC of P(death)  (primary clinical endpoint)
  macro_f1      3-class macro-F1 (C / CL / D)
  accuracy      3-class accuracy

Run: python experiments/evaluate.py --repeats 10
Outputs in results/evaluation/.
"""

import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "server"), os.path.join(ROOT, "data")]

import crypto_utils as cu  # noqa: E402
import preprocess as P  # noqa: E402
from hospital_node.model import CirrhosisMLP, get_weights, set_weights  # noqa: E402
from hospital_node.task import train as local_train  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "evaluation")
DEATH = 2  # class index of Status == D


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_loader(df: pd.DataFrame, shuffle: bool, batch_size: int = 16) -> DataLoader:
    x = torch.tensor(df[P.FEATURE_COLUMNS].values, dtype=torch.float32)
    y = torch.tensor(df[P.TARGET_COLUMN].values, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def predict_proba(model: torch.nn.Module, df: pd.DataFrame) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(df[P.FEATURE_COLUMNS].values, dtype=torch.float32)
        return torch.softmax(model(x), dim=1).numpy()


def mayo_risk_score(raw: pd.DataFrame) -> np.ndarray:
    """Mayo PBC model (Dickson et al., Hepatology 1989):
    R = 0.871 ln(bilirubin mg/dL) - 2.53 ln(albumin g/dL) + 0.039 age(years)
        + 2.38 ln(prothrombin time s) + 0.859 edema   (edema 0 / 0.5 / 1)"""
    edema = raw["Edema"].map({0: 0.0, 1: 0.5, 2: 1.0}).to_numpy()
    return (0.871 * np.log(raw["Bilirubin"].to_numpy())
            - 2.53 * np.log(raw["Albumin"].to_numpy())
            + 0.039 * raw["Age"].to_numpy() / 365.25
            + 2.38 * np.log(raw["Prothrombin"].to_numpy())
            + 0.859 * edema)


def metrics(y: np.ndarray, proba: np.ndarray) -> dict:
    out = {"auroc_death": np.nan, "macro_f1": np.nan, "accuracy": np.nan}
    if len(np.unique(y == DEATH)) == 2:
        out["auroc_death"] = roc_auc_score(y == DEATH, proba[:, DEATH])
    if proba.ndim == 2 and proba.shape[1] == 3:
        pred = proba.argmax(1)
        out["macro_f1"] = f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
        out["accuracy"] = accuracy_score(y, pred)
    return out


def val_loss(model: torch.nn.Module, df: pd.DataFrame) -> float:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(df[P.FEATURE_COLUMNS].values, dtype=torch.float32)
        y = torch.tensor(df[P.TARGET_COLUMN].values, dtype=torch.long)
        return float(torch.nn.functional.cross_entropy(model(x), y))


def split_fit_val(train_df: pd.DataFrame, seed: int):
    from sklearn.model_selection import train_test_split
    try:
        return train_test_split(train_df, test_size=0.2, random_state=seed,
                                stratify=train_df[P.TARGET_COLUMN])
    except ValueError:
        return train_test_split(train_df, test_size=0.2, random_state=seed)


def train_early_stopped(model, fit_df, val_df, max_epochs, lr):
    """Single-site training with one persistent Adam optimiser; keeps the
    epoch with the lowest validation loss. Returns the chosen epoch."""
    loader = to_loader(fit_df, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = (val_loss(model, val_df), 0, copy.deepcopy(model.state_dict()))
    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            opt.step()
        v = val_loss(model, val_df)
        if v < best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return best[1]


def weighted_average(weight_sets, fractions):
    return [sum(f * w[i] for f, w in zip(fractions, weight_sets))
            for i in range(len(weight_sets[0]))]


# ---------------------------------------------------------------------------
# Training methods
# ---------------------------------------------------------------------------

def run_federated(fed, seed, rounds, local_epochs, lr, ckks=None, packing="model"):
    """FedAvg; if ckks=(secret_ctx, public_ctx) every update is encrypted and
    the server averages ciphertexts. Returns (global_model, overhead_rows)."""
    torch.manual_seed(seed)
    global_model = CirrhosisMLP()
    shapes = [w.shape for w in get_weights(global_model)]
    n = np.array([len(h["fit"]) for h in fed], dtype=float)
    fractions = (n / n.sum()).tolist()
    loaders = [to_loader(h["fit"], shuffle=True) for h in fed]
    n_val = np.array([len(h["val"]) for h in fed], dtype=float)
    overhead = []

    def federated_val_loss(weights):
        m = CirrhosisMLP(); set_weights(m, weights)
        return float(np.average([val_loss(m, h["val"]) for h in fed], weights=n_val))

    global_w = get_weights(global_model)
    best = (federated_val_loss(global_w), 0, global_w)
    for rnd in range(1, rounds + 1):
        client_w = []
        for loader in loaders:
            m = CirrhosisMLP()
            set_weights(m, global_w)
            local_train(m, loader, epochs=local_epochs, lr=lr)
            client_w.append(get_weights(m))

        if ckks is None:
            global_w = weighted_average(client_w, fractions)
            v = federated_val_loss(global_w)
            if v < best[0]:
                best = (v, rnd, global_w)
            continue

        secret_ctx, public_ctx = ckks
        t0 = time.perf_counter()
        blobs = [cu.serialize_encrypted_layers(cu.encrypt_weights(secret_ctx, w, packing))
                 for w in client_w]                                   # hospitals
        t1 = time.perf_counter()
        enc = [cu.deserialize_encrypted_layers(public_ctx, b) for b in blobs]
        agg_blob = cu.serialize_encrypted_layers(                      # server
            cu.weighted_sum_encrypted(enc, fractions))
        t2 = time.perf_counter()
        global_w = cu.decrypt_weights(                                 # hospitals
            cu.deserialize_encrypted_layers(secret_ctx, agg_blob), shapes, packing)
        t3 = time.perf_counter()
        overhead.append({
            "round": rnd, "packing": packing,
            "n_ciphertexts": len(blobs[0]),
            "upload_bytes_per_hospital": sum(len(b) for b in blobs[0]),
            "plaintext_bytes_per_hospital": sum(int(np.prod(s)) for s in shapes) * 4,
            "encrypt_ms_per_hospital": (t1 - t0) * 1000 / len(fed),
            "server_aggregate_ms": (t2 - t1) * 1000,
            "decrypt_ms": (t3 - t2) * 1000,
        })
        v = federated_val_loss(global_w)
        if v < best[0]:
            best = (v, rnd, global_w)

    set_weights(global_model, best[2])
    global_model.chosen_round = best[1]
    return global_model, overhead


def run_local(fed, seed, epochs, lr):
    models = []
    for h in fed:
        torch.manual_seed(seed)
        m = CirrhosisMLP()
        m.chosen_epoch = train_early_stopped(m, h["fit"], h["val"], epochs, lr)
        models.append(m)
    return models


def run_central(fed, seed, epochs, lr):
    torch.manual_seed(seed)
    m = CirrhosisMLP()
    fit = pd.concat([h["fit"] for h in fed], ignore_index=True)
    val = pd.concat([h["val"] for h in fed], ignore_index=True)
    m.chosen_epoch = train_early_stopped(m, fit, val, epochs, lr)
    return m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--no-log-labs", action="store_true",
                    help="feed skewed lab values on their raw scale (ablation)")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    secret_ctx = cu.load_context(cu.CONTEXT_WITH_SECRET_PATH)
    public_ctx = cu.load_context(cu.CONTEXT_PUBLIC_PATH)
    raw_df, synthetic = P.load_raw_dataset()
    if synthetic:
        print("[evaluate] WARNING: synthetic fallback data in use")

    total_epochs = args.rounds * args.local_epochs
    rows, overhead_rows, agreement_rows, stopping_rows = [], [], [], []

    for rep in range(args.repeats):
        split_seed = 1000 + rep
        fed = P.build_federation(split_seed, raw_df, secret_ctx, public_ctx,
                                 log_labs=not args.no_log_labs)
        for h in fed:
            h["fit"], h["val"] = split_fit_val(h["train"], split_seed)
        tests = [h["test"] for h in fed]
        pooled_test = pd.concat(tests, ignore_index=True)
        pooled_raw = pd.concat([h["test_raw"] for h in fed], ignore_index=True)
        y_pooled = pooled_test[P.TARGET_COLUMN].to_numpy()

        def record(method, scope, y, proba):
            for k, v in metrics(y, proba).items():
                rows.append({"repeat": rep, "method": method, "scope": scope,
                             "metric": k, "value": v})

        # --- local-only: own site, and generalisation to the other sites ---
        local_models = run_local(fed, rep, total_epochs, args.lr)
        local_pooled_scores = []
        for h, m in enumerate(local_models):
            y_h = tests[h][P.TARGET_COLUMN].to_numpy()
            record("local", f"hospital_{h + 1}", y_h, predict_proba(m, tests[h]))
            others = pd.concat([t for j, t in enumerate(tests) if j != h], ignore_index=True)
            record("local", f"other_sites_of_hospital_{h + 1}",
                   others[P.TARGET_COLUMN].to_numpy(), predict_proba(m, others))
            local_pooled_scores.append(metrics(y_pooled, predict_proba(m, pooled_test)))
        for k in ["auroc_death", "macro_f1", "accuracy"]:  # mean over the 4 local models
            rows.append({"repeat": rep, "method": "local", "scope": "pooled",
                         "metric": k, "value": np.nanmean([s[k] for s in local_pooled_scores])})

        # --- central, fedavg, fedavg_ckks ---
        central = run_central(fed, rep, total_epochs, args.lr)
        fedavg, _ = run_federated(fed, rep, args.rounds, args.local_epochs, args.lr)
        fedckks, oh = run_federated(fed, rep, args.rounds, args.local_epochs, args.lr,
                                    ckks=(secret_ctx, public_ctx), packing="model")
        _, oh_layer = run_federated(fed, rep, args.rounds, args.local_epochs, args.lr,
                                    ckks=(secret_ctx, public_ctx), packing="layer")
        stopping_rows.append({
            "repeat": rep,
            "local_epochs_chosen": ";".join(str(m.chosen_epoch) for m in local_models),
            "central_epoch_chosen": central.chosen_epoch,
            "fedavg_round_chosen": fedavg.chosen_round,
            "fedavg_ckks_round_chosen": fedckks.chosen_round,
        })
        for o in oh + oh_layer:
            overhead_rows.append({"repeat": rep, **o})

        for name, m in [("central", central), ("fedavg", fedavg), ("fedavg_ckks", fedckks)]:
            record(name, "pooled", y_pooled, predict_proba(m, pooled_test))
            for h, t in enumerate(tests):
                record(name, f"hospital_{h + 1}", t[P.TARGET_COLUMN].to_numpy(),
                       predict_proba(m, t))

        # --- Mayo risk score (death AUROC only) ---
        mayo = mayo_risk_score(pooled_raw)
        mayo_proba = np.zeros((len(mayo), 3)); mayo_proba[:, DEATH] = mayo
        rows.append({"repeat": rep, "method": "mayo", "scope": "pooled",
                     "metric": "auroc_death",
                     "value": metrics(y_pooled, mayo_proba)["auroc_death"]})
        for h, t in enumerate(fed):
            s = mayo_risk_score(t["test_raw"]); pr = np.zeros((len(s), 3)); pr[:, DEATH] = s
            rows.append({"repeat": rep, "method": "mayo", "scope": f"hospital_{h + 1}",
                         "metric": "auroc_death",
                         "value": metrics(t["test_raw"][P.TARGET_COLUMN].to_numpy(), pr)["auroc_death"]})

        # --- encryption fidelity: FedAvg vs FedAvg+CKKS on identical runs ---
        p_plain, p_enc = predict_proba(fedavg, pooled_test), predict_proba(fedckks, pooled_test)
        w_diff = max(np.abs(a - b).max() for a, b in
                     zip(get_weights(fedavg), get_weights(fedckks)))
        agreement_rows.append({
            "repeat": rep,
            "max_abs_weight_diff": float(w_diff),
            "max_abs_prob_diff": float(np.abs(p_plain - p_enc).max()),
            "prediction_agreement": float((p_plain.argmax(1) == p_enc.argmax(1)).mean()),
        })

        if rep == 0:
            torch.save(fedckks.state_dict(), os.path.join(out_dir, "fedavg_ckks_model_repeat0.pt"))
            for h, d in enumerate(fed):
                d["train"].assign(hospital=h + 1).to_csv(
                    os.path.join(out_dir, f"_repeat0_train_h{h + 1}.csv"), index=False)
            pooled_test.to_csv(os.path.join(out_dir, "_repeat0_pooled_test.csv"), index=False)

        pooled = pd.DataFrame([r for r in rows if r["repeat"] == rep and r["scope"] == "pooled"
                               and r["metric"] == "auroc_death"])
        print(f"[evaluate] repeat {rep + 1}/{args.repeats} pooled AUROC(death): " +
              ", ".join(f"{r.method}={r.value:.3f}" for r in pooled.itertuples()))

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(out_dir, "per_repeat_metrics.csv"), index=False)
    pd.DataFrame(overhead_rows).to_csv(os.path.join(out_dir, "encryption_overhead.csv"), index=False)
    pd.DataFrame(agreement_rows).to_csv(os.path.join(out_dir, "encryption_fidelity.csv"), index=False)
    pd.DataFrame(stopping_rows).to_csv(os.path.join(out_dir, "early_stopping.csv"), index=False)

    summary = (per.groupby(["scope", "method", "metric"])["value"]
               .agg(mean="mean", sd="std", n="count").reset_index())
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(summary[summary.scope == "pooled"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
