"""
FedRare app engine: runs a real CKKS-encrypted federation round by round and
serves predictions, using the same preprocessing, model, local training and
crypto code as the research pipeline (data/, hospital_node/, server/).

Roles are kept separate inside one process for the demo:
  hospitals  hold the secret CKKS context, train locally, encrypt, decrypt
  server     holds only the public context and adds ciphertexts
"""

import copy
import math
import os
import sys
import threading
import time
import uuid
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "server"), os.path.join(ROOT, "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

import crypto_utils as cu  # noqa: E402
import preprocess as P  # noqa: E402
from hospital_node.model import CirrhosisMLP, get_weights, set_weights  # noqa: E402
from hospital_node.task import train as local_train  # noqa: E402

DEATH = 2
HOSPITAL_NAMES = ["Hospital 1 · community clinic", "Hospital 2 · regional hospital",
                  "Hospital 3 · teaching hospital", "Hospital 4 · transplant centre"]
FEATURE_INFO = {  # label, unit, kind
    "Age": ("Age", "years", "number"),
    "Sex": ("Sex", "", "choice"),
    "Drug": ("Trial treatment", "", "choice"),
    "Bilirubin": ("Bilirubin", "mg/dL", "number"),
    "Albumin": ("Albumin", "g/dL", "number"),
    "Prothrombin": ("Prothrombin time", "s", "number"),
    "Edema": ("Edema", "", "choice"),
    "Stage": ("Histologic stage", "1–4", "number"),
    "Cholesterol": ("Cholesterol", "mg/dL", "number"),
    "Copper": ("Urine copper", "µg/day", "number"),
    "Alk_Phos": ("Alkaline phosphatase", "U/L", "number"),
    "SGOT": ("AST (SGOT)", "U/mL", "number"),
    "Tryglicerides": ("Triglycerides", "mg/dL", "number"),
    "Platelets": ("Platelets", "×10³/mL", "number"),
    "Ascites": ("Ascites", "", "choice"),
    "Hepatomegaly": ("Hepatomegaly", "", "choice"),
    "Spiders": ("Spider angiomas", "", "choice"),
}
CHOICES = {
    "Sex": [[0, "Female"], [1, "Male"]],
    "Drug": [[0, "Placebo"], [1, "D-penicillamine"]],
    "Edema": [[0, "None"], [1, "Without diuretics / resolved"], [2, "Despite diuretics"]],
    "Ascites": [[0, "No"], [1, "Yes"]],
    "Hepatomegaly": [[0, "No"], [1, "Yes"]],
    "Spiders": [[0, "No"], [1, "Yes"]],
}


def mayo_score(row: Dict[str, float]) -> float:
    """Mayo PBC risk score (Dickson et al., Hepatology 1989). Age in days."""
    edema = {0: 0.0, 1: 0.5, 2: 1.0}[int(row["Edema"])]
    return (0.871 * math.log(row["Bilirubin"]) - 2.53 * math.log(row["Albumin"])
            + 0.039 * row["Age"] / 365.25 + 2.38 * math.log(row["Prothrombin"])
            + 0.859 * edema)


def _auroc(y, p):
    y = np.asarray(y) == DEATH
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


class FederationEngine:
    def __init__(self, split_seed: int = 1000):
        self.secret_ctx = cu.load_context(cu.CONTEXT_WITH_SECRET_PATH)
        self.public_ctx = cu.load_context(cu.CONTEXT_PUBLIC_PATH)
        self.raw_df, self.synthetic = P.load_raw_dataset()
        self.fed, self.stats = P.build_federation(
            split_seed, self.raw_df, self.secret_ctx, self.public_ctx, return_stats=True)
        for h in self.fed:
            try:
                h["fit"], h["val"] = train_test_split(
                    h["train"], test_size=0.2, random_state=split_seed,
                    stratify=h["train"][P.TARGET_COLUMN])
            except ValueError:
                h["fit"], h["val"] = train_test_split(h["train"], test_size=0.2,
                                                      random_state=split_seed)
        self.pooled_test = pd.concat([h["test"] for h in self.fed], ignore_index=True)
        train_all = pd.concat([h["train"] for h in self.fed], ignore_index=True)
        self.reference = train_all[P.FEATURE_COLUMNS].mean()  # attribution baseline
        enc = P.encode(self.raw_df)
        self.hospital_frames = P.assign_hospitals(enc)
        complete = self.raw_df.dropna(subset=["Bilirubin", "Albumin", "Prothrombin", "Edema"])
        e = P.encode(complete)
        self.cohort_mayo = sorted(mayo_score(r) for r in e.to_dict("records"))
        self.defaults = {c: float(enc[c].median()) for c in P.FEATURE_COLUMNS}
        self.lock = threading.Lock()
        self.jobs: Dict[str, dict] = {}
        self.model: Optional[CirrhosisMLP] = None
        self.model_info: dict = {}
        job = self.start_job(rounds=12, local_epochs=3, encrypted=True, background=False)
        self.last_run = job

    # ------------------------------------------------------------------ data
    def hospital_summaries(self) -> List[dict]:
        out = []
        for i, (df, name) in enumerate(zip(self.hospital_frames, HOSPITAL_NAMES)):
            st = df["Stage"].value_counts().reindex([1.0, 2.0, 3.0, 4.0]).fillna(0)
            oc = df[P.TARGET_COLUMN].value_counts().reindex([0, 1, 2]).fillna(0)
            out.append({
                "id": i + 1, "name": name, "patients": int(len(df)),
                "train": int(len(self.fed[i]["train"])), "test": int(len(self.fed[i]["test"])),
                "stage_counts": [int(v) for v in st.values],
                "outcome_counts": {"alive": int(oc[0]), "transplant": int(oc[1]), "died": int(oc[2])},
                "median_age_years": round(float(df["Age"].median()) / 365.25, 1),
                "median_bilirubin": round(float(df["Bilirubin"].median()), 2),
            })
        return out

    # ------------------------------------------------------------ federation
    def start_job(self, rounds=12, local_epochs=3, encrypted=True, background=True) -> dict:
        job = {"id": uuid.uuid4().hex[:8], "rounds": rounds, "local_epochs": local_epochs,
               "encrypted": encrypted, "status": "running", "log": [], "started": time.time()}
        self.jobs[job["id"]] = job
        if background:
            threading.Thread(target=self._run, args=(job,), daemon=True).start()
        else:
            self._run(job)
        return job

    def _val_loss(self, weights) -> float:
        m = CirrhosisMLP(); set_weights(m, weights); m.eval()
        losses, ns = [], []
        with torch.no_grad():
            for h in self.fed:
                x = torch.tensor(h["val"][P.FEATURE_COLUMNS].values, dtype=torch.float32)
                y = torch.tensor(h["val"][P.TARGET_COLUMN].values, dtype=torch.long)
                losses.append(float(torch.nn.functional.cross_entropy(m(x), y)))
                ns.append(len(y))
        return float(np.average(losses, weights=ns))

    def _probs(self, weights, df) -> np.ndarray:
        m = CirrhosisMLP(); set_weights(m, weights); m.eval()
        with torch.no_grad():
            x = torch.tensor(df[P.FEATURE_COLUMNS].values, dtype=torch.float32)
            return torch.softmax(m(x), 1).numpy()

    def _run(self, job: dict) -> None:
        try:
            torch.manual_seed(0)
            gw = get_weights(CirrhosisMLP())
            shapes = [w.shape for w in gw]
            n = np.array([len(h["fit"]) for h in self.fed], float)
            frac = (n / n.sum()).tolist()
            loaders = [torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
                torch.tensor(h["fit"][P.FEATURE_COLUMNS].values, dtype=torch.float32),
                torch.tensor(h["fit"][P.TARGET_COLUMN].values, dtype=torch.long)),
                batch_size=16, shuffle=True) for h in self.fed]
            best = (self._val_loss(gw), 0, gw)
            y_test = self.pooled_test[P.TARGET_COLUMN].to_numpy()
            for rnd in range(1, job["rounds"] + 1):
                hospitals, blobs, client_w = [], [], []
                for i, loader in enumerate(loaders):
                    m = CirrhosisMLP(); set_weights(m, gw)
                    t0 = time.perf_counter()
                    local_train(m, loader, epochs=job["local_epochs"], lr=0.01)
                    t1 = time.perf_counter()
                    w = get_weights(m)
                    entry = {"id": i + 1, "train_ms": round((t1 - t0) * 1000, 1),
                             "plaintext_bytes": int(sum(a.size for a in w) * 4)}
                    if job["encrypted"]:
                        b = cu.serialize_encrypted_layers(cu.encrypt_weights(self.secret_ctx, w))
                        t2 = time.perf_counter()
                        blobs.append(b)
                        entry.update({"encrypt_ms": round((t2 - t1) * 1000, 1),
                                      "upload_bytes": int(sum(map(len, b))),
                                      "ciphertext_preview": b[0][4096:4096 + 64].hex()})
                    else:
                        client_w.append(w)
                        entry.update({"encrypt_ms": 0.0, "upload_bytes": entry["plaintext_bytes"],
                                      "ciphertext_preview": ""})
                    hospitals.append(entry)
                t3 = time.perf_counter()
                if job["encrypted"]:
                    enc = [cu.deserialize_encrypted_layers(self.public_ctx, b) for b in blobs]
                    agg = cu.serialize_encrypted_layers(cu.weighted_sum_encrypted(enc, frac))
                    t4 = time.perf_counter()
                    gw = cu.decrypt_weights(cu.deserialize_encrypted_layers(self.secret_ctx, agg),
                                            shapes)
                    agg_preview = agg[0][4096:4096 + 64].hex()
                else:
                    gw = [sum(f * w[k] for f, w in zip(frac, client_w)) for k in range(len(shapes))]
                    t4 = time.perf_counter(); agg_preview = ""
                v = self._val_loss(gw)
                if v < best[0]:
                    best = (v, rnd, gw)
                auroc = _auroc(y_test, self._probs(gw, self.pooled_test)[:, DEATH])
                with self.lock:
                    job["log"].append({
                        "round": rnd, "hospitals": hospitals,
                        "server_aggregate_ms": round((t4 - t3) * 1000, 1),
                        "aggregate_preview": agg_preview,
                        "val_loss": round(v, 4), "test_auroc": round(auroc, 4),
                        "best_round": best[1],
                    })
            model = CirrhosisMLP(); set_weights(model, best[2]); model.eval()
            with self.lock:
                self.model = model
                self.model_info = {
                    "job": job["id"], "encrypted": job["encrypted"],
                    "chosen_round": best[1],
                    "test_auroc": round(_auroc(y_test, self._probs(best[2], self.pooled_test)[:, DEATH]), 4),
                    "trained_at": time.strftime("%Y-%m-%d %H:%M"),
                }
                job["status"] = "done"
                job["model"] = self.model_info
        except Exception as exc:  # surfaced to the UI
            job["status"] = "failed"; job["error"] = repr(exc)

    # ------------------------------------------------------------ prediction
    def transform(self, patient: Dict[str, float]) -> pd.DataFrame:
        row = {c: float(patient.get(c, self.defaults[c])) for c in P.FEATURE_COLUMNS}
        df = pd.DataFrame([row])
        if self.stats["log_labs"]:
            df = P.log_transform(df)
        df[P.NUMERIC_COLUMNS] = (df[P.NUMERIC_COLUMNS] - self.stats["mean"]) / self.stats["std"]
        return df

    def predict(self, patient: Dict[str, float]) -> dict:
        x = self.transform(patient)
        w = get_weights(self.model)
        p = self._probs(w, x)[0]
        contrib = []
        for c in P.FEATURE_COLUMNS:
            x2 = x.copy(); x2[c] = self.reference[c]
            contrib.append({"feature": c, "label": FEATURE_INFO[c][0],
                            "delta_death": float(p[DEATH] - self._probs(w, x2)[0, DEATH])})
        contrib.sort(key=lambda d: -abs(d["delta_death"]))
        row = {c: float(patient.get(c, self.defaults[c])) for c in P.FEATURE_COLUMNS}
        r = mayo_score(row)
        pct = float(np.searchsorted(self.cohort_mayo, r) / len(self.cohort_mayo))
        return {"probabilities": {"alive": float(p[0]), "transplant": float(p[1]), "died": float(p[2])},
                "attributions": contrib, "mayo_score": r, "mayo_percentile": pct,
                "model": self.model_info}

    # ---------------------------------------------------------------- bundle
    def bundle(self) -> dict:
        """Everything the UI needs; also embedded in the hosted replay demo."""
        ev = os.path.join(ROOT, "results", "evaluation")
        evidence = {}
        if os.path.exists(os.path.join(ev, "summary.csv")):
            evidence["summary"] = pd.read_csv(os.path.join(ev, "summary.csv")).round(6).to_dict("records")
            evidence["comparisons"] = pd.read_csv(os.path.join(ev, "comparisons.csv")).round(5).to_dict("records")
            evidence["shap"] = pd.read_csv(os.path.join(ev, "shap_importance.csv")).round(6).to_dict("records")
            evidence["fidelity"] = pd.read_csv(os.path.join(ev, "encryption_fidelity.csv")).max(numeric_only=True).to_dict()
        defaults = dict(self.defaults)
        defaults["Age"] = round(defaults["Age"] / 365.25, 1)  # UI works in years
        return {
            "features": [{"key": c, "label": FEATURE_INFO[c][0], "unit": FEATURE_INFO[c][1],
                          "kind": FEATURE_INFO[c][2], "choices": CHOICES.get(c),
                          "default": round(defaults[c], 2)} for c in P.FEATURE_COLUMNS],
            "feature_order": P.FEATURE_COLUMNS, "numeric": P.NUMERIC_COLUMNS,
            "log_columns": P.LOG_COLUMNS if self.stats["log_labs"] else [],
            "scaler_mean": self.stats["mean"].round(8).to_dict(),
            "scaler_std": self.stats["std"].round(8).to_dict(),
            "stats_upload_bytes": self.stats["upload_bytes"],
            "reference": self.reference.round(8).to_dict(),
            "weights": [w.round(7).tolist() for w in get_weights(self.model)],
            "cohort_mayo": [round(v, 4) for v in self.cohort_mayo],
            "hospitals": self.hospital_summaries(),
            "last_run": {k: self.last_run[k] for k in ("rounds", "local_epochs", "encrypted", "log", "model")},
            "model": self.model_info, "evidence": evidence,
            "crypto": {"scheme": "CKKS", "poly_modulus_degree": cu.POLY_MODULUS_DEGREE,
                       "coeff_mod_bit_sizes": cu.COEFF_MOD_BIT_SIZES,
                       "public_context_bytes": os.path.getsize(cu.CONTEXT_PUBLIC_PATH)},
            "synthetic_data": self.synthetic,
        }
