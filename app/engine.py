"""
FedRare app engine: runs a real CKKS-encrypted federation round by round and
serves predictions, using the same preprocessing, model, local training and
crypto code as the research pipeline (data/, hospital_node/, server/).

Roles are kept separate inside one process for the demo:
  hospitals  hold the secret CKKS context, train locally, encrypt, decrypt
  server     holds only the public context and adds ciphertexts

Efficiency notes
  * Validation / test sets are turned into tensors once, not every round.
  * One scratch model is reused for evaluation instead of building a new one
    per call.
  * A prediction and all 17 "what moved it" counterfactuals are one batched
    forward pass (18 rows) instead of 18 separate DataFrame round trips.
  * The UI bundle is cached and only rebuilt when the model changes.
  * Rounds are published through a condition variable, so the web server can
    stream them to the browser the moment they finish (no polling).
"""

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

# The model is tiny (~3,300 parameters, batches of 16): thread start-up costs
# more than the maths, so a single intra-op thread is markedly faster here.
torch.set_num_threads(1)

DEATH = 2
MAX_KEPT_JOBS = 8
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


def _xy(df: pd.DataFrame):
    return (torch.tensor(df[P.FEATURE_COLUMNS].values, dtype=torch.float32),
            torch.tensor(df[P.TARGET_COLUMN].values, dtype=torch.long))


class JobCancelled(Exception):
    pass


class FederationEngine:
    def __init__(self, split_seed: int = 1000):
        t0 = time.perf_counter()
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
            h["val_xy"] = _xy(h["val"])          # tensors built once
        self.pooled_test = pd.concat([h["test"] for h in self.fed], ignore_index=True)
        self.test_x, test_y = _xy(self.pooled_test)
        self.test_y = test_y.numpy()
        train_all = pd.concat([h["train"] for h in self.fed], ignore_index=True)
        self.reference = train_all[P.FEATURE_COLUMNS].mean()  # attribution baseline
        self._ref_vec = torch.tensor(self.reference.values, dtype=torch.float32)
        self._mean = self.stats["mean"].reindex(P.NUMERIC_COLUMNS).to_numpy()
        self._std = self.stats["std"].reindex(P.NUMERIC_COLUMNS).to_numpy()
        self._num_idx = [P.FEATURE_COLUMNS.index(c) for c in P.NUMERIC_COLUMNS]
        self._log_idx = ([P.FEATURE_COLUMNS.index(c) for c in P.LOG_COLUMNS]
                         if self.stats["log_labs"] else [])
        enc = P.encode(self.raw_df)
        self.hospital_frames = P.assign_hospitals(enc)
        complete = self.raw_df.dropna(subset=["Bilirubin", "Albumin", "Prothrombin", "Edema"])
        e = P.encode(complete)
        self.cohort_mayo = sorted(mayo_score(r) for r in e.to_dict("records"))
        self.defaults = {c: float(enc[c].median()) for c in P.FEATURE_COLUMNS}
        self._ranges = {c: [float(enc[c].quantile(0.02)), float(enc[c].quantile(0.98))]
                        for c in P.FEATURE_COLUMNS}
        self._evidence = self._load_evidence()
        self._scratch = CirrhosisMLP().eval()
        self.lock = threading.Lock()
        self.changed = threading.Condition(self.lock)  # notified on every new round
        self.jobs: Dict[str, dict] = {}
        self.model: Optional[CirrhosisMLP] = None
        self.model_info: dict = {}
        self._bundle: Optional[dict] = None
        job = self.start_job(rounds=12, local_epochs=3, encrypted=True, background=False)
        self.last_run = job
        self.startup_seconds = round(time.perf_counter() - t0, 2)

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
    def busy(self) -> bool:
        return any(j["status"] == "running" for j in self.jobs.values())

    def start_job(self, rounds=12, local_epochs=3, encrypted=True, background=True) -> dict:
        job = {"id": uuid.uuid4().hex[:8], "rounds": rounds, "local_epochs": local_epochs,
               "encrypted": encrypted, "status": "running", "log": [], "started": time.time(),
               "cancel": False}
        with self.lock:
            if background and self.busy():
                raise RuntimeError("A federation run is already in progress.")
            self.jobs[job["id"]] = job
            for old in sorted(self.jobs.values(), key=lambda j: j["started"])[:-MAX_KEPT_JOBS]:
                if old["status"] != "running" and old is not getattr(self, "last_run", None):
                    self.jobs.pop(old["id"], None)
        if background:
            threading.Thread(target=self._run, args=(job,), daemon=True).start()
        else:
            self._run(job)
        return job

    def cancel_job(self, job_id: str) -> bool:
        with self.lock:
            j = self.jobs.get(job_id)
            if j is None or j["status"] != "running":
                return False
            j["cancel"] = True
            return True

    def wait_for(self, job: dict, have: int, timeout: float = 15.0) -> None:
        """Block until the job has more than `have` rounds or stops running."""
        with self.changed:
            self.changed.wait_for(lambda: len(job["log"]) > have or job["status"] != "running",
                                  timeout=timeout)

    def _with(self, weights) -> CirrhosisMLP:
        set_weights(self._scratch, weights)
        return self._scratch

    def _val_losses(self, weights) -> List[float]:
        """Each hospital's validation loss on the global model (a scalar it may share)."""
        m = self._with(weights)
        with torch.no_grad():
            return [float(torch.nn.functional.cross_entropy(m(x), y)) for x, y in
                    (h["val_xy"] for h in self.fed)]

    def _val_loss(self, weights, per_hospital=None) -> float:
        losses = per_hospital if per_hospital is not None else self._val_losses(weights)
        return float(np.average(losses, weights=[len(h["val"]) for h in self.fed]))

    def _test_death_probs(self, weights) -> np.ndarray:
        m = self._with(weights)
        with torch.no_grad():
            return torch.softmax(m(self.test_x), 1)[:, DEATH].numpy()

    def _run(self, job: dict) -> None:
        try:
            torch.manual_seed(0)
            gw = get_weights(CirrhosisMLP())
            shapes = [w.shape for w in gw]
            n = np.array([len(h["fit"]) for h in self.fed], float)
            frac = (n / n.sum()).tolist()
            # Each hospital shuffles with its own seeded generator, so the batch order
            # does not depend on how often other code draws from torch's global RNG.
            loaders = [torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(*_xy(h["fit"])), batch_size=16, shuffle=True,
                generator=torch.Generator().manual_seed(1000 + i)) for i, h in enumerate(self.fed)]
            best = (self._val_loss(gw), 0, gw)
            for rnd in range(1, job["rounds"] + 1):
                if job["cancel"]:
                    raise JobCancelled()
                r0 = time.perf_counter()
                hospitals, blobs, client_w = [], [], []
                for i, loader in enumerate(loaders):
                    m = CirrhosisMLP(); set_weights(m, gw)
                    t0 = time.perf_counter()
                    local_train(m, loader, epochs=job["local_epochs"], lr=0.01)
                    t1 = time.perf_counter()
                    w = get_weights(m)
                    client_w.append(w)
                    flat = np.concatenate([a.ravel() for a in w])
                    entry = {"id": i + 1, "train_ms": round((t1 - t0) * 1000, 1),
                             "plaintext_bytes": int(flat.size * 4),
                             # what the hospital itself sees: real numbers
                             "weights_preview": [round(float(v), 4) for v in flat[:12]]}
                    if job["encrypted"]:
                        b = cu.serialize_encrypted_layers(cu.encrypt_weights(self.secret_ctx, w))
                        t2 = time.perf_counter()
                        blobs.append(b)
                        entry.update({"encrypt_ms": round((t2 - t1) * 1000, 1),
                                      "upload_bytes": int(sum(map(len, b))),
                                      "ciphertext_preview": b[0][4096:4096 + 64].hex()})
                    else:
                        entry.update({"encrypt_ms": 0.0, "upload_bytes": entry["plaintext_bytes"],
                                      "ciphertext_preview": ""})
                    hospitals.append(entry)
                t3 = time.perf_counter()
                if job["encrypted"]:
                    enc = [cu.deserialize_encrypted_layers(self.public_ctx, b) for b in blobs]
                    agg = cu.serialize_encrypted_layers(cu.weighted_sum_encrypted(enc, frac))
                    t4 = time.perf_counter()
                    # same as cu.decrypt_weights, but keeps the float64 values for the check below
                    dec = np.concatenate([np.array(c.decrypt()) for c in
                                          cu.deserialize_encrypted_layers(self.secret_ctx, agg)])
                    gw = cu.unflatten_weights(dec.astype(np.float32), shapes)
                    t5 = time.perf_counter()
                    agg_preview = agg[0][4096:4096 + 64].hex()
                    # Fidelity check (possible only because this demo holds every role in
                    # one process): how far is the decrypted encrypted average from the
                    # exact plaintext average, before rounding to float32?
                    exact = sum(f * np.concatenate([a.ravel() for a in w]).astype(np.float64)
                                for f, w in zip(frac, client_w))
                    ckks_err = float(np.abs(dec - exact).max())
                else:
                    gw = [sum(f * w[k] for f, w in zip(frac, client_w)) for k in range(len(shapes))]
                    t4 = t5 = time.perf_counter(); agg_preview = ""; ckks_err = 0.0
                per_h = self._val_losses(gw)
                v = self._val_loss(gw, per_h)
                if v < best[0]:
                    best = (v, rnd, gw)
                auroc = _auroc(self.test_y, self._test_death_probs(gw))
                with self.changed:
                    job["log"].append({
                        "round": rnd, "hospitals": hospitals,
                        "server_aggregate_ms": round((t4 - t3) * 1000, 1),
                        "decrypt_ms": round((t5 - t4) * 1000, 1),
                        "round_ms": round((time.perf_counter() - r0) * 1000, 1),
                        "aggregate_preview": agg_preview,
                        "ckks_max_error": ckks_err,
                        "val_loss": round(v, 4), "test_auroc": round(auroc, 4),
                        "val_loss_by_hospital": [round(x, 4) for x in per_h],
                        "best_round": best[1],
                    })
                    self.changed.notify_all()
            model = CirrhosisMLP(); set_weights(model, best[2]); model.eval()
            info = {
                "job": job["id"], "encrypted": job["encrypted"],
                "rounds": job["rounds"], "local_epochs": job["local_epochs"],
                "chosen_round": best[1],
                "test_auroc": round(_auroc(self.test_y, self._test_death_probs(best[2])), 4),
                "trained_at": time.strftime("%Y-%m-%d %H:%M"),
            }
            with self.changed:
                self.model, self.model_info = model, info
                self.last_run = job
                self._bundle = None           # model changed -> rebuild bundle lazily
                job["status"] = "done"
                job["model"] = info
                self.changed.notify_all()
        except JobCancelled:
            with self.changed:
                job["status"] = "cancelled"
                self.changed.notify_all()
        except Exception as exc:  # surfaced to the UI
            with self.changed:
                job["status"] = "failed"; job["error"] = repr(exc)
                self.changed.notify_all()

    def job_view(self, job: dict, since: int = 0) -> dict:
        with self.lock:
            out = {k: v for k, v in job.items() if k not in ("started", "cancel", "log")}
            out["log"] = job["log"][since:]
            out["since"] = since
            out["elapsed_s"] = round(time.time() - job["started"], 2)
            return out

    # ------------------------------------------------------------ prediction
    def _vector(self, patient: Dict[str, float]) -> np.ndarray:
        x = np.array([float(patient.get(c, self.defaults[c])) for c in P.FEATURE_COLUMNS])
        if self._log_idx:
            x[self._log_idx] = np.log(np.clip(x[self._log_idx], 1e-6, None))
        x[self._num_idx] = (x[self._num_idx] - self._mean) / self._std
        return x

    def transform(self, patient: Dict[str, float]) -> pd.DataFrame:
        return pd.DataFrame([self._vector(patient)], columns=P.FEATURE_COLUMNS)

    def predict(self, patient: Dict[str, float]) -> dict:
        x = torch.tensor(self._vector(patient), dtype=torch.float32)
        k = len(P.FEATURE_COLUMNS)
        batch = x.repeat(k + 1, 1)                         # row 0 = patient,
        idx = torch.arange(k)                              # row j+1 = feature j
        batch[idx + 1, idx] = self._ref_vec[idx]           # set to population average
        model = self.model
        with torch.no_grad():
            probs = torch.softmax(model(batch), 1).numpy()
        p = probs[0]
        contrib = [{"feature": c, "label": FEATURE_INFO[c][0],
                    "delta_death": float(p[DEATH] - probs[j + 1, DEATH])}
                   for j, c in enumerate(P.FEATURE_COLUMNS)]
        contrib.sort(key=lambda d: -abs(d["delta_death"]))
        row = {c: float(patient.get(c, self.defaults[c])) for c in P.FEATURE_COLUMNS}
        r = mayo_score(row)
        pct = float(np.searchsorted(self.cohort_mayo, r) / len(self.cohort_mayo))
        return {"probabilities": {"alive": float(p[0]), "transplant": float(p[1]), "died": float(p[2])},
                "attributions": contrib, "mayo_score": r, "mayo_percentile": pct,
                "model": self.model_info}

    # ---------------------------------------------------------------- bundle
    def _load_evidence(self) -> dict:
        ev = os.path.join(ROOT, "results", "evaluation")
        evidence = {}
        if os.path.exists(os.path.join(ev, "summary.csv")):
            evidence["summary"] = pd.read_csv(os.path.join(ev, "summary.csv")).round(6).to_dict("records")
            evidence["comparisons"] = pd.read_csv(os.path.join(ev, "comparisons.csv")).round(5).to_dict("records")
            evidence["shap"] = pd.read_csv(os.path.join(ev, "shap_importance.csv")).round(6).to_dict("records")
            evidence["fidelity"] = pd.read_csv(os.path.join(ev, "encryption_fidelity.csv")).max(numeric_only=True).to_dict()
        for key, path in [("attacks", ("attacks", "summary.csv")), ("pitfalls", ("pitfalls", "summary.csv"))]:
            f = os.path.join(ROOT, "results", *path)
            if os.path.exists(f):  # from experiments/attacks.py and experiments/pitfalls.py
                evidence[key] = pd.read_csv(f).round(6).replace({np.nan: None}).to_dict("records")
        return evidence

    def bundle(self) -> dict:
        """Everything the UI needs; also embedded in the hosted replay demo.
        Cached until the model changes."""
        with self.lock:
            if self._bundle is not None:
                return self._bundle
            model, info, last = self.model, dict(self.model_info), self.last_run
            run = {k: last[k] for k in ("rounds", "local_epochs", "encrypted")}
            run["log"], run["model"] = list(last["log"]), last.get("model")
        defaults = dict(self.defaults)
        defaults["Age"] = round(defaults["Age"] / 365.25, 1)  # UI works in years
        ranges = {c: list(v) for c, v in self._ranges.items()}
        ranges["Age"] = [round(v / 365.25, 1) for v in ranges["Age"]]
        b = {
            "features": [{"key": c, "label": FEATURE_INFO[c][0], "unit": FEATURE_INFO[c][1],
                          "kind": FEATURE_INFO[c][2], "choices": CHOICES.get(c),
                          "default": round(defaults[c], 2),
                          "range": [round(v, 2) for v in ranges[c]]} for c in P.FEATURE_COLUMNS],
            "feature_order": P.FEATURE_COLUMNS, "numeric": P.NUMERIC_COLUMNS,
            "log_columns": P.LOG_COLUMNS if self.stats["log_labs"] else [],
            "scaler_mean": self.stats["mean"].round(8).to_dict(),
            "scaler_std": self.stats["std"].round(8).to_dict(),
            "stats_upload_bytes": self.stats["upload_bytes"],
            "reference": self.reference.round(8).to_dict(),
            "weights": [w.round(7).tolist() for w in get_weights(model)],
            "cohort_mayo": [round(v, 4) for v in self.cohort_mayo],
            "hospitals": self.hospital_summaries(),
            "last_run": run,
            "model": info, "evidence": self._evidence,
            "crypto": {"scheme": "CKKS", "poly_modulus_degree": cu.POLY_MODULUS_DEGREE,
                       "coeff_mod_bit_sizes": cu.COEFF_MOD_BIT_SIZES,
                       "public_context_bytes": os.path.getsize(cu.CONTEXT_PUBLIC_PATH)},
            "synthetic_data": self.synthetic,
        }
        with self.lock:
            if self.model is model:
                self._bundle = b
        return b
