"""
Data pipeline for the FedRare project -- written so that NO step needs the
hospitals' raw data in one place, and NO test patient influences training.

Steps:
  1. Load the UCI Cirrhosis Patient Survival dataset (id=878, the Mayo Clinic
     PBC cohort) via `ucimlrepo`, or the clearly-labelled synthetic fallback.
  2. Encode categoricals (Y/N, Sex, Drug -> 0/1; Edema -> ordinal 0/1/2) and the
     3-class prognosis target Status (C = alive at end of follow-up,
     CL = alive via liver transplant, D = died) -> 0/1/2. Missing values are
     left missing at this point.
  3. Assign patients to N=4 simulated hospitals with a NON-IID split by disease
     Stage (a community clinic sees early-stage patients, a transplant centre
     late-stage ones). Hospital membership is fixed (seed 42).
  4. Inside each hospital, split train/test (stratified on Status; the split
     seed varies across evaluation repeats).
  5. LOCAL imputation: each hospital fills missing values using medians/modes
     of ITS OWN TRAINING patients only. Skewed lab values are then
     log-transformed (per patient, no information shared).
  6. FEDERATED, ENCRYPTED standardisation: each hospital encrypts the sufficient
     statistics of its training data (n, per-feature sum, per-feature sum of
     squares) with CKKS; the server adds the ciphertexts without decrypting;
     hospitals decrypt only the global totals and derive the global mean/std.
     This gives exactly the same scaling as a pooled StandardScaler fitted on
     all training patients -- without pooling, and without test leakage.

The original version fitted imputation and scaling on all 418 patients
(including test patients) before splitting. That leaked test information and
silently assumed a central data pool, which is what federated learning exists
to avoid.

Run directly: `python data/preprocess.py` (needs keys: run
`python server/generate_keys.py` first). Writes, per hospital:
  data/partitions/hospital_{i}/train.csv, test.csv  (model-ready, scaled)
  data/partitions/hospital_{i}/test_raw.csv         (imputed clinical units,
                                                     used for the Mayo risk score)
"""

import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
RAW_DIR = os.path.join(THIS_DIR, "raw")
PARTITIONS_DIR = os.path.join(THIS_DIR, "partitions")

FEATURE_COLUMNS = [
    "Drug", "Age", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema",
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos", "SGOT",
    "Tryglicerides", "Platelets", "Prothrombin", "Stage",
]
NUMERIC_COLUMNS = [
    "Age", "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
    "SGOT", "Tryglicerides", "Platelets", "Prothrombin", "Stage",
]
# Right-skewed laboratory values are log-transformed before scaling, as in the
# Mayo PBC risk model and standard clinical practice. This is a per-patient
# transform: it needs no information from other patients or hospitals.
LOG_COLUMNS = ["Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
               "SGOT", "Tryglicerides", "Prothrombin"]
DISCRETE_COLUMNS = ["Drug", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema"]
TARGET_COLUMN = "Status"
TARGET_CLASSES = ["C", "CL", "D"]  # fixed order -> 0, 1, 2
N_HOSPITALS = 4
RANDOM_SEED = 42
TEST_SIZE = 0.2


def load_raw_dataset() -> tuple[pd.DataFrame, bool]:
    """Load the raw dataset, trying the real UCI source first.

    Returns:
        (dataframe, used_synthetic_fallback)
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    real_csv_path = os.path.join(RAW_DIR, "cirrhosis_uci_878.csv")

    # If we already fetched it before (e.g. in this project's setup run), reuse it.
    if os.path.exists(real_csv_path):
        print(f"[preprocess] Using cached real UCI data at {real_csv_path}")
        return pd.read_csv(real_csv_path), False

    try:
        from ucimlrepo import fetch_ucirepo
        print("[preprocess] Fetching UCI dataset id=878 via ucimlrepo ...")
        dataset = fetch_ucirepo(id=878)
        df = dataset.data.features.copy()
        df[TARGET_COLUMN] = dataset.data.targets.values.ravel()
        df.to_csv(real_csv_path, index=False)
        print(f"[preprocess] Fetched real data, shape={df.shape}. Saved to {real_csv_path}")
        return df, False
    except Exception as exc:  # noqa: BLE001 - deliberately broad: any failure -> fallback
        print(f"[preprocess] Could not fetch real UCI data ({exc!r}). "
              f"Falling back to synthetic data.")
        sys.path.insert(0, THIS_DIR)
        from synthetic_fallback import generate_synthetic_cirrhosis
        df = generate_synthetic_cirrhosis(n_patients=418, seed=RANDOM_SEED)
        synthetic_csv_path = os.path.join(RAW_DIR, "cirrhosis_synthetic_fallback.csv")
        df.to_csv(synthetic_csv_path, index=False)
        marker_path = os.path.join(RAW_DIR, "SYNTHETIC_DATA_WAS_USED.txt")
        with open(marker_path, "w") as f:
            f.write(
                "This run used the SYNTHETIC fallback dataset because the real "
                "UCI dataset (id=878) could not be fetched. See DATA_SOURCE.md "
                "and synthetic_fallback.py for details.\n"
            )
        print(f"[preprocess] Synthetic fallback saved to {synthetic_csv_path}")
        return df, True


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categoricals and the target. Missing values stay NaN (imputed
    later, per hospital, from training data only)."""
    df = df.copy()
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    def map_col(col, mapping):
        return df[col].map(mapping).astype(float)  # unknown/missing -> NaN

    for col in ["Ascites", "Hepatomegaly", "Spiders"]:
        df[col] = map_col(col, {"Y": 1, "N": 0})
    df["Sex"] = map_col("Sex", {"M": 1, "F": 0})
    df["Drug"] = map_col("Drug", {"D-penicillamine": 1, "Placebo": 0})
    # Edema is ordinal severity: N (none) < S (resolved/untreated) < Y (despite diuretics)
    df["Edema"] = map_col("Edema", {"N": 0, "S": 1, "Y": 2})
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({c: i for i, c in enumerate(TARGET_CLASSES)})
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


def assign_hospitals(df: pd.DataFrame, n_hospitals: int = N_HOSPITALS,
                     seed: int = RANDOM_SEED) -> List[pd.DataFrame]:
    """Non-IID split by disease Stage: each Stage-quantile group keeps 85% of
    its patients at its "home" hospital and spreads 15% round-robin over the
    others, so every hospital is skewed but non-degenerate. The few patients
    with missing Stage are ranked as the median stage (used only to choose a
    hospital, never as a feature value)."""
    df = df.copy()
    stage_for_rank = df["Stage"].fillna(df["Stage"].median())
    df["_stage_rank"] = pd.qcut(stage_for_rank.rank(method="first"), n_hospitals, labels=False)

    primary_frac = 0.85
    partitions: List[List[pd.DataFrame]] = [[] for _ in range(n_hospitals)]
    for rank in range(n_hospitals):
        group = df[df["_stage_rank"] == rank].sample(frac=1.0, random_state=seed + rank)
        cut = int(len(group) * primary_frac)
        partitions[rank].append(group.iloc[:cut])
        others = [h for h in range(n_hospitals) if h != rank]
        spill = group.iloc[cut:]
        for i in range(len(spill)):
            partitions[others[i % len(others)]].append(spill.iloc[[i]])

    out = []
    for i in range(n_hospitals):
        hosp = pd.concat(partitions[i]).drop(columns=["_stage_rank"])
        out.append(hosp.sample(frac=1.0, random_state=seed + 100 + i).reset_index(drop=True))
    return out


def split_hospital(hosp_df: pd.DataFrame, seed: int, test_size: float = TEST_SIZE):
    try:
        return train_test_split(hosp_df, test_size=test_size, random_state=seed,
                                stratify=hosp_df[TARGET_COLUMN])
    except ValueError:  # a class too rare to stratify at this hospital
        return train_test_split(hosp_df, test_size=test_size, random_state=seed)


def local_impute(train: pd.DataFrame, test: pd.DataFrame):
    """Fill missing values with THIS hospital's training medians (numeric) and
    modes (discrete). Nothing leaves the hospital; test patients are not used."""
    train, test = train.copy(), test.copy()
    for col in NUMERIC_COLUMNS:
        fill = train[col].median()
        train[col] = train[col].fillna(fill)
        test[col] = test[col].fillna(fill)
    for col in DISCRETE_COLUMNS:
        mode = train[col].mode(dropna=True)
        fill = mode.iloc[0] if len(mode) else 0
        train[col] = train[col].fillna(fill)
        test[col] = test[col].fillna(fill)
    return train, test


def federated_standardization_stats(train_frames: List[pd.DataFrame],
                                    secret_ctx=None, public_ctx=None):
    """Global mean/std of NUMERIC_COLUMNS over all hospitals' TRAINING data,
    computed from encrypted per-hospital sufficient statistics.

    Hospital side : encrypt [n, sum(x_j)..., sum(x_j^2)...]   (secret_ctx)
    Server side   : add the ciphertexts                       (public_ctx only)
    Hospital side : decrypt the totals -> mean, population std
    Returns (mean, std) as pandas Series indexed by column, plus the number of
    bytes each hospital uploaded.
    """
    sys.path.insert(0, os.path.join(ROOT_DIR, "server"))
    import crypto_utils as cu
    import tenseal as ts

    secret_ctx = secret_ctx or cu.load_context(cu.CONTEXT_WITH_SECRET_PATH)
    public_ctx = public_ctx or cu.load_context(cu.CONTEXT_PUBLIC_PATH)

    uploads = []
    for tr in train_frames:  # --- each hospital, locally ---
        x = tr[NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
        stats = np.concatenate([[len(x)], x.sum(axis=0), (x ** 2).sum(axis=0)])
        uploads.append(ts.ckks_vector(secret_ctx, stats.tolist()).serialize())

    # --- server: homomorphic sum, never decrypts ---
    total = None
    for blob in uploads:
        enc = ts.ckks_vector_from(public_ctx, blob)
        total = enc if total is None else total + enc
    total_blob = total.serialize()

    # --- each hospital: decrypt the aggregate only ---
    k = len(NUMERIC_COLUMNS)
    dec = np.array(ts.ckks_vector_from(secret_ctx, total_blob).decrypt())
    n = dec[0]
    mean = dec[1:1 + k] / n
    var = np.maximum(dec[1 + k:1 + 2 * k] / n - mean ** 2, 1e-12)
    return (pd.Series(mean, index=NUMERIC_COLUMNS),
            pd.Series(np.sqrt(var), index=NUMERIC_COLUMNS),
            len(uploads[0]))


def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[LOG_COLUMNS] = np.log(df[LOG_COLUMNS].clip(lower=1e-6))
    return df


def build_federation(split_seed: int = RANDOM_SEED, raw_df: Optional[pd.DataFrame] = None,
                     secret_ctx=None, public_ctx=None,
                     log_labs: bool = True, return_stats: bool = False):
    """Full leakage-free pipeline for one train/test split seed.

    Returns one dict per hospital with keys:
      train, test   -- scaled, model-ready (FEATURE_COLUMNS + Status)
      test_raw      -- imputed but unscaled test data (clinical units)
    """
    if raw_df is None:
        raw_df, _ = load_raw_dataset()
    hospitals = assign_hospitals(encode(raw_df))

    raw_splits = [local_impute(*split_hospital(h, split_seed)) for h in hospitals]
    tf = log_transform if log_labs else (lambda d: d)
    splits = [(tf(tr), tf(te)) for tr, te in raw_splits]
    mean, std, upload_bytes = federated_standardization_stats(
        [tr for tr, _ in splits], secret_ctx, public_ctx)
    out = []
    for (tr, te), (_, te_raw) in zip(splits, raw_splits):
        tr_s, te_s = tr.copy(), te.copy()
        tr_s[NUMERIC_COLUMNS] = (tr[NUMERIC_COLUMNS] - mean) / std
        te_s[NUMERIC_COLUMNS] = (te[NUMERIC_COLUMNS] - mean) / std
        te_raw = te_raw.copy()
        for d in (tr_s, te_s, te_raw):
            d[TARGET_COLUMN] = d[TARGET_COLUMN].astype(int)
        out.append({"train": tr_s.reset_index(drop=True),
                    "test": te_s.reset_index(drop=True),
                    "test_raw": te_raw.reset_index(drop=True)})
    if return_stats:
        return out, {"mean": mean, "std": std, "upload_bytes": upload_bytes,
                     "log_labs": log_labs}
    return out


def save_partitions(federation: List[Dict[str, pd.DataFrame]]) -> None:
    for i, parts in enumerate(federation, start=1):
        hosp_dir = os.path.join(PARTITIONS_DIR, f"hospital_{i}")
        os.makedirs(hosp_dir, exist_ok=True)
        parts["train"].to_csv(os.path.join(hosp_dir, "train.csv"), index=False)
        parts["test"].to_csv(os.path.join(hosp_dir, "test.csv"), index=False)
        parts["test_raw"].to_csv(os.path.join(hosp_dir, "test_raw.csv"), index=False)
        print(f"[preprocess] hospital_{i}: train={len(parts['train'])} "
              f"test={len(parts['test'])}")


def main():
    raw_df, used_synthetic = load_raw_dataset()
    print(f"[preprocess] Raw shape: {raw_df.shape} | synthetic fallback used: {used_synthetic}")
    federation = build_federation(RANDOM_SEED, raw_df)
    print("[preprocess] Imputation: local, per hospital, training data only")
    print("[preprocess] Scaling: global mean/std from CKKS-encrypted per-hospital "
          "sufficient statistics (server only added ciphertexts)")
    save_partitions(federation)
    print("[preprocess] Done. Partitions written to", PARTITIONS_DIR)
    if used_synthetic:
        print("[preprocess] NOTE: synthetic fallback data was used this run. "
              "See data/raw/SYNTHETIC_DATA_WAS_USED.txt and DATA_SOURCE.md")


if __name__ == "__main__":
    main()
