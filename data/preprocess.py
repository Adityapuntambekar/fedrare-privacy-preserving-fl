"""
Data pipeline for the FedRare project.

Steps performed:
  1. Load the UCI Cirrhosis Patient Survival dataset (id=878) via `ucimlrepo`.
     If that fails (no internet / package issue), fall back to a clearly-labeled
     synthetic dataset with an identical schema (see synthetic_fallback.py and
     DATA_SOURCE.md).
  2. Clean: impute missing numeric values with the median, missing categorical
     values with the mode.
  3. Encode categoricals (binary Y/N and Sex columns -> 0/1, Drug -> 0/1,
     Edema -> ordinal 0/1/2, Stage kept numeric).
  4. Scale numeric features with sklearn's StandardScaler.
  5. Encode the 3-class target Status (C/CL/D) to integers 0/1/2.
  6. Partition the cleaned+encoded dataset into N=4 simulated "hospital" nodes
     using a NON-IID split by disease Stage, so each hospital sees a different
     sub-population of patients (e.g. "Hospital 1 mostly treats early-stage
     patients", "Hospital 4 mostly treats late-stage/high-severity patients").
     This is the realistic and important part: it demonstrates why a single
     hospital's local model would be biased/incomplete for a rare disease,
     and why federated learning across hospitals is valuable.
  7. Each hospital partition is further split into train/test and saved as CSV
     under data/partitions/hospital_{i}/{train,test}.csv

Run directly: `python data/preprocess.py`
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(THIS_DIR, "raw")
PARTITIONS_DIR = os.path.join(THIS_DIR, "partitions")

FEATURE_COLUMNS = [
    "Drug", "Age", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema",
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos", "SGOT",
    "Tryglicerides", "Platelets", "Prothrombin", "Stage",
]
TARGET_COLUMN = "Status"
TARGET_CLASSES = ["C", "CL", "D"]  # fixed order -> 0, 1, 2
N_HOSPITALS = 4
RANDOM_SEED = 42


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


def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values, encode categoricals, scale numerics, encode target."""
    df = df.copy()

    # --- 1. Drop rows with missing target (can't train/eval without a label) ---
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    numeric_cols = [
        "Age", "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
        "SGOT", "Tryglicerides", "Platelets", "Prothrombin", "Stage",
    ]
    binary_yn_cols = ["Ascites", "Hepatomegaly", "Spiders"]
    categorical_cols = ["Drug", "Sex", "Edema"]

    # Force numeric columns to a proper numeric dtype (CSV round-trips or
    # pandas' newer "string" dtype inference can otherwise leave them as
    # object/string columns, which breaks median()/StandardScaler).
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- 2. Impute missing values ---
    for col in numeric_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    for col in binary_yn_cols + categorical_cols:
        mode = df[col].mode(dropna=True)
        fill_val = mode.iloc[0] if len(mode) else "N"
        df[col] = df[col].fillna(fill_val)

    # --- 3. Encode categoricals ---
    for col in binary_yn_cols:
        df[col] = (df[col] == "Y").astype(int)

    df["Sex"] = (df["Sex"] == "M").astype(int)
    df["Drug"] = (df["Drug"] == "D-penicillamine").astype(int)
    # Edema is ordinal severity: N (none) < S (mild) < Y (moderate/severe)
    edema_map = {"N": 0, "S": 1, "Y": 2}
    df["Edema"] = df["Edema"].map(edema_map).fillna(0).astype(int)

    # --- 4. Scale numeric features ---
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # --- 5. Encode target to 3 classes ---
    target_map = {c: i for i, c in enumerate(TARGET_CLASSES)}
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(target_map)

    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


def non_iid_partition(df: pd.DataFrame, n_hospitals: int = N_HOSPITALS,
                       seed: int = RANDOM_SEED) -> list[pd.DataFrame]:
    """Split the cleaned dataset into N non-IID hospital partitions by disease Stage.

    Stage (1=early ... 4=late/cirrhotic) is a strong, clinically meaningful axis
    along which real hospitals would differ: a community clinic sees mostly
    early-stage patients, a tertiary liver-transplant center sees mostly
    late-stage patients. We assign each hospital a *primary* stage plus a small
    fraction of "spillover" patients from other stages, which keeps every
    partition non-empty/non-degenerate while still being strongly skewed
    (i.e. non-IID) -- exactly the scenario where federation helps because no
    single hospital sees the full disease spectrum.

    Stage in the cleaned dataframe has already been standard-scaled, so we
    recover the ordinal rank via quantile binning into n_hospitals groups.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()

    # Recover an ordinal "stage rank" 0..n_hospitals-1 from the scaled Stage
    # column using quantile bins (robust even after scaling).
    df["_stage_rank"] = pd.qcut(df["Stage"].rank(method="first"), n_hospitals, labels=False)

    primary_frac = 0.85  # fraction of each stage-rank group kept at its "home" hospital
    partitions = [[] for _ in range(n_hospitals)]

    for rank in range(n_hospitals):
        group = df[df["_stage_rank"] == rank]
        shuffled = group.sample(frac=1.0, random_state=seed + rank)
        cut = int(len(shuffled) * primary_frac)
        home_part = shuffled.iloc[:cut]
        spill_part = shuffled.iloc[cut:]

        partitions[rank].append(home_part)

        # Distribute the spillover patients round-robin to the OTHER hospitals,
        # so every hospital still has some minority-stage patients (realistic:
        # a transplant center occasionally also treats an early-stage patient).
        other_hospitals = [h for h in range(n_hospitals) if h != rank]
        for i, (_, row) in enumerate(spill_part.iterrows()):
            target_hospital = other_hospitals[i % len(other_hospitals)]
            partitions[target_hospital].append(row.to_frame().T)

    hospital_dfs = []
    for i in range(n_hospitals):
        parts = [p for p in partitions[i] if len(p) > 0]
        hosp_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=df.columns)
        hosp_df = hosp_df.drop(columns=["_stage_rank"])
        hosp_df = hosp_df.sample(frac=1.0, random_state=seed + 100 + i).reset_index(drop=True)
        hospital_dfs.append(hosp_df)

    return hospital_dfs


def save_partitions(hospital_dfs: list[pd.DataFrame], test_size: float = 0.2,
                     seed: int = RANDOM_SEED) -> None:
    os.makedirs(PARTITIONS_DIR, exist_ok=True)
    for i, hosp_df in enumerate(hospital_dfs, start=1):
        hosp_dir = os.path.join(PARTITIONS_DIR, f"hospital_{i}")
        os.makedirs(hosp_dir, exist_ok=True)

        # Stratify by target when possible; some hospitals may lack a class
        # entirely (that IS the non-IID point) so fall back to a plain split.
        try:
            train_df, test_df = train_test_split(
                hosp_df, test_size=test_size, random_state=seed,
                stratify=hosp_df[TARGET_COLUMN],
            )
        except ValueError:
            train_df, test_df = train_test_split(
                hosp_df, test_size=test_size, random_state=seed,
            )

        train_df.to_csv(os.path.join(hosp_dir, "train.csv"), index=False)
        test_df.to_csv(os.path.join(hosp_dir, "test.csv"), index=False)
        print(f"[preprocess] hospital_{i}: train={len(train_df)} test={len(test_df)} "
              f"total={len(hosp_df)}")


def main():
    raw_df, used_synthetic = load_raw_dataset()
    print(f"[preprocess] Raw shape: {raw_df.shape} | synthetic fallback used: {used_synthetic}")

    clean_df = clean_and_encode(raw_df)
    print(f"[preprocess] Cleaned/encoded shape: {clean_df.shape}")
    print(f"[preprocess] Target class counts:\n{clean_df[TARGET_COLUMN].value_counts()}")

    hospital_dfs = non_iid_partition(clean_df, n_hospitals=N_HOSPITALS)
    save_partitions(hospital_dfs)

    print("[preprocess] Done. Partitions written to", PARTITIONS_DIR)
    if used_synthetic:
        print("[preprocess] NOTE: synthetic fallback data was used this run. "
              "See data/raw/SYNTHETIC_DATA_WAS_USED.txt and DATA_SOURCE.md")


if __name__ == "__main__":
    main()
