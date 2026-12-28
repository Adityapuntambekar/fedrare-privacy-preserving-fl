"""
The cohorts, as (features, outcome, hospital) with data-independent preprocessing.

  pbc        418 PBC patients, the 4 stage-skewed simulated hospitals of
             data/preprocess.py (same assignment, same patient ids as
             experiments/rare_exposure.py)
  pbc-trial  the same patients split by a real boundary: the 312 randomised in
             the Mayo trial against the 106 followed outside it (2 sites)
  heart      Fed-Heart-Disease: Cleveland, Hungary, Switzerland, Long Beach.
             Real hospitals of very different size. Row and column selection
             follow FLamby (du Terrail et al. 2022)
  synthetic  audit/practice.py: invented patients, used only to check the code and
             to choose settings without spending privacy budget. synthetic-1,
             synthetic-2, ... are further draws

Why not reuse the encrypted scaling and per-hospital medians? Because the DP
guarantee has to cover everything computed from patients. A median or a mean
computed from the cohort moves when one patient changes, and with it every
other patient's features, which breaks the per-patient sensitivity bound. Here
each value is scaled by a fixed clinical range and a missing value becomes the
centre of that range, so one patient's record affects only that patient. All
arms, private or not, use the same preprocessing, so arms differ in one thing.

The ranges below were written by hand as rounded clinical ranges for patients
with these diseases, not computed from the data files. They were then checked
against published studies of other patients (docs/aime/RANGES.md, which also says
which ones are weak). No clinician has reviewed them. Leave them alone now.

Fed-Heart-Disease download (UCI, CC BY 4.0; cite Janosi et al. 1988):
    python -m audit.cohorts --download-heart
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
import preprocess as P  # noqa: E402

from audit.practice import practice_patients  # noqa: E402

HEART_DIR = os.path.join(ROOT, "data", "heart")
HEART_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
HEART_FILES = [  # FLamby's centre order and checksums
    ("cleveland", "processed.cleveland.data", "2d91a8ff69cfd9616aa47b59d6f843db"),
    ("hungary", "processed.hungarian.data", "22e96bee155b5973568101c93b3705f6"),
    ("switzerland", "processed.switzerland.data", "9a87f7577310b3917730d06ba9349e20"),
    ("long_beach", "processed.va.data", "4249d03ca7711e84f4444768c9426170"),
]
HEART_SIZES = [303, 261, 46, 130]  # as documented by FLamby (train + test)

CLAMP = 4.0  # scaled values are limited to [-4, 4]

# (low, high) in the units of the data file; low/high map to -2/+2.
PBC_RANGES = {
    "Age": (30 * 365.25, 75 * 365.25), "Bilirubin": (0.3, 20.0), "Cholesterol": (150.0, 800.0),
    "Albumin": (2.5, 4.5), "Copper": (15.0, 300.0), "Alk_Phos": (300.0, 6000.0),
    "SGOT": (30.0, 300.0), "Tryglicerides": (50.0, 300.0), "Platelets": (100.0, 450.0),
    "Prothrombin": (9.5, 14.0), "Stage": (1.0, 4.0),
}
PBC_MISSING = {"Drug": 0.5, "Sex": 0.0, "Ascites": 0.0, "Hepatomegaly": 0.5, "Spiders": 0.0, "Edema": 0.0}
HEART_RANGES = {
    "age": (30.0, 75.0), "trestbps": (90.0, 180.0), "chol": (100.0, 400.0),
    "thalach": (80.0, 200.0), "oldpeak": (0.0, 4.0),
}


@dataclass
class Cohort:
    name: str
    X: np.ndarray            # (patients, features), float32, scaled
    y: np.ndarray            # outcome class
    site: np.ndarray         # hospital index 0..K-1
    pid: np.ndarray          # stable patient id
    classes: List[str]
    site_names: List[str]
    event: int               # class whose AUROC is the clinical endpoint
    rare: Optional[int]      # rare outcome class, if the cohort has one

    @property
    def K(self):
        return len(self.site_names)

    def members(self, k):
        return np.where(self.site == k)[0]


def scale(values, low, high, log=False):
    v = np.asarray(values, float)
    if log:
        v, low, high = np.log(np.clip(v, 1e-6, None)), np.log(low), np.log(high)
    z = (v - (low + high) / 2) / ((high - low) / 4)
    return np.clip(np.nan_to_num(z, nan=0.0), -CLAMP, CLAMP)  # missing -> centre


def _pbc_features(df):
    out = {}
    for c in P.FEATURE_COLUMNS:
        if c in PBC_RANGES:
            out[c] = scale(df[c], *PBC_RANGES[c], log=c in P.LOG_COLUMNS)
        else:
            out[c] = df[c].fillna(PBC_MISSING[c]).to_numpy(float)
    return np.column_stack([out[c] for c in P.FEATURE_COLUMNS]).astype(np.float32)


def _pbc(name):
    if name.startswith("synthetic"):
        raw = practice_patients(seed=int(name.partition("-")[2] or 0))
    else:
        raw, synthetic = P.load_raw_dataset()
        if synthetic:
            raise RuntimeError("the real PBC file is missing; refusing to audit synthetic patients as real")
    enc = P.encode(raw)
    enc["pid"] = np.arange(len(enc))
    if name == "pbc-trial":
        site = enc["Drug"].isna().astype(int).to_numpy()  # drug recorded only for randomised patients
        df, names = enc, ["trial", "outside_trial"]
    else:
        parts = P.assign_hospitals(enc)
        df = pd.concat(parts, ignore_index=True)
        site = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])
        names = [f"hospital_{k + 1}" for k in range(len(parts))]
    return Cohort(name, _pbc_features(df), df[P.TARGET_COLUMN].to_numpy(int), site,
                  df["pid"].to_numpy(int), ["alive", "transplant", "died"], names, event=2, rare=1)


def _heart():
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak",
            "slope", "ca", "thal", "num"]
    frames = []
    for k, (_, fname, _) in enumerate(HEART_FILES):
        path = os.path.join(HEART_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run: python -m audit.cohorts --download-heart")
        d = pd.read_csv(path, header=None, names=cols, na_values="?")
        d = d.drop(columns=["slope", "ca", "thal"]).dropna(axis=0)  # FLamby's selection
        if len(d) != HEART_SIZES[k]:
            print(f"[cohorts] WARNING: {fname} has {len(d)} complete rows, FLamby documents {HEART_SIZES[k]}")
        frames.append(d.assign(site=k))
    df = pd.concat(frames, ignore_index=True)
    feats = [scale(df[c], *HEART_RANGES[c]) for c in HEART_RANGES]
    feats += [df[c].to_numpy(float) for c in ["sex", "fbs", "exang"]]
    feats += [(df["cp"] == v).to_numpy(float) for v in (2, 3, 4)]
    feats += [(df["restecg"] == v).to_numpy(float) for v in (1, 2)]
    return Cohort("heart", np.column_stack(feats).astype(np.float32), (df["num"] > 0).to_numpy(int),
                  df["site"].to_numpy(int), np.arange(len(df)), ["no_disease", "disease"],
                  [n for n, _, _ in HEART_FILES], event=1, rare=None)


def load(name):
    if name == "heart":
        return _heart()
    if name in ("pbc", "pbc-trial") or name.startswith("synthetic"):
        return _pbc(name)
    raise ValueError(f"unknown cohort {name!r}")


def download_heart():
    os.makedirs(HEART_DIR, exist_ok=True)
    for _, fname, md5 in HEART_FILES:
        with urllib.request.urlopen(HEART_URL + fname, timeout=60) as r:
            blob = r.read()
        got = hashlib.md5(blob).hexdigest()
        if got != md5:
            raise RuntimeError(f"{fname}: checksum {got} differs from FLamby's {md5}; file not saved")
        with open(os.path.join(HEART_DIR, fname), "wb") as f:
            f.write(blob)
        print(f"[cohorts] saved {fname} ({len(blob)} bytes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-heart", action="store_true")
    ap.add_argument("--show", nargs="*", default=[])
    a = ap.parse_args()
    if a.download_heart:
        download_heart()
    for n in a.show:
        c = load(n)
        print(f"{n}: X {c.X.shape}")
        print(pd.crosstab(pd.Series(c.site).map(dict(enumerate(c.site_names))),
                          pd.Series(c.y).map(dict(enumerate(c.classes))), rownames=["site"], colnames=["outcome"]))
