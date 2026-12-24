"""
PILOT. Does a plain logistic regression on pooled PBC data do as well as
FedRare? Same 20 splits as experiments/evaluate.py. Note that it trains on all
training patients, while FedRare holds 20% of them back for early stopping.

Run: python experiments/pilot/pooled_logistic.py
Output: results/pilot/pbc_pooled_logistic.csv
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "data"), os.path.join(ROOT, "server"), os.path.dirname(os.path.abspath(__file__))]
import preprocess as P  # noqa: E402
from recheck import nadeau_bengio  # noqa: E402

raw, _ = P.load_raw_dataset()
q = pd.read_csv(os.path.join(ROOT, "results", "evaluation", "per_repeat_metrics.csv"))
q = q[(q.metric == "auroc_death") & (q.scope == "pooled")].pivot(index="repeat", columns="method", values="value")
F, out = P.FEATURE_COLUMNS, []
for r in range(20):
    fed = P.build_federation(1000 + r, raw)
    tr, te = (pd.concat([h[k] for h in fed]) for k in ("train", "test"))
    m = LogisticRegressionCV(Cs=[.01, .03, .1, .3, 1], cv=5, scoring="neg_log_loss", max_iter=2000)
    m.fit(tr[F], tr.Status == 2)
    out.append(roc_auc_score(te.Status == 2, m.predict_proba(te[F])[:, 1]))
d = pd.DataFrame({"repeat": range(20), "pooled_ridge_logistic": out, "fedrare": q.fedavg_ckks.values})
d.to_csv(os.path.join(ROOT, "results", "pilot", "pbc_pooled_logistic.csv"), index=False)
print(d.mean().round(4).to_string())
print({k: round(float(v), 4) for k, v in nadeau_bengio(d.pooled_ridge_logistic - d.fedrare).items()})
