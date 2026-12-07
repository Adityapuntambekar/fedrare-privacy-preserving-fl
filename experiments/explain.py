"""
Explainability for the encrypted federated model: which patient features drive
its predicted probability of death?

Uses SHAP (permutation explainer) on the FedRare global model from repeat 0 of
experiments/evaluate.py, explaining P(death) for the pooled held-out test
patients against a background sample of training patients. In a real
deployment each hospital would run this locally on its own patients; the
model is the same for all of them.

The ranking is compared with the five variables of the Mayo PBC risk score
(bilirubin, albumin, prothrombin time, age, edema) as a clinical sanity check.

Run: python experiments/explain.py   (after experiments/evaluate.py)
Outputs: results/evaluation/shap_importance.csv,
         results/figures/fedrare_shap_importance.png
"""

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "data")]
import preprocess as P  # noqa: E402
from hospital_node.model import CirrhosisMLP  # noqa: E402

EVAL = os.path.join(ROOT, "results", "evaluation")
FIG_DIR = os.path.join(ROOT, "results", "figures")
MAYO_VARS = {"Bilirubin", "Albumin", "Prothrombin", "Age", "Edema"}
READABLE = {"Alk_Phos": "Alkaline phosphatase", "SGOT": "AST (SGOT)",
            "Tryglicerides": "Triglycerides", "Prothrombin": "Prothrombin time",
            "Drug": "D-penicillamine", "Spiders": "Spider angiomas",
            "Sex": "Male sex", "Stage": "Histologic stage"}
FOCAL = "#C2410C"


def main():
    model = CirrhosisMLP()
    model.load_state_dict(torch.load(os.path.join(EVAL, "fedavg_ckks_model_repeat0.pt")))
    model.eval()
    train = pd.concat([pd.read_csv(f) for f in
                       sorted(glob.glob(os.path.join(EVAL, "_repeat0_train_h*.csv")))])
    test = pd.read_csv(os.path.join(EVAL, "_repeat0_pooled_test.csv"))

    def p_death(x):
        with torch.no_grad():
            return torch.softmax(model(torch.tensor(np.asarray(x), dtype=torch.float32)), 1)[:, 2].numpy()

    background = train[P.FEATURE_COLUMNS].sample(100, random_state=0).to_numpy()
    explainer = shap.explainers.Permutation(p_death, shap.maskers.Independent(background))
    sv = explainer(test[P.FEATURE_COLUMNS].to_numpy(), max_evals=2 * len(P.FEATURE_COLUMNS) + 1,
                   silent=True)
    imp = (pd.DataFrame({"feature": P.FEATURE_COLUMNS,
                         "mean_abs_shap": np.abs(sv.values).mean(0)})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp["rank"] = imp.index + 1
    imp["in_mayo_score"] = imp.feature.isin(MAYO_VARS)
    imp.to_csv(os.path.join(EVAL, "shap_importance.csv"), index=False)
    print(imp.round(4).to_string(index=False))

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.1, 2.8))
    colors = [FOCAL if m else "#9CA3AF" for m in top.in_mayo_score]
    ax.barh([READABLE.get(f, f) for f in top.feature], top.mean_abs_shap, color=colors, height=0.65)
    ax.set_xlabel("Mean |SHAP| on P(death)")
    n_mayo_top5 = int(imp.head(5).in_mayo_score.sum())
    ax.set_title(f"{n_mayo_top5} of top 5 drivers are Mayo factors")
    ax.text(0.98, 0.04, "Mayo risk factor", color=FOCAL, fontsize=8,
            transform=ax.transAxes, ha="right")
    ax.margins(x=0.04)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fedrare_shap_importance.png")
    fig.savefig(out)
    print("[explain] figure ->", out)
    return fig


if __name__ == "__main__":
    main()
