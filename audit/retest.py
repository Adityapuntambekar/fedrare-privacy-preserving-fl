"""
Re-tests the results already in the repository with the corrected statistics.
Reads CSV files only; nothing is trained.

experiments/evaluate.py and small_sites.py used Wilcoxon signed-rank tests over
20 repeated splits (small_sites: over 80 hospital-split pairs). Those splits
share patients, so the tests treat dependent samples as independent and the
p-values are too small. Here: Nadeau-Bengio with Holm correction inside each
family, and hospitals averaged within a split before testing.

Run: python -m audit.retest        Output: results/audit/retest.csv
"""

import os

import pandas as pd

from audit import cohorts, stats
from audit.run_audit import OUT
from audit.utility import RATIO

R = os.path.join(cohorts.ROOT, "results")


def main():
    m = pd.read_csv(os.path.join(R, "evaluation", "per_repeat_metrics.csv"))
    w = m[m.metric == "auroc_death"].pivot(index="repeat", columns=["scope", "method"], values="value")
    rows = []

    def add(family, name, d, alternative="two-sided"):
        rows.append({"family": family, "comparison": name, **stats.nadeau_bengio(d, RATIO, alternative)})

    for other in ["local", "central", "mayo"]:
        add("pooled", f"fedavg_ckks - {other}", w[("pooled", "fedavg_ckks")] - w[("pooled", other)])
    for h in range(1, 5):
        s = f"hospital_{h}"
        add("per hospital", f"{s}: fedavg_ckks - local", w[(s, "fedavg_ckks")] - w[(s, "local")])

    runs = pd.read_csv(os.path.join(R, "small_sites", "runs.csv"), dtype={"size": str})
    for col, name in [("gain", "H1 gain"), ("exposure_mia_auc", "H2 exposure")]:
        p = runs.pivot(index=["repeat", "hospital"], columns="size", values=col)
        add("small sites", f"{name}: 15 patients - all", (p["15"] - p["all"]).groupby("repeat").mean(), "greater")

    r = pd.DataFrame(rows)
    r["p_holm"] = r.groupby("family").p.transform(lambda p: stats.holm(p.to_numpy()))
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(os.path.join(OUT, "retest.csv"), index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
