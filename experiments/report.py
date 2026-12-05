"""
Turns results/evaluation/*.csv (from experiments/evaluate.py) into
  results/evaluation/comparisons.csv   paired statistical comparisons
  results/figures/fedrare_main_figure.png

Comparisons are paired across repeats (same train/test split for every
method within a repeat) and tested with the Wilcoxon signed-rank test.
Run: python experiments/report.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "results", "evaluation")
FIG_DIR = os.path.join(ROOT, "results", "figures")

NAMES = {"local": "Hospital alone", "central": "Centralized\n(data pooled)",
         "fedavg": "Federated\n(plaintext)", "fedavg_ckks": "FedRare\n(encrypted)",
         "mayo": "Mayo risk\nscore"}
ORDER = ["local", "central", "fedavg", "fedavg_ckks", "mayo"]
FOCAL = "#C2410C"      # FedRare
GREYS = {"local": "#9CA3AF", "central": "#6B7280", "fedavg": "#4B5563", "mayo": "#1F2937"}


def comparisons(per: pd.DataFrame) -> pd.DataFrame:
    a = per[per.metric == "auroc_death"]
    piv = a[a.scope == "pooled"].pivot(index="repeat", columns="method", values="value")
    rows = []

    def add(scope, x, y, label_a, label_b):
        diff = (y - x).to_numpy()
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        rows.append({"scope": scope, "comparison": f"{label_b} - {label_a}",
                     "mean_diff_auroc": diff.mean(), "sd_diff": diff.std(ddof=1),
                     "n_repeats": len(diff), "wins": int((diff > 0).sum()),
                     "wilcoxon_p": p})

    for other in ["local", "central", "fedavg", "mayo"]:
        add("pooled", piv[other], piv["fedavg_ckks"], other, "fedavg_ckks")
    for h in range(1, 5):
        s = a[a.scope == f"hospital_{h}"].pivot(index="repeat", columns="method", values="value")
        add(f"hospital_{h}", s["local"], s["fedavg_ckks"], "local", "fedavg_ckks")
    return pd.DataFrame(rows)


def main():
    per = pd.read_csv(os.path.join(EVAL, "per_repeat_metrics.csv"))
    oh = pd.read_csv(os.path.join(EVAL, "encryption_overhead.csv"))
    comp = comparisons(per)
    comp.to_csv(os.path.join(EVAL, "comparisons.csv"), index=False)
    print(comp.round(4).to_string(index=False))

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.5),
                             gridspec_kw={"width_ratios": [1.3, 0.75, 1.0], "wspace": 0.95})
    rng = np.random.default_rng(0)
    a = per[per.metric == "auroc_death"]
    names = {k: v.replace("\n", " ") for k, v in NAMES.items()}

    # --- a: pooled AUROC per method (one dot per repeat, line = median) ---
    ax = axes[0]
    pooled = a[a.scope == "pooled"]
    order = ORDER[::-1]  # FedRare near the top, Mayo reference on top
    for i, m in enumerate(order):
        v = pooled[pooled.method == m].value.to_numpy()
        c = FOCAL if m == "fedavg_ckks" else GREYS[m]
        ax.scatter(v, i + rng.uniform(-0.13, 0.13, len(v)), s=8, color=c,
                   alpha=0.55, linewidths=0, zorder=2)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=c, lw=2.2, zorder=3)
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    for t, m in zip(ax.get_yticklabels(), order):
        if m == "fedavg_ckks":
            t.set_color(FOCAL); t.set_fontweight("bold")
    ax.set_xlabel("AUROC, predicting death")
    ax.set_title("Matches pooled-data training")
    ax.margins(x=0.06, y=0.08)

    # --- b: per-hospital, alone vs FedRare --------------------------------
    ax = axes[1]
    for h in range(1, 5):
        s_ = a[a.scope == f"hospital_{h}"]
        lo = s_[s_.method == "local"].value.mean()
        fe = s_[s_.method == "fedavg_ckks"].value.mean()
        ax.plot([0, 1], [lo, fe], color="#9CA3AF", lw=1, zorder=1)
        ax.scatter([0], [lo], s=20, color=GREYS["local"], zorder=2)
        ax.scatter([1], [fe], s=20, color=FOCAL, zorder=2)
        ax.text(1.12, fe, f"H{h}", va="center", fontsize=7)
    ax.set_xticks([0, 1], ["Alone", "FedRare"])
    ax.get_xticklabels()[1].set_color(FOCAL)
    ax.set_xlim(-0.3, 1.45)
    ax.set_ylabel("AUROC at own hospital")
    ax.set_title("3 of 4 hospitals gain")
    ax.margins(y=0.08)

    # --- c: encryption payload (log axis, so dots not bars) ---------------
    ax = axes[2]
    g = oh.groupby("packing").mean(numeric_only=True)
    vals = [g.loc["layer", "upload_bytes_per_hospital"] / 1024,
            g.loc["model", "upload_bytes_per_hospital"] / 1024,
            g.loc["model", "plaintext_bytes_per_hospital"] / 1024]
    labels = ["6 ciphertexts\n(per layer)", "FedRare\n1 ciphertext", "Plaintext"]
    colors = ["#9CA3AF", FOCAL, "#6B7280"]
    x0 = 5
    for i, (v, c) in enumerate(zip(vals, colors)):
        ax.plot([x0, v], [i, i], color="#D1D5DB", lw=1.2, zorder=1)
        ax.scatter([v], [i], s=26, color=c, zorder=2)
        ax.text(v * 1.5, i, f"{v:,.0f} KB", va="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(x0, 30000)
    ax.set_xticks([10, 1000], ["10 KB", "1 MB"])
    ax.set_yticks(range(3), labels)
    ax.get_yticklabels()[1].set_color(FOCAL)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel("Upload per hospital per round")
    ax.set_title("Packing cuts upload 6\u00d7")

    for ax, letter in zip(axes, "abc"):
        ax.text(-0.02, 1.13, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", ha="right")

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fedrare_main_figure.png")
    fig.savefig(out)
    print("[report] figure ->", out)
    return fig


if __name__ == "__main__":
    main()
