"""
Figures for the privacy-attack and evaluation-pitfall experiments.

  results/figures/fedrare_privacy_attacks.png   from results/attacks/
  results/figures/fedrare_pitfalls.png          from results/pitfalls/

Run after experiments/attacks.py and experiments/pitfalls.py.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "results", "figures")
FOCAL = "#C2410C"     # FedRare, as in the main figure
EXPOSED = "#374151"   # what an unencrypted server sees
GREY = "#9CA3AF"

STYLE = {
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
}


def attacks_figure():
    a = os.path.join(ROOT, "results", "attacks")
    mia = pd.read_csv(os.path.join(a, "membership_inference.csv"))
    rec = pd.read_csv(os.path.join(a, "gradient_reconstruction.csv"))
    stop = pd.read_csv(os.path.join(a, "early_stopping.csv"))
    n_rep = mia.repeat.nunique()

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6),
                             gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.35})
    ax = axes[0]
    for tgt, col, lab, dy, va in [
            ("hospital_update_plaintext", EXPOSED, "Each hospital's update (unencrypted server's view)", 0.022, "bottom"),
            ("global_model", GREY, "Averaged model (hospitals' view)", -0.045, "top")]:
        per = mia[mia.target == tgt].groupby(["round", "repeat"]).auc.mean().unstack()
        mu, sd = per.mean(1), per.std(1)
        ax.fill_between(mu.index, mu - sd, mu + sd, color=col, alpha=0.15, linewidth=0)
        ax.plot(mu.index, mu, color=col, lw=1.8)
        ax.text(mu.index[-1], mu.iloc[-1] + dy, lab, color=col, fontsize=7, va=va, ha="right")
    rounds = mia["round"].max()
    ax.plot([1, rounds], [0.5, 0.5], color=FOCAL, lw=1.8, ls="--")
    ax.text(rounds, 0.508, "FedRare server: ciphertext only, chance", color=FOCAL, fontsize=7, va="bottom", ha="right")
    med = int(stop.early_stopped_round.median())
    ax.axvline(med, color=GREY, lw=0.8, ls=":")
    ax.text(med + 0.4, 0.455, f"typical stopping round ({med})", fontsize=7, color="#4B5563", va="bottom")
    ax.set_xlim(0.5, rounds + 0.5)
    ax.set_ylim(0.45, 0.72)
    ax.set_xlabel("Training round")
    ax.set_ylabel("Membership-inference AUC")
    ax.set_title("Unencrypted updates reveal who was trained on")

    ax = axes[1]
    g = (rec.assign(frac=rec.recovered / rec.batch_size)
         .groupby(["batch_size", "repeat"]).frac.mean().unstack())
    bs = g.index.to_numpy()
    ax.plot(bs, g.mean(1) * 100, color=EXPOSED, lw=1.5, marker="o", ms=4)
    for b in bs:
        ax.scatter(np.full(g.shape[1], b) * np.exp(np.random.default_rng(int(b)).uniform(-0.06, 0.06, g.shape[1])),
                   g.loc[b] * 100, s=5, color=EXPOSED, alpha=0.25, linewidths=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.set_ylim(-5, 108)
    ax.set_xlabel("Patients in one gradient step")
    ax.set_ylabel("Patients recovered exactly (%)")
    ax.set_title("One gradient step exposes lab values")

    for ax, letter in zip(axes, "ab"):
        ax.text(-0.02, 1.1, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", ha="right")
    out = os.path.join(FIG_DIR, "fedrare_privacy_attacks.png")
    fig.savefig(out)
    print("[report_privacy]", out, f"(n = {n_rep} splits)")
    return fig


def pitfalls_figure():
    per = pd.read_csv(os.path.join(ROOT, "results", "pitfalls", "per_repeat.csv"))
    order = ["correct", "leaky_preprocess", "test_selection", "training_metric",
             "original_protocol", "original_protocol_true_test"]
    names = {"correct": "Correct protocol",
             "leaky_preprocess": "+ scaling fitted on all patients",
             "test_selection": "+ round picked on test set",
             "training_metric": "+ scored on training patients",
             "original_protocol": "First FedRare version, as reported",
             "original_protocol_true_test": "First FedRare version, true test"}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    rng = np.random.default_rng(0)
    for ax, k, lab in [(axes[0], "accuracy", "Accuracy (3 outcomes)"),
                       (axes[1], "auroc_death", "AUROC, predicting death")]:
        base = per[per.condition == "correct"][k].median()
        ax.axvline(base, color=FOCAL, lw=0.9, ls="--", zorder=0)
        for i, c in enumerate(order[::-1]):
            v = per[per.condition == c][k].to_numpy()
            col = FOCAL if c == "correct" else (EXPOSED if c == "original_protocol" else GREY)
            ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=7, color=col, alpha=0.55, linewidths=0)
            ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=col, lw=2)
        ax.set_xlabel(lab)
        ax.margins(x=0.08, y=0.06)
    axes[0].set_yticks(range(len(order)), [names[c] for c in order[::-1]])
    axes[0].get_yticklabels()[-1].set_color(FOCAL)
    axes[0].set_title("Reporting mistakes inflate results")
    out = os.path.join(FIG_DIR, "fedrare_pitfalls.png")
    fig.savefig(out)
    print("[report_privacy]", out)
    return fig


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update(STYLE)
    attacks_figure()
    pitfalls_figure()
