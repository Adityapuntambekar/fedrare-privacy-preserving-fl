"""
Draws the two figures of the AIME paper at their printed size (12.2 cm, the LNCS text width).

    python docs/aime/figures/draw.py [--results results/audit]

Reads saved result tables only: no model is trained and no patient file is opened.
Writes fig1_who_sees_what and fig2_exposure, each as .pdf (for the paper) and .png (to look at).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
CM = 1 / 2.54
INK, GREY, LINE = "#191919", "#666666", "#dddddd"
ORANGE, BLUE = "#f47230", "#257de0"          # ordinary, protected
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5, "text.color": INK, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=400)
    plt.close(fig)


def figure1():
    W, H = 12.2, 5.3
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    def box(x, y, w, h, text, edge=INK, face="white", bold=False, size=7.5, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge, lw=lw, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, weight="bold" if bold else "normal", zorder=4, linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=color, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=2)

    for x, w, face, title in ((2.55, 4.75, "#e9f1fc", "Hidden by encryption"), (7.5, 4.6, "#fdeee6", "Open to every partner hospital")):
        ax.add_patch(FancyBboxPatch((x, 0.1), w, H - 0.2, boxstyle="round,pad=0,rounding_size=0.15", fc=face, ec="none", zorder=0))
        ax.text(x + w / 2, H - 0.4, title, ha="center", va="center", size=8.5, weight="bold")
    ys = [3.7, 2.7, 1.7, 0.7]
    for k, y in enumerate(ys):
        box(0.1, y, 2.0, 0.72, f"Hospital {k + 1}" + (",\ncurious" if k == 3 else ""), edge=ORANGE if k == 3 else INK, lw=1.4 if k == 3 else 0.8)
        arrow(2.1, y + 0.36, 5.15, 2.56 + (1.5 - k) * 0.22)
    ax.text(5.72, 3.95, "each sends its sum\nplus a share of the noise,\nencrypted", ha="center", va="center", size=7, color=INK, linespacing=1.2)
    box(5.15, 1.9, 1.95, 1.32, "Server\nadds up,\ncannot read", size=7.5)
    arrow(7.1, 2.56, 8.0, 2.56)
    box(8.0, 1.9, 1.65, 1.32, "Shared\nmodel", bold=True)
    ax.text(8.82, 3.8, "opened only by\nall hospitals\ntogether", ha="center", va="center", size=7, linespacing=1.2)
    arrow(9.65, 2.56, 10.15, 2.56, ORANGE)
    box(10.15, 1.62, 1.85, 1.88, "Hospital 4\nasks: was\nthis patient\nin the data?", edge=ORANGE, lw=1.4)
    ax.text(9.8, 0.72, "Only the noise gives a guarantee", ha="center", va="center", size=7.5, style="italic")
    ax.text(4.92, 0.72, "The server sees no update", ha="center", va="center", size=7.5, style="italic")
    save(fig, "fig1_who_sees_what")


def figure2(results):
    patients = {t: pd.read_csv(os.path.join(results, f"patients_pbc_{t}.csv")).query("view == 'trajectory'") for t in ("fedavg", "dp_eps3")}
    counts = {t: pd.read_csv(os.path.join(results, f"groups_pbc_{t}.csv")).query("view == 'trajectory' and by == 'outcome'").set_index("group") for t in patients}
    heart = pd.read_csv(os.path.join(results, "rarity_heart_summary.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2 * CM, 6.9 * CM), sharey=True, gridspec_kw={"width_ratios": [1.75, 1]})
    fig.subplots_adjust(left=0.13, right=0.985, top=0.855, bottom=0.27, wspace=0.1)
    g = np.random.default_rng(1)

    under = a.get_xaxis_transform()              # x in patients' columns, y in parts of the panel's height
    row = dict(ha="center", va="center", transform=under)
    for i, (o, name) in enumerate((("alive", "Alive"), ("died", "Died"), ("transplant", "Transplant"))):
        a.text(i * 2.5 + 0.5, -0.37, name, size=8, weight="bold", **row)
        for j, (t, color, word) in enumerate((("fedavg", ORANGE, "ordinary"), ("dp_eps3", BLUE, "protected"))):
            v, x, q = patients[t].query("outcome == @o").auc_fpc.to_numpy(), i * 2.5 + j * 1.06, counts[t].loc[o]
            near = np.array([(np.abs(v - u) < 0.006).sum() for u in v])           # wider where patients crowd
            a.scatter(x + g.uniform(-1, 1, len(v)) * np.minimum(0.06 + 0.006 * near, 0.36), v, s=5, color=color, alpha=0.55, lw=0, zorder=2)
            a.plot([x - 0.42, x + 0.42], [v.mean()] * 2, color=INK, lw=1.3, zorder=4)
            a.text(x, -0.07, word, size=6.4, color=GREY, **row)
            a.text(x, -0.165, f"{v.mean():.3f}", size=7, **row)
            a.text(x, -0.26, f"{int(q.patients_individually_exposed)}/{int(q.patients)}", size=7, **row)
    for y, word in ((-0.165, "average"), (-0.26, "attack works")):
        a.text(-0.72, y, word, size=6.4, color=GREY, ha="right", va="center", transform=under)
    a.set_xlim(-0.62, 6.68)
    a.set_xticks([])
    a.set_ylabel("Exposure (0.5 = guessing)", labelpad=3)
    a.set_title("a  Liver disease", loc="left", size=8.5, weight="bold", pad=14)
    a.text(0, 1.035, "Each dot is one patient, each bar an average", transform=a.transAxes, size=6.6, color=GREY)

    x = np.arange(4)
    for group, color, mark, face in (("thinned", INK, "o", INK), ("others", "#8c8c8c", "s", "white")):
        q = heart[heart.group == group].sort_values("level")
        b.errorbar(x, q.auc, yerr=[q.auc - q.ci_low, q.ci_high - q.auc], color=color, lw=1.3, marker=mark, ms=4.2, mfc=face, mew=1, capsize=0, zorder=3)
    b.text(0.72, 0.742, "Patients with\nthe diagnosis", size=7, va="center", linespacing=1.15)
    b.text(0.05, 0.545, "Everyone else", size=7, va="center", color=GREY)
    b.set_xticks(x, ["5%", "10%", "25%", "50%"])
    b.set_xlim(-0.35, 3.35)
    b.set_xlabel("Share with the diagnosis", labelpad=3)
    b.set_title("b  Heart disease", loc="left", size=8.5, weight="bold", pad=14)
    b.text(0, 1.035, "Made rare or common", transform=b.transAxes, size=6.6, color=GREY)
    for s in (a, b):
        s.set_ylim(0.495, 0.83)
        s.set_yticks([0.5, 0.6, 0.7, 0.8])
        s.grid(axis="y", color=LINE, lw=0.5)
        s.set_axisbelow(True)
        s.spines[["top", "right", "left"]].set_visible(False)
        s.tick_params(length=0)
    save(fig, "fig2_exposure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "audit"))
    figure1()
    figure2(ap.parse_args().results)
