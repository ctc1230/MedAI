"""Plot every time-classification result so far, one file per graph/table.

Usage:
    python 06_plot_results.py --probs work/time_classifier/time_classifier_probs.csv --out figures

Outputs (in --out):
    table_results.csv / table_results.md / table_results.png   all numbers
    fig1_accuracy_dots.png      balanced accuracy on 3 tests, every feature set
    fig2_confusion.png          raw proteins vs OmicsFM confusion matrices
    fig3_mtptds_curves.png      mtPTDS mean P(6/24/48 h) vs real time, per feature set

The summary numbers come from time_classifier.txt (test split) and
validation_summary.json (OmicsFM, validation split). Edit RESULTS when you have
new runs. The mtPTDS curves are computed from the probs CSV.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- numbers
# None = not run yet
RESULTS = [
    # name, dims, C, acc, bal_acc, log_loss, ece, unseen_cell_line, mt_bal_6_24_48, mt_spearman, split
    ("Raw proteins",            5044, 0.01, 0.875, 0.875, 0.331, 0.039, 0.643, 0.663, 0.660,  "test"),
    ("OmicsFM",                  256, 1.0,  0.459, 0.457, 1.019, None,  None,  None,  None,   "val"),
    ("PCA top 10",                10, 1.0,  0.368, 0.367, 1.093, 0.004, 0.340, 0.373, 0.239,  "test"),
    ("Instrument + cell line",    22, 0.01, 0.343, 0.340, 1.098, 0.008, None,  0.336, -0.017, "test"),
]
COLS = ["Features", "Dims", "C", "Accuracy", "Balanced acc", "Log loss", "ECE",
        "Unseen cell line", "mtPTDS 6/24/48", "mtPTDS Spearman", "Split"]

CONFUSION = {
    "Raw proteins (test)": np.array([[192, 12, 3], [18, 163, 22], [1, 20, 178]]),
    "OmicsFM (validation)": np.array([[124, 53, 35], [72, 68, 61], [39, 71, 89]]),
}

# prefix in the probs CSV -> display name
CURVE_SETS = {"proteins": "Raw proteins", "pca10": "PCA top 10"}

TIMES = ["6 h", "24 h", "48 h"]
C_TEST, C_LOLO, C_MT = "#990f3d", "#0d7680", "#b07a12"   # dot colours
C_P = ["#0d7680", "#b07a12", "#990f3d"]                  # P(6), P(24), P(48)
CHANCE = 1 / 3

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def table(out):
    df = pd.DataFrame(RESULTS, columns=COLS)
    df.to_csv(os.path.join(out, "table_results.csv"), index=False)
    shown = df.copy()
    for c in COLS[3:10]:
        shown[c] = shown[c].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
    with open(os.path.join(out, "table_results.md"), "w") as f:
        f.write("| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n")
        for _, r in shown.iterrows():
            f.write("| " + " | ".join(str(v) for v in r) + " |\n")
    fig, ax = plt.subplots(figsize=(14, 2.6))
    ax.axis("off")
    t = ax.table(cellText=shown.values, colLabels=COLS, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.5)
    for j in range(len(COLS)):
        t[1, j].set_text_props(weight="bold")     # highlight raw proteins
        t[0, j].set_facecolor("#eee")
    ax.set_title("Time classification results (balanced accuracy: chance = 0.333)", loc="left")
    fig.savefig(os.path.join(out, "table_results.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(shown.to_string(index=False))


def accuracy_dots(out):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = [r[0] for r in RESULTS][::-1]
    for i, r in enumerate(RESULTS[::-1]):
        vals = [v for v in (r[4], r[7], r[8]) if v is not None]
        if len(vals) > 1:
            ax.plot([min(vals), max(vals)], [i, i], color="#ddd", lw=3, zorder=1)
        for v, c, lab in ((r[7], C_LOLO, "Unseen cell line (leave one out)"),
                          (r[8], C_MT, "New dataset mtPTDS, 6/24/48 h"),
                          (r[4], C_TEST, "PTDS held-out test")):
            if v is not None:
                ax.scatter(v, i, s=90, color=c, zorder=3, edgecolor="white",
                           label=lab if i == len(RESULTS) - 1 else None)
    ax.axvline(CHANCE, ls="--", color="grey", lw=1)
    ax.text(CHANCE + 0.005, -0.45, "chance", color="grey", fontsize=9)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0.3, 0.92)
    ax.set_xlabel("Balanced accuracy")
    ax.set_title("Only raw proteins rise well above chance", loc="left", weight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "OmicsFM: validation split only; harder tests not run yet.",
             fontsize=8, color="grey")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, "fig1_accuracy_dots.png"), dpi=200)
    plt.close(fig)


def confusion(out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (title, m), cmap in zip(axes, CONFUSION.items(), ("Reds", "GnBu")):
        p = m / m.sum(1, keepdims=True)
        ax.imshow(p, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]}\n{p[i, j]:.0%}", ha="center", va="center",
                        color="white" if p[i, j] > 0.5 else "black")
        ax.set_xticks(range(3), TIMES)
        ax.set_yticks(range(3), TIMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title}, n = {m.sum()}")
    fig.suptitle("Raw proteins confuse neighbouring times; OmicsFM spreads its errors",
                 x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_confusion.png"), dpi=200)
    plt.close(fig)


def mtptds_curves(out, probs_path):
    d = pd.read_csv(probs_path)
    d = d[~d["treatment"].astype(str).str.upper().isin(["DMSO", "BLK"])]   # treated only
    spear = {r[0]: r[9] for r in RESULTS}
    fig, axes = plt.subplots(1, len(CURVE_SETS), figsize=(14, 3.6), sharey=True)
    for ax, (key, name) in zip(axes, CURVE_SETS.items()):
        cols = [f"{key}_logreg_p6h", f"{key}_logreg_p24h", f"{key}_logreg_p48h"]
        m = d.groupby("time_h")[cols].mean()
        for c, col, lab in zip(C_P, cols, ["P(6 h)", "P(24 h)", "P(48 h)"]):
            ax.plot(m.index, m[col], "-o", ms=3, color=c, lw=2, label=lab)
        for t in (6, 24, 48):
            ax.axvline(t, color="grey", alpha=0.3, lw=1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("mtPTDS real time (h)")
        ax.set_title(f"{name}  (ρ = {spear[name]:.2f})", loc="left")
    axes[0].set_ylabel("Mean probability")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("On the new dataset, only raw proteins track time from 2 h to 60 h "
                 "(grey lines = trained times)", x=0.01, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_mtptds_curves.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="work/time_classifier/time_classifier_probs.csv")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    table(a.out)
    accuracy_dots(a.out)
    confusion(a.out)
    mtptds_curves(a.out, a.probs)
    print("saved to", os.path.abspath(a.out))
