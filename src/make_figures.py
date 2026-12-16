"""Figures for the IEEE paper. Usage: python src/make_figures.py <results_cpu> <out_dir> [<results_gpu>]"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, SURF = "#2b2a27", "#6b6a63", "#e6e5e0", "#ffffff"
ORDER = ["rule", "ner", "hybrid", "ner_wikineural", "hybrid_wikineural", "ner_kaznerd", "hybrid_kaznerd", "presidio"]
COL = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]))
NAME = {"rule": "Rules", "ner": "spaCy", "hybrid": "Rules + spaCy",
        "ner_wikineural": "mBERT", "hybrid_wikineural": "Rules + mBERT",
        "ner_kaznerd": "XLM-R", "hybrid_kaznerd": "Rules + XLM-R", "presidio": "Presidio"}
LANGS = ["en", "kk", "ru", "cs"]; LNAME = {"en": "English", "kk": "Kazakh", "ru": "Russian", "cs": "Code-switched"}

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.titlelocation": "left"})

S = pd.read_csv(f"{RES}/summary_by_language.csv")
E = pd.read_csv(f"{RES}/entity_level.csv")
L = pd.read_csv(f"{RES}/latency_per_prompt.csv")

def ci(s):
    lo, hi = s.split("-"); return float(lo), float(hi)

# ---------------------------------------------------------------- Fig. 2 recall by language
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), sharey=True)
n = len(ORDER); w = 0.86 / n; x = np.arange(len(LANGS))
for ax, (col, title) in zip(axes, [("recall_structured", "(a) Structured identifiers (IIN, IBAN, phone, e-mail)"),
                                   ("recall_unstructured", "(b) Names, locations and organisations")]):
    for i, p in enumerate(ORDER):
        sub = S[S.pipeline == p].set_index("lang").loc[LANGS]
        v = sub[col].values; lo_hi = np.array([ci(c) for c in sub[col + "_ci"]])
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, v, w * 0.82, color=COL[p], label=NAME[p], zorder=2, linewidth=0)
        ax.errorbar(xs, v, yerr=[v - lo_hi[:, 0], lo_hi[:, 1] - v], fmt="none", ecolor=INK, elinewidth=0.6, capsize=0, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([LNAME[l] for l in LANGS])
    ax.set_ylim(0, 1.04); ax.set_title(title)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); ax.tick_params(length=0, axis="x")
axes[0].set_ylabel("Recall (overlap)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=8, frameon=False, fontsize=7,
           handlelength=1.0, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/fig_recall_by_language.pdf"); fig.savefig(f"{OUT}/fig_recall_by_language.png", dpi=220); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3 recall vs latency (CPU and GPU)
GPU = sys.argv[3] if len(sys.argv) > 3 else None
LG = pd.read_csv(f"{GPU}/latency_per_prompt.csv") if GPU else None
fig, ax = plt.subplots(figsize=(3.5, 2.6))
lab_off = {"rule": (8, 0), "ner": (8, 0), "hybrid": (-58, -1), "ner_wikineural": (-30, 8),
           "hybrid_wikineural": (-78, -22), "ner_kaznerd": (8, -1), "hybrid_kaznerd": (8, 0), "presidio": (8, 0)}
HF = {"ner_wikineural", "hybrid_wikineural", "ner_kaznerd", "hybrid_kaznerd"}
for p in ORDER:
    med = L[L.pipeline == p].latency_ms.median()
    r = E[E.pipeline == p].hit.mean()
    mk = "s" if p.startswith("hybrid") else "o"
    if LG is not None and p in HF:
        g = LG[LG.pipeline == p].latency_ms.median()
        ax.plot([g, med], [r, r], color=COL[p], linewidth=0.9, linestyle=(0, (2, 1.5)), zorder=2)
        ax.scatter(g, r, s=40, marker=mk, facecolor=SURF, edgecolor=COL[p], linewidth=1.4, zorder=3)
    ax.scatter(med, r, s=40, marker=mk, color=COL[p], edgecolor=SURF, linewidth=1.0, zorder=3)
    arrow = dict(arrowstyle="-", color=INK2, linewidth=0.5, shrinkA=0, shrinkB=4) if p == "hybrid_wikineural" else None
    ax.annotate(NAME[p], (med, r), xytext=lab_off[p], textcoords="offset points", fontsize=6.8, color=INK, va="center",
                arrowprops=arrow)
ax.axvline(100, color=INK2, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
ax.text(115, 0.86, "100 ms\nbudget", fontsize=6.5, color=INK2, ha="left", va="center")
ax.set_xscale("log"); ax.set_xlim(0.05, 600); ax.set_ylim(0.56, 1.04)
ax.set_xlabel("Median time per prompt, ms (log scale)")
ax.set_ylabel("Recall, all entities")
ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); ax.xaxis.grid(True, which="major", color=GRID, linewidth=0.6, zorder=0)
ax.legend(handles=[Line2D([], [], marker="o", color=INK2, linestyle="", markersize=5, label="single, CPU"),
                   Line2D([], [], marker="s", color=INK2, linestyle="", markersize=5, label="hybrid, CPU"),
                   Line2D([], [], marker="o", markerfacecolor=SURF, markeredgecolor=INK2, linestyle="", markersize=5, label="same model, GPU")],
          loc="lower left", frameon=False, fontsize=6.3, handletextpad=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_tradeoff.pdf"); fig.savefig(f"{OUT}/fig_tradeoff.png", dpi=220); plt.close(fig)
print("ok")
