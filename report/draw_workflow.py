"""Draw images/08_workflow.png, the system overview used in the report, README and slides."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, LINE, BLUE = "#1f2a44", "#8a93a6", "#257de0"
fig, ax = plt.subplots(figsize=(11, 4.9), dpi=200)
ax.set(xlim=(0, 110), ylim=(0, 49))
ax.axis("off")


def box(x, y, w, h, title, sub="", fill="#ffffff", edge=LINE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2 + (1.5 if sub else 0), title, ha="center", va="center", fontsize=10, color=INK, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=8, color="#4a5368", linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.4, shrinkA=0, shrinkB=0))


ax.text(0, 47, "Built once, offline (Google Colab)", fontsize=10, color=BLUE, weight="bold")
top = [("MedQuAD", "9 NIH/CDC\ncollections"), ("Clean", "markup, empties,\nduplicates"), ("Sample", "5,154 answers,\n1,704 topics"),
       ("Chunk", "50-word overlap,\ntopic in front"), ("Features", "TF-IDF, BGE,\nK-means topics")]
for i, (t, s) in enumerate(top):
    box(i * 22.75, 33.5, 19, 10.5, t, s)
    if i:
        arrow(i * 22.75 - 3.75, 38.75, i * 22.75, 38.75)

ax.text(0, 26.5, "For every question, in the live app (Streamlit)", fontsize=10, color=BLUE, weight="bold")
box(0, 11, 14, 10.5, "Question", "plain language")
box(18.5, 11, 16, 10.5, "Safety check", "emergency,\ndiagnosis, dosing")
for y, t in ((20, "TF-IDF"), (13.25, "Dense K-NN"), (6.5, "K-means filtered")):
    box(40, y, 19, 5.6, t, fill="#eaf2fd", edge=BLUE)
    arrow(34.5, 16.25, 40, y + 2.8)
    arrow(59, y + 2.8, 64.5, 16.25)
box(64.5, 11, 18, 10.5, "Top passages", "similar enough?")
box(89, 11, 21, 10.5, "Cited answer", "language model,\npassages only")
arrow(14, 16.25, 18.5, 16.25)
arrow(82.5, 16.25, 89, 16.25)
box(89, 0, 21, 6, "“Not found”", edge="#c98a1b")
ax.plot([73.5, 73.5], [11, 3], color=LINE, lw=1.4)
arrow(73.5, 3, 89, 3)
arrow(99.5, 11, 99.5, 6)
ax.plot([100.5, 100.5, 49.5], [33.5, 29.8, 29.8], color=LINE, lw=1.2, ls="--")
arrow(49.5, 29.8, 49.5, 25.6)
plt.savefig(Path(__file__).resolve().parent.parent / "images" / "08_workflow.png", bbox_inches="tight", pad_inches=0.1)
