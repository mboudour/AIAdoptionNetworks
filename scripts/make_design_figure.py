"""Study-design schematic (Fig. 1 of the Scientometrics version).

Panel a: corpus -> researchers -> risk set -> first-mention events, with the counts
reported in the sample-flow table (results/tables_rev3, Table S1).
Panel b: the risk-set rules and the two exposure histories for one researcher-family pair.

Usage:  python make_design_figure.py <out_dir>
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig = plt.figure(figsize=(7.2, 4.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")

def box(x, y, w, h, txt):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#EEF2F7", ec="#3A4A5E", lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.9, linespacing=1.3)

def arrow(x0, y0, x1, y1, color="#3A4A5E", ls="-", shrink=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=shrink))

ax.text(1, 54.5, "a", fontsize=10, fontweight="bold", va="top")
ax.text(4, 54.3, "Sample construction", fontsize=9, va="top")
bw, bh, by = 22, 11.5, 37
xs = [1.5, 26, 50.5, 75]
txts = ["Corpus\n537,035 articles, 2012–2025,\nno Information and Computing\nSciences code, naming ≥1 of\n8 model families (Dimensions)",
        "Researchers\n1,593,340 with Dimensions\nidentifiers; entry year = first\narticle in the corpus",
        "Risk set\nresearcher–family–years after\nentry with ≥1 corpus article;\nfamily released, not yet\nmentioned: 3,751,258",
        "Event\nfirst mention of the family\nin that year: 362,897\n(entry-year mentions\nare not events)"]
for x, t in zip(xs, txts):
    box(x, by, bw, bh, t)
for x in xs[:-1]:
    arrow(x + bw + 0.5, by + bh / 2, x + bw + 2.4, by + bh / 2, shrink=0)

ax.text(1, 31.0, "b", fontsize=10, fontweight="bold", va="top")
ax.text(4, 30.8, "Exposure and outcome for researcher i and family g", fontsize=9, va="top")
yl = 13.5
ax.plot([5, 92], [yl, yl], color="#3A4A5E", lw=0.9)
years = [(12, "t₀ (entry year)", "first corpus article;\nnot at risk", "#BBBBBB"),
         (35, "t₁", "publishes, no mention\nof g: at risk, y = 0", "#3A4A5E"),
         (58, "t₂", "no corpus article:\nnot observed", "#BBBBBB"),
         (81, "t₃", "publishes, first mention\nof g: y = 1, leaves\nthe risk set", "#B0302A")]
for x, lab, desc, col in years:
    ax.plot([x], [yl], marker="o", ms=7, color=col, mec="white", mew=0.8, zorder=3)
    ax.text(x, yl - 2.0, lab, ha="center", va="top", fontsize=7.5)
    ax.text(x, yl - 5.2, desc, ha="center", va="top", fontsize=7)
ax.text(5, 26.0, "Coauthor exposure E: prior coauthors of i whose earlier articles mention g",
        fontsize=7, color="#1F5F8B", va="center")
ax.text(5, 20.6, "Citation exposure C: distinct earlier corpus articles mentioning g that i has cited,\n"
        "counted from the year after the first citation", fontsize=7, color="#7A4E10", va="center", linespacing=1.3)
arrow(60, 25.6, 80.6, yl + 0.6, color="#1F5F8B")
arrow(57, 19.0, 80.2, yl + 0.4, color="#7A4E10", ls="--")
fig.savefig(f"{out}/fig0_design.png", dpi=400, bbox_inches="tight")
plt.close(fig)
print("wrote", f"{out}/fig0_design.png")
