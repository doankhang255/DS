"""Figure 2.1 of the English report: overall architecture (same layout as hinh/kien_truc.png).
Run: python bao_cao/hinh/en/kien_truc.py"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Arial"
fig, ax = plt.subplots(figsize=(13.4, 8.3))
ax.set_xlim(0, 1340)
ax.set_ylim(830, 0)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#777777", fs=13.5, lw=1.6, r=12):
    """Vẽ 1 ô có chữ."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(p, q, color="#555555", ls="-", lw=1.8, rad=0.0):
    """Vẽ mũi tên nối 2 ô."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def label(x, y, text):
    """Ghi chữ cạnh mũi tên."""
    ax.text(x, y, text, ha="center", va="center", fontsize=12.5, color="#666666",
            bbox=dict(fc="white", ec="none", pad=1.5))


# layers
box(25, 32, 1290, 268, "", "white", ec="#BBBBBB", lw=1.5, r=16)
ax.text(48, 68, "Data processing layer (batch on the corpus, or new articles only)", fontsize=13.5,
        color="#555555", va="center")
box(25, 347, 1290, 243, "", "white", ec="#BBBBBB", lw=1.5, r=16)
ax.text(48, 382, "Storage and serving layer", fontsize=13.5, color="#555555", va="center")

blue, green, yellow, red = "#F2F6FC", "#EAF5EA", "#FFF6E5", "#FBECEC"
# processing steps
xs = [58, 375, 692, 1004]
texts = ["1. Collection\nCrawlers for 4 sites\n(raw parquet)",
         "2. Cleaning\nsite-specific rules\n(clean parquet)",
         "3. Ticker tagging,\nclassification\n6 article types\n≤ 1 subject company",
         "4. Sentiment\nPhoBERT, 5 levels\nscore −1…+1"]
for x, t in zip(xs, texts):
    box(x, 132, 278, 143, t, blue)
for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + 286, 203), (b - 8, 203))

# storage and serving
box(58, 434, 278, 132, "Cloudflare R2\ncontent + leads,\nmodels, state", yellow)
box(366, 434, 342, 132, "Neon (PostgreSQL)\nmetadata, article–company\npairs, sentiment scores", green)
box(731, 434, 268, 132, "FastAPI backend\nread-only, cached", blue)
box(1042, 434, 272, 132, "Web\nHTML / CSS / JS", blue)
arrow((708, 500), (723, 500))
arrow((999, 500), (1034, 500))

# bottom row
box(58, 686, 408, 132, "GitHub Actions: Update button\nre-runs steps 1–4 for new articles,\nwrites Neon and R2", red)
box(874, 686, 292, 132, "User\n(browser)", "white")

# cross-layer arrows
arrow((470, 275), (200, 428), color="#999999", ls="--")
label(292, 342, "content")
arrow((1140, 275), (560, 428))
label(875, 334, "sentiment scores, article–company pairs")
arrow((205, 431), (840, 431), color="#999999", ls="--")
label(540, 410, "lead (single article)")
arrow((1158, 572), (1063, 678))
arrow((866, 750), (476, 750), color="#999999", ls=(0, (2, 2)))
label(670, 731, "click Update")
arrow((282, 680), (282, 574), color="#999999", ls=(0, (2, 2)))

out = Path(__file__).with_name("kien_truc.png")
fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.05, facecolor="white")
print(out)
