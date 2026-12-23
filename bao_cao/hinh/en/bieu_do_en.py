"""English versions of the data charts of the report (same data and look as the Vietnamese ones).

Writes into bao_cao/hinh/en/: bai_theo_nam.png, nhan_tay.png, hist_diem.png, muc_theo_nguon.png,
diem_theo_nam.png. Data: tagged article table and E3 score table, articles published up to the end of 2025.
Run from the repo root: .venv/Scripts/python.exe bao_cao/hinh/en/bieu_do_en.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DPI = 200

plt.rcParams.update({
    "font.family": "Arial", "font.size": 11, "axes.edgecolor": "#888888", "axes.linewidth": 0.9,
    "axes.labelcolor": "#222222", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")

SITES = [("vietstock.vn", "Vietstock", "#257de0"), ("stockbiz.vn", "Stockbiz", "#f47230"),
         ("dantri.com.vn", "Dân trí", "#00b894"), ("baodautu.vn", "Báo Đầu tư", "#f2a600")]
LEVELS = [("negative", "Negative", "#d9363a"), ("neutral-negative", "Slightly negative", "#f2a3a4"),
          ("neutral", "Neutral", "#c9c9c9"), ("positive-neutral", "Slightly positive", "#9dc8f7"),
          ("positive", "Positive", "#1b64be")]
THRESHOLD = 0.30


def save(fig, name):
    """Lưu biểu đồ thành ảnh PNG."""
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(OUT / name)


def load():
    """Đọc bảng bài và bảng điểm, chỉ lấy bài tới hết 2025."""
    arts = pd.read_csv(ROOT / "data_news/firm_extract/equity_news_articles.csv",
                       usecols=["article_id", "publication_date", "domain_norm"])
    arts["year"] = pd.to_datetime(arts.publication_date).dt.year
    arts = arts[arts.year <= 2025]
    scores = pd.read_parquet(ROOT / "data_news/sentiment/article_scores_E3.parquet",
                             columns=["article_id", "domain_norm", "level", "net_sentiment_score"])
    scores = scores.merge(arts[["article_id", "year"]], on="article_id")
    s = scores.net_sentiment_score
    disp = scores.level.copy()
    disp[(disp == "positive") & (s.abs() < THRESHOLD)] = "positive-neutral"
    disp[(disp == "negative") & (s.abs() < THRESHOLD)] = "neutral-negative"
    scores["display"] = disp
    return arts, scores


def bai_theo_nam(arts):
    """Biểu đồ số bài theo năm và nguồn."""
    t = arts.groupby(["year", "domain_norm"]).size().unstack(fill_value=0)
    assert t.values.sum() == 412_114, t.values.sum()
    fig, ax = plt.subplots(figsize=(7.9, 3.95))
    bottom = np.zeros(len(t))
    for key, name, color in SITES:
        ax.bar(t.index, t[key], bottom=bottom, color=color, label=name, width=0.75, edgecolor="white", linewidth=0.8)
        bottom += t[key].values
    ax.set_ylabel("Articles")
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_xticks(range(2010, 2026, 2))
    ax.grid(axis="x", visible=True)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=11, handlelength=2.6, columnspacing=2.2)
    ax.set_ylim(0, 60_500)
    save(fig, "bai_theo_nam.png")


def nhan_tay():
    """Biểu đồ số bài gán nhãn tay ở mỗi mức."""
    counts = [477, 340, 642, 257, 315]
    fig, ax = plt.subplots(figsize=(4.1, 3.4))
    x = np.arange(5)
    ax.bar(x, counts, color=[c for _, _, c in LEVELS], width=0.7)
    for i, v in enumerate(counts):
        ax.text(i, v + 8, str(v), ha="center", va="bottom", fontsize=11)
    ax.set_xticks(x, ["Negative", "Slightly\nnegative", "Neutral", "Slightly\npositive", "Positive"], fontsize=9)
    ax.set_ylabel("Articles")
    ax.set_ylim(0, 720)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Five-level labels ({sum(counts):,} articles)", loc="left", fontsize=11)
    save(fig, "nhan_tay.png")


def hist_diem(scores):
    """Biểu đồ phân bố điểm sentiment."""
    fig, ax = plt.subplots(figsize=(7.9, 3.2))
    bins = np.linspace(-1, 1, 61)
    data = [scores.loc[scores.display == k, "net_sentiment_score"] for k, _, _ in LEVELS]
    ax.hist(data, bins=bins, stacked=True, color=[c for _, _, c in LEVELS],
            label=[n for _, n, _ in LEVELS], edgecolor="white", linewidth=0.4)
    for x in (-THRESHOLD, THRESHOLD):
        ax.axvline(x, color="#555555", linestyle="--", linewidth=1)
    ax.text(THRESHOLD + 0.01, ax.get_ylim()[1] * 0.93, "threshold 0.30", fontsize=10, color="#666666", va="top")
    ax.set_xlim(-1.1, 1.1)
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_ylabel("Articles")
    ax.set_xlabel("Article sentiment score = P(pos) − P(neg) + 0.5·(P(slightly pos) − P(slightly neg))")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10.5, handlelength=1.4,
              columnspacing=1.4)
    save(fig, "hist_diem.png")


def muc_theo_nguon(scores):
    """Biểu đồ tỉ lệ 5 mức theo từng nguồn."""
    order = ["vietstock.vn", "stockbiz.vn", "baodautu.vn", "dantri.com.vn"]
    names = {k: n for k, n, _ in SITES}
    t = (scores.groupby(["domain_norm", "display"]).size().unstack(fill_value=0)
         .loc[order, [k for k, _, _ in LEVELS]])
    pct = t.div(t.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(7.9, 3.2))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for (key, name, color), dark in zip(LEVELS, [True, False, False, False, True]):
        v = pct[key].values
        ax.barh(y, v, left=left, color=color, label=name, height=0.58, edgecolor="white", linewidth=1.2)
        for yi, li, vi in zip(y, left, v):
            ax.text(li + vi / 2, yi, f"{vi:.0f}%", ha="center", va="center", fontsize=10.5,
                    color="white" if dark else "#222222")
        left += v
    ax.set_yticks(y, [names[k] for k in order], fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of articles (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=10.5, handlelength=1.4,
              columnspacing=1.4)
    save(fig, "muc_theo_nguon.png")


def diem_theo_nam(scores):
    """Biểu đồ điểm trung bình theo năm và nguồn."""
    g = scores.groupby(["domain_norm", "year"]).net_sentiment_score.agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= 300]
    fig, ax = plt.subplots(figsize=(7.9, 3.85))
    ax.axhline(0, color="#999999", linewidth=1)
    ends = []
    for key, name, color in SITES:
        d = g[g.domain_norm == key].sort_values("year")
        ax.plot(d.year, d["mean"], color=color, linewidth=2.2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.8)
        ends.append([d["mean"].iloc[-1], name, d.year.iloc[-1]])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for yv, name, x in ends:
        ax.text(x + 0.25, yv, name, va="center", fontsize=11)
    ax.set_xlim(2009.5, 2028.0)
    ax.set_xticks(range(2010, 2026, 2))
    ax.set_ylabel("Mean sentiment score (−1…+1)")
    save(fig, "diem_theo_nam.png")


if __name__ == "__main__":
    arts, scores = load()
    assert len(scores) == 257_619, len(scores)
    print(scores.display.value_counts().to_dict())
    bai_theo_nam(arts)
    nhan_tay()
    hist_diem(scores)
    muc_theo_nguon(scores)
    diem_theo_nam(scores)
