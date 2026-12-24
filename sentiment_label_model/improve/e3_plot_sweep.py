"""Vẽ đường học từ kết quả e3_lr_sweep.py (sentiment_label_model/data/sweep/).

Ra (cùng thư mục, thư mục con plots/):
  sweep_f1_by_epoch.png  macro-F1 ngoài fold theo epoch, mỗi nhánh một ô, mỗi lr một đường (dải = ±1 độ lệch chuẩn
                         giữa 5 fold), chấm tròn = epoch tốt nhất.
  sweep_loss.png         train loss (trung bình 5 fold, theo bước, quy ra epoch) và val loss (cuối mỗi epoch),
                         hàng = nhánh, cột = lr.

Val loss: cross-entropy có trọng số lớp (cùng công thức trọng số với lúc train) trên xác suất ĐÃ GỘP theo bài.
Train loss tính trên từng đoạn (chunk) -> hai đường cùng đơn vị nhưng không trùng hẳn định nghĩa: xem xu hướng
(val loss đi lên trong khi train loss vẫn giảm = bắt đầu overfit), đừng so độ cao tuyệt đối.

    python sentiment_label_model/improve/e3_plot_sweep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sentiment_label_model.model import common  # noqa: E402

SWEEP = common.DATA_DIR / "sweep"
PLOTS = SWEEP / "plots"
# bảng màu mặc định (light): slot 1-3 đã kiểm tra phân biệt được với mù màu khi đủ cả 3
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ARM_NAME = {"dapt": "Xuất phát từ DAPT", "nodapt": "Xuất phát từ PhoBERT-base-v2"}
LR_ORDER = ["5e-6", "1e-5", "2e-5", "5e-5"]
# màu theo lr, cố định (thêm lr mới không đổi màu các lr cũ); 4 màu đã chạy validate_palette (light)
LR_COLOR = {"1e-5": SLOTS[0], "2e-5": SLOTS[1], "5e-5": SLOTS[2], "5e-6": SLOTS[3]}


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def load() -> dict[tuple[str, str], tuple[pd.DataFrame, dict]]:
    runs = {}
    for path in sorted(SWEEP.glob("oof_*.csv")):
        arm, lr = path.stem[len("oof_"):].split("_lr")
        log_path = SWEEP / f"log_{arm}_lr{lr}.json"
        logs = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
        runs[(arm, lr)] = (pd.read_csv(path, encoding="utf-8-sig"), logs)
    return runs


def f1_by_epoch(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for epoch, g in df.groupby("epoch"):
        folds = [f1_score(h["ground_truth_label"], h["predicted_label"], labels=common.FINE_LABELS,
                          average="macro", zero_division=0) for _, h in g.groupby("fold")]
        rows.append({"epoch": epoch, "mean": np.mean(folds), "std": np.std(folds, ddof=1),
                     "oof": f1_score(g["ground_truth_label"], g["predicted_label"], labels=common.FINE_LABELS,
                                     average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def val_loss_by_epoch(df: pd.DataFrame) -> pd.DataFrame:
    """CE có trọng số lớp, trung bình theo fold, cho mỗi epoch."""
    labels = common.FINE_LABELS
    index = {label: i for i, label in enumerate(labels)}
    rows = []
    for epoch, g in df.groupby("epoch"):
        per_fold = []
        for _, h in g.groupby("fold"):
            y = h["ground_truth_label"].map(index).to_numpy()
            p = np.clip(h[[f"prob5_{label}" for label in labels]].to_numpy()[np.arange(len(h)), y], 1e-12, 1)
            counts = np.bincount(y, minlength=len(labels))
            weights = len(y) / (len(labels) * np.maximum(counts, 1))
            w = weights[y]
            per_fold.append(float((w * -np.log(p)).sum() / w.sum()))
        rows.append({"epoch": epoch, "val_loss": np.mean(per_fold)})
    return pd.DataFrame(rows)


def train_loss_curve(logs: dict) -> pd.DataFrame:
    frames = [pd.DataFrame(records)[["epoch", "loss"]] for records in logs.values() if records]
    if not frames:
        return pd.DataFrame(columns=["epoch", "loss"])
    all_ = pd.concat(frames)
    all_["bin"] = (all_["epoch"] * 10).round() / 10  # gộp 5 fold theo ô 0,1 epoch
    curve = all_.groupby("bin")["loss"].mean().reset_index().rename(columns={"bin": "epoch"})
    curve["loss"] = curve["loss"].rolling(5, center=True, min_periods=1).mean()
    return curve


def plot_f1(runs) -> Path:
    arms = [a for a in ARM_NAME if any(k[0] == a for k in runs)]
    fig, axes = plt.subplots(1, len(arms), figsize=(6.2 * len(arms), 4.2), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        lrs = [lr for lr in LR_ORDER if (arm, lr) in runs] + sorted(
            lr for (a, lr) in runs if a == arm and lr not in LR_ORDER)
        for slot, lr in enumerate(lrs):
            color = LR_COLOR.get(lr, "#888888")
            t = f1_by_epoch(runs[(arm, lr)][0])
            ax.fill_between(t["epoch"], t["mean"] - t["std"], t["mean"] + t["std"], color=color, alpha=0.12,
                            linewidth=0)
            best = t.loc[t["oof"].idxmax()]
            ax.plot(t["epoch"], t["oof"], color=color, linewidth=2,
                    label=f"lr {lr}  (tốt nhất {best['oof']:.3f} ở epoch {int(best['epoch'])})")
            ax.plot(best["epoch"], best["oof"], "o", color=color, markersize=8, markeredgecolor="white",
                    markeredgewidth=2, zorder=5)
        ax.set_title(ARM_NAME[arm], fontsize=11, color=TEXT, loc="left")
        ax.set_xlabel("Epoch", color=TEXT2)
        max_ep = int(max(runs[(arm, lr)][0]["epoch"].max() for lr in lrs))
        ax.set_xticks(range(1, max_ep + 1, 1 if max_ep <= 10 else 2))
        style(ax)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0][0].set_ylabel("Macro-F1 ngoài fold (Tune, 5 lớp)", color=TEXT2)
    fig.suptitle("Macro-F1 theo epoch - 5-fold CV trên Tune (dải: ±1 độ lệch chuẩn giữa các fold)",
                 fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    out = PLOTS / "sweep_f1_by_epoch.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def plot_loss(runs) -> Path:
    arms = [a for a in ARM_NAME if any(k[0] == a for k in runs)]
    lrs = [lr for lr in LR_ORDER if any(k[1] == lr for k in runs)] + sorted(
        {lr for (_, lr) in runs} - set(LR_ORDER))
    fig, axes = plt.subplots(len(arms), len(lrs), figsize=(4.4 * len(lrs), 3.4 * len(arms)), sharex=True,
                             sharey=True, squeeze=False)
    for i, arm in enumerate(arms):
        for j, lr in enumerate(lrs):
            ax = axes[i][j]
            style(ax)
            if (arm, lr) not in runs:
                ax.text(0.5, 0.5, "chưa có", transform=ax.transAxes, ha="center", color=TEXT2)
                continue
            df, logs = runs[(arm, lr)]
            tr = train_loss_curve(logs)
            va = val_loss_by_epoch(df)
            ax.plot(tr["epoch"], tr["loss"], color=SLOTS[0], linewidth=2, label="Train loss")
            ax.plot(va["epoch"], va["val_loss"], color=SLOTS[1], linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.5, label="Val loss (cuối epoch)")
            best = va.loc[va["val_loss"].idxmin()]
            ax.axvline(best["epoch"], color="#999999", linewidth=0.8, linestyle=(0, (3, 3)))
            ax.set_title(f"{ARM_NAME[arm]} · lr {lr}", fontsize=9.5, color=TEXT, loc="left")
            if i == len(arms) - 1:
                ax.set_xlabel("Epoch", color=TEXT2)
            if j == 0:
                ax.set_ylabel("Cross-entropy có trọng số", color=TEXT2)
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Train loss và val loss (trung bình 5 fold; vạch đứt = epoch val loss thấp nhất)",
                 fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    out = PLOTS / "sweep_loss.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def plot_config(runs, arm: str, lr: str, holdout: dict) -> Path:
    """Một hình cho một cấu hình: trái = train/val loss, phải = val macro-F1; vạch đứt = epoch chọn theo CV.
    Cùng thang trục ở mọi cấu hình để so được giữa các hình."""
    df, logs = runs[(arm, lr)]
    tr, va, f1 = train_loss_curve(logs), val_loss_by_epoch(df), f1_by_epoch(df)
    best = int(f1.loc[f1["oof"].idxmax(), "epoch"])
    fig, (ax_l, ax_f) = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax in (ax_l, ax_f):
        style(ax)
        ax.axvline(best, color="#999999", linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xlabel("Epoch", color=TEXT2)
        max_ep = int(df["epoch"].max())
        ax.set_xticks(range(0 if ax is ax_l else 1, max_ep + 1, 1 if max_ep <= 10 else 2))
    ax_l.plot(tr["epoch"], tr["loss"], color=SLOTS[0], linewidth=2, label="Train loss")
    ax_l.plot(va["epoch"], va["val_loss"], color=SLOTS[1], linewidth=2, marker="o", markersize=5,
              markeredgecolor="white", markeredgewidth=1.5, label="Val loss (cuối epoch)")
    ax_l.set_ylim(0, 1.9)
    ax_l.set_ylabel("Cross-entropy có trọng số", color=TEXT2)
    ax_l.set_title("Loss (trung bình 5 fold)", fontsize=10, color=TEXT, loc="left")
    ax_l.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax_f.fill_between(f1["epoch"], f1["mean"] - f1["std"], f1["mean"] + f1["std"], color=SLOTS[0], alpha=0.12,
                      linewidth=0, label="±1 độ lệch chuẩn giữa fold")
    ax_f.plot(f1["epoch"], f1["oof"], color=SLOTS[0], linewidth=2, marker="o", markersize=5,
              markeredgecolor="white", markeredgewidth=1.5, label="Val macro-F1 (gộp 5 fold)")
    ax_f.set_ylim(0.30, 0.75)
    ax_f.set_ylabel("Macro-F1 (5 lớp)", color=TEXT2)
    ax_f.set_title(f"Val macro-F1 - tốt nhất {f1['oof'].max():.3f} ở epoch {best}", fontsize=10, color=TEXT,
                   loc="left")
    ax_f.legend(frameon=False, fontsize=8.5, loc="lower right")
    ho = holdout.get((arm, lr))
    extra = f" · Holdout (train {best} epoch trên toàn bộ Tune): {ho:.3f}" if ho is not None else ""
    fig.suptitle(f"{ARM_NAME[arm]} · lr {lr} · {int(df['epoch'].max())} epoch, 5-fold CV trên Tune{extra}", fontsize=11, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    out = PLOTS / f"train_{arm}_lr{lr}.png"
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    runs = load()
    if not runs:
        sys.exit(f"Chưa có kết quả trong {SWEEP}")
    PLOTS.mkdir(parents=True, exist_ok=True)
    print("Ghi", plot_f1(runs))
    print("Ghi", plot_loss(runs))
    holdout = {}
    if (SWEEP / "holdout_summary.csv").exists():
        h = pd.read_csv(SWEEP / "holdout_summary.csv", encoding="utf-8-sig", dtype={"lr": str})
        holdout = {(r["nhánh"], r["lr"]): r["holdout_macro_f1"] for _, r in h.iterrows()}
    for arm, lr in sorted(runs):
        print("Ghi", plot_config(runs, arm, lr, holdout))


if __name__ == "__main__":
    main()
