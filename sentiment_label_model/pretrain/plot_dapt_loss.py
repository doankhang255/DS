"""Plot train / eval loss of the DAPT run from the Trainer's log.

Reads ``log_history`` in the last checkpoint's ``trainer_state.json`` and saves
``bao_cao/hinh/dapt_loss.png``.

Train loss is logged summed over the gradient-accumulation steps (logged value
= GRAD_ACCUM x per-batch loss), so it is divided by GRAD_ACCUM to sit on the
same scale as eval loss. The baseline eval loss (phobert-base-v2 before DAPT,
from ``data/phobert_dapt_eval.csv``) is drawn as the eval point at step 0.

Usage::

    python sentiment_label_model/pretrain/plot_dapt_loss.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "sentiment_label_model" / "Model_Output" / "phobert_domain_adapted"
EVAL_CSV = ROOT / "sentiment_label_model" / "data" / "phobert_dapt_eval.csv"
OUT_PNG = ROOT / "bao_cao" / "hinh" / "dapt_loss.png"

SMOOTH_WINDOW = 10  # train-loss points (x 50 steps) in the moving average

# Palette: categorical slots 1-2 of the validated default palette, light surface.
TRAIN_COLOR = "#257de0"
EVAL_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def latest_trainer_state() -> Path:
    """Tìm nhật ký huấn luyện của checkpoint cuối."""
    ckpts = sorted(
        MODEL_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1])
    )
    if not ckpts:
        raise SystemExit(f"No checkpoint-* under {MODEL_DIR}")
    return ckpts[-1] / "trainer_state.json"


def last_eval_row() -> dict:
    """Đọc dòng kết quả đánh giá mới nhất."""
    with EVAL_CSV.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))[-1]


def vn(x: float, nd: int = 3) -> str:
    """Đổi số sang cách viết dùng dấu phẩy."""
    return f"{x:.{nd}f}".replace(".", ",")


def moving_average(values: list[float], window: int) -> list[float]:
    """Tính trung bình trượt để đường loss mượt hơn."""
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= window:
            acc -= values[i - window]
        out.append(acc / min(i + 1, window))
    return out


def main() -> None:
    """Vẽ biểu đồ train loss và eval loss, lưu ảnh cho báo cáo."""
    state = json.loads(latest_trainer_state().read_text(encoding="utf-8"))
    row = last_eval_row()
    grad_accum = int(row["grad_accum"])
    baseline = float(row["baseline_eval_loss"])

    logs = state["log_history"]
    train = [(x["step"], x["loss"] / grad_accum) for x in logs if "loss" in x]
    evals = [(0, baseline)] + [(x["step"], x["eval_loss"]) for x in logs if "eval_loss" in x]
    t_steps, t_loss = zip(*train)
    e_steps, e_loss = zip(*evals)
    t_smooth = moving_average(list(t_loss), SMOOTH_WINDOW)

    best_step = state["best_global_step"]
    best_loss = state["best_metric"]
    max_steps = state["max_steps"]
    n_epochs = int(state["num_train_epochs"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    fig.patch.set_facecolor("white")

    for e in range(1, n_epochs):
        x = max_steps * e / n_epochs
        ax.axvline(x, color=GRID, lw=1, zorder=0)
    for e in range(n_epochs):
        ax.text(max_steps * (e + 0.5) / n_epochs, 1.97, f"Epoch {e + 1}",
                ha="center", va="top", color=TEXT_2, fontsize=9)

    ax.plot(t_steps, t_loss, color=TRAIN_COLOR, lw=0.8, alpha=0.25, zorder=2)
    ax.plot(t_steps, t_smooth, color=TRAIN_COLOR, lw=2, zorder=3,
            label=f"Train loss (trung bình trượt {SMOOTH_WINDOW * state['logging_steps']} bước)")
    ax.plot(e_steps, e_loss, color=EVAL_COLOR, lw=2, zorder=4,
            marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.8,
            label="Eval loss (5% khối giữ lại)")

    ax.annotate(
        f"Trước DAPT: {vn(baseline)}\n(perplexity {vn(math.exp(baseline), 2)})",
        xy=(0, baseline), xytext=(900, 1.80), color=TEXT, fontsize=9, va="center",
        arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8),
    )
    ax.scatter([best_step], [best_loss], s=40, color=EVAL_COLOR,
               edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(
        f"Tốt nhất, bước {best_step:,}: ".replace(",", ".").replace("nhất.", "nhất,")
        + f"{vn(best_loss)}\n(perplexity {vn(math.exp(best_loss), 2)})",
        xy=(best_step, best_loss), xytext=(best_step - 600, 0.96),
        ha="right", va="center", color=TEXT, fontsize=9,
        arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8),
    )

    ax.set_xlim(-300, max_steps + 300)
    ax.set_ylim(0.9, 2.0)
    ax.set_xlabel("Bước huấn luyện", color=TEXT)
    ax.set_ylabel("Loss (MLM)", color=TEXT)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", "."))
    )
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vn(v, 1)))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.93), frameon=False,
              labelcolor=TEXT, fontsize=9)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, facecolor="white")
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
