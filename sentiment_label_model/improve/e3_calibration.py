"""Thử hiệu chỉnh xác suất cho điểm sentiment: (1) temperature scaling, (2) bỏ ảnh hưởng trọng số lớp.

Cấu hình: DAPT, lr 1e-5, 8 epoch (cấu hình chính của e3_lr_sweep / e3_holdout_eval).
  - Tìm tham số (nhiệt độ T) trên dự đoán NGOÀI FOLD của Tune (oof_dapt_lr1e-5.csv, epoch 8). Không đụng Holdout.
  - Đánh giá trên Holdout (holdout_dapt_lr1e-5_ep8.csv).

Bốn cách:
  goc        xác suất của model
  T          p^(1/T) rồi chuẩn hoá (= softmax(log p / T)): chỉ đổi độ tự tin, KHÔNG đổi nhãn argmax
  bo_ts      p / w_c rồi chuẩn hoá (w_c = trọng số lớp lúc train): bỏ phần lệch về lớp nhỏ, CÓ THỂ đổi nhãn
  bo_ts+T    bỏ trọng số rồi temperature (T tìm lại trên Tune sau khi bỏ trọng số)

Điểm s = sum p_c * v_c, v = (-1, -0.5, 0, +0.5, +1) - đúng công thức của hệ thống.
Phần cuối: minh hoạ phân bố s trên toàn bộ bài đã chấm (article_scores_E3.parquet, model E3 lr 2e-5 5 epoch), với
T tìm trên OOF của cấu hình gần nhất (DAPT lr 2e-5, epoch 5) - chỉ để minh hoạ, không phải số đánh giá.

    python sentiment_label_model/improve/e3_calibration.py
Ra: data/sweep/calibration_summary.csv, data/sweep/plots/calib_*.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sentiment_label_model.model import common  # noqa: E402

LABELS = common.FINE_LABELS  # negative, neutral_negative, neutral, neutral_positive, positive
VALUES = np.array([common.FINE_SCORE_WEIGHTS[label] for label in LABELS])
SWEEP = common.DATA_DIR / "sweep"
PLOTS = SWEEP / "plots"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = ["goc", "T", "bo_ts", "bo_ts+T"]
METHOD_NAME = {"goc": "Gốc", "T": "Temperature", "bo_ts": "Bỏ trọng số lớp", "bo_ts+T": "Bỏ trọng số + temperature"}


# ---------------------------------------------------------------------------- phép biến đổi xác suất
def temper(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def remove_weights(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    q = p / w
    return q / q.sum(axis=1, keepdims=True)


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=len(LABELS))
    return len(y) / (len(LABELS) * counts)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_t(p: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda lt: nll(temper(p, np.exp(lt)), y), bounds=(np.log(0.2), np.log(10)), method="bounded")
    return float(np.exp(res.x))


# ---------------------------------------------------------------------------- thước đo
def brier(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(len(LABELS))[y]
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            rows.append({"conf": conf[m].mean(), "acc": (pred[m] == y[m]).mean(), "n": int(m.sum())})
    return pd.DataFrame(rows)


def score(p: np.ndarray) -> np.ndarray:
    return p @ VALUES


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(axis=1)
    s = score(p)
    extreme = np.isin(pred, [0, 4])
    return {
        "macro_f1": float(f1_score(y, pred, labels=range(len(LABELS)), average="macro", zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "nll": nll(p, y), "brier": brier(p, y), "ece": ece(p, y),
        "p_max_trung_vi": float(np.median(p.max(axis=1))),
        "s_mean": float(s.mean()), "s_median": float(np.median(s)), "s_std": float(s.std()),
        # luật dự phòng của hệ thống: nhãn cực đoan chỉ giữ khi |s| >= 0.30
        "ti_le_cuc_doan_bi_ha": float((np.abs(s[extreme]) < 0.30).mean()) if extreme.any() else np.nan,
        **{f"ti_le_du_doan_{label}": float((pred == i).mean()) for i, label in enumerate(LABELS)},
    }


# ---------------------------------------------------------------------------- dữ liệu
def load(path: Path, epoch: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if epoch is not None:
        df = df[df["epoch"] == epoch]
    p = df[[f"prob5_{label}" for label in LABELS]].to_numpy(dtype=float)
    y = df["ground_truth_label"].map({label: i for i, label in enumerate(LABELS)}).to_numpy()
    return p / p.sum(axis=1, keepdims=True), y


def transforms(p_fit: np.ndarray, y_fit: np.ndarray, w: np.ndarray) -> dict:
    """Tham số học trên tập fit; trả hàm biến đổi cho từng cách."""
    t = fit_t(p_fit, y_fit)
    t_after = fit_t(remove_weights(p_fit, w), y_fit)
    print(f"  T (trên xác suất gốc)          = {t:.3f}")
    print(f"  T (sau khi bỏ trọng số lớp)    = {t_after:.3f}")
    print("  trọng số lớp w_c               = " + ", ".join(f"{label} {v:.2f}" for label, v in zip(LABELS, w)))
    return {"goc": lambda p: p, "T": lambda p: temper(p, t), "bo_ts": lambda p: remove_weights(p, w),
            "bo_ts+T": lambda p: temper(remove_weights(p, w), t_after)}


# ---------------------------------------------------------------------------- hình
def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def plot_reliability(p_h: dict, y: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    style(ax)
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle=(0, (3, 3)), label="Hiệu chỉnh hoàn hảo")
    for slot, m in enumerate(["goc", "T", "bo_ts+T"]):
        r = reliability(p_h[m], y)
        ax.plot(r["conf"], r["acc"], color=SLOTS[slot], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=f"{METHOD_NAME[m]} (ECE {ece(p_h[m], y):.3f})")
    ax.set_xlim(0.2, 1)
    ax.set_ylim(0.2, 1)
    ax.set_xlabel("Độ tự tin của model (xác suất lớn nhất)", color=TEXT2)
    ax.set_ylabel("Tỷ lệ đoán đúng thực tế", color=TEXT2)
    ax.set_title("Độ tin cậy của xác suất - Holdout (610 bài)\nđường dưới vạch chéo = model tự tin quá mức",
                 fontsize=10.5, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_score_hist(scores: dict, title: str, out: Path) -> None:
    fig, axes = plt.subplots(1, len(scores), figsize=(3.6 * len(scores), 3.3), sharey=True)
    bins = np.linspace(-1, 1, 41)
    for ax, (m, s) in zip(axes, scores.items()):
        style(ax)
        ax.hist(s, bins=bins, color=SLOTS[0], edgecolor="white", linewidth=0.6,
                weights=np.full(len(s), 100 / len(s)))
        ax.axvline(np.median(s), color=TEXT, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(f"{METHOD_NAME[m]}\ntrung vị {np.median(s):+.2f} · độ lệch chuẩn {s.std():.2f}", fontsize=9.5,
                     color=TEXT, loc="left")
        ax.set_xlabel("Điểm sentiment s", color=TEXT2)
    axes[0].set_ylabel("% số bài", color=TEXT2)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------- chạy
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    PLOTS.mkdir(parents=True, exist_ok=True)

    print("== Cấu hình chính: DAPT lr 1e-5, 8 epoch ==")
    p_fit, y_fit = load(SWEEP / "oof_dapt_lr1e-5.csv", epoch=8)
    p_ho, y_ho = load(SWEEP / "holdout_dapt_lr1e-5_ep8.csv")
    # model đánh giá trên Holdout được train trên toàn bộ Tune -> trọng số lớp theo phân bố Tune
    w = class_weights(y_fit)
    f = transforms(p_fit, y_fit, w)
    p_h = {m: f[m](p_ho) for m in METHODS}

    table = pd.DataFrame({METHOD_NAME[m]: metrics(p_h[m], y_ho) for m in METHODS}).T
    print("\nHoldout (610 bài):")
    print(table.round(4).T.to_string())
    table.to_csv(SWEEP / "calibration_summary.csv", encoding="utf-8-sig")

    # cách đề xuất: nhãn theo model gốc (giữ macro-F1), điểm s theo xác suất đã hiệu chỉnh
    s_raw, s_cal = score(p_h["goc"]), score(p_h["bo_ts+T"])
    print(f"\nCách lai (nhãn gốc, s từ 'bỏ trọng số + temperature'): macro-F1 giữ nguyên "
          f"{table.loc['Gốc', 'macro_f1']:.4f}; tương quan hạng s gốc - s hiệu chỉnh = "
          f"{pd.Series(s_raw).corr(pd.Series(s_cal), method='spearman'):.3f}")

    plot_reliability(p_h, y_ho, PLOTS / "calib_reliability.png")
    plot_score_hist({m: score(p_h[m]) for m in METHODS},
                    "Phân bố điểm sentiment s trên Holdout (610 bài) theo cách hiệu chỉnh", PLOTS / "calib_score_holdout.png")

    # ---- minh hoạ trên toàn bộ bài đã chấm (model E3 production)
    prod_path = common.DATA_NEWS / "sentiment" / "article_scores_E3.parquet"
    if prod_path.exists():
        print("\n== Minh hoạ: toàn bộ bài đã chấm (E3, lr 2e-5, 5 epoch) ==")
        d = pd.read_parquet(prod_path, columns=[f"prob_{label}" for label in LABELS] + ["net_sentiment_score"])
        # prob_neutral trong file là neutral GỘP 3 lớp (= neutral_negative + neutral + neutral_positive):
        # trừ 2 mức nghiêng ra để có neutral thuần, như finalize() của score_equity_news.py
        d["prob_neutral"] = d["prob_neutral"] - d["prob_neutral_negative"] - d["prob_neutral_positive"]
        p_prod = np.clip(d[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float), 0, None)
        p_prod /= p_prod.sum(axis=1, keepdims=True)
        assert np.allclose(score(p_prod), d["net_sentiment_score"], atol=1e-3), "s tính lại không khớp file"
        p_fit2, y_fit2 = load(SWEEP / "oof_dapt_lr2e-5.csv", epoch=5)
        # model production train trên đủ 2031 bài -> trọng số theo phân bố cả file nhãn
        y_all = common._read_ground_truth(common.GROUND_TRUTH_PATH, fine=True)["ground_truth_label"].map(
            {label: i for i, label in enumerate(LABELS)}).dropna().astype(int).to_numpy()
        f2 = transforms(p_fit2, y_fit2, class_weights(y_all))
        scores = {m: score(f2[m](p_prod)) for m in METHODS}
        for m, s in scores.items():
            print(f"  {METHOD_NAME[m]:28s} trung vị {np.median(s):+.3f}, TB {s.mean():+.3f}, độ lệch chuẩn {s.std():.3f}, "
                  f"min {s.min():+.2f}, max {s.max():+.2f}")
        plot_score_hist(scores, f"Minh hoạ: phân bố s trên {len(p_prod):,} bài đã chấm (model E3; T lấy từ cấu hình gần "
                        "nhất, không phải số đánh giá)".replace(",", "."), PLOTS / "calib_score_all.png")
    print(f"\nGhi {SWEEP / 'calibration_summary.csv'} và {PLOTS}/calib_*.png")


if __name__ == "__main__":
    main()
