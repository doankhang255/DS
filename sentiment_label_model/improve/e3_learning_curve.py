"""Learning curve: macro-F1 trên Holdout theo lượng dữ liệu train (cấu hình chính DAPT, lr 1e-5, 8 epoch).

Mỗi tỷ lệ (mặc định 50%, 75% của Tune): lấy --subsets tập con ngẫu nhiên PHÂN TẦNG theo nhãn 5 mức (seed 0, 1, 2...),
train 1 model trên tập con, chấm cùng Holdout 610 bài. Không cần k-fold: Holdout cố định là thước đo; lặp nhiều tập
con để thấy phần dao động do việc chọn bài nào vào tập con. 100% (toàn bộ Tune) lấy từ
data/sweep/holdout_dapt_lr1e-5_ep8.csv (e3_holdout_eval.py) - chỉ 1 lần chạy.

Số epoch cố định 8 ở mọi tỷ lệ (tập nhỏ hơn -> ít bước hơn), như cách thường làm learning curve.

    python sentiment_label_model/improve/e3_learning_curve.py
    python sentiment_label_model/improve/e3_learning_curve.py --fractions 0.25 0.5 0.75 --subsets 3
    python sentiment_label_model/improve/e3_learning_curve.py --summary-only

Ra: data/sweep/lc_<tỷ lệ>_s<seed>.csv (dự đoán Holdout), lc_summary.csv, plots/learning_curve.png.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import AutoTokenizer, DataCollatorWithPadding  # noqa: E402

from sentiment_label_model.model import common  # noqa: E402
from sentiment_label_model.model import finetune_phobert as fp  # noqa: E402

BASE = common.BASE_MODEL_PATH  # DAPT
LR, EPOCHS, BATCH = 1e-5, 8, 16
SWEEP = common.DATA_DIR / "sweep"
FULL_PRED = SWEEP / "holdout_dapt_lr1e-5_ep8.csv"


def mf1(y, pred) -> float:
    return float(f1_score(y, pred, labels=common.FINE_LABELS, average="macro", zero_division=0))


def out_path(frac: float, seed: int) -> Path:
    return SWEEP / f"lc_{int(round(frac * 100))}_s{seed}.csv"


def run(frac: float, seed: int, tune: pd.DataFrame, holdout: pd.DataFrame) -> None:
    out = out_path(frac, seed)
    if out.exists():
        print(f"[{frac:.0%} s{seed}] đã có: bỏ qua", flush=True)
        return
    sub, _ = train_test_split(tune, train_size=frac, stratify=tune["ground_truth_label"], random_state=seed)
    t0 = time.perf_counter()
    torch.manual_seed(common.RANDOM_SEED)
    np.random.seed(common.RANDOM_SEED)
    fp.BASE_MODEL_PATH = BASE
    label_list, to_coarse, score_weights = fp.label_scheme(5)
    tr = sub.assign(label=fp.encode_labels(sub["ground_truth_label"], label_list)).reset_index(drop=True)
    ho = holdout.assign(label=fp.encode_labels(holdout["ground_truth_label"], label_list)).reset_index(drop=True)
    on_cuda = torch.cuda.is_available()
    use_bf16 = on_cuda and torch.cuda.is_bf16_supported()
    targs = argparse.Namespace(learning_rate=LR, batch_size=BATCH, epochs=float(EPOCHS))
    tokenizer = AutoTokenizer.from_pretrained(BASE, use_fast=False, local_files_only=True)
    tr_chunks, ho_chunks = fp.build_chunk_frame(tr, tokenizer), fp.build_chunk_frame(ho, tokenizer)
    with tempfile.TemporaryDirectory(prefix="lc_") as scratch:
        trainer = fp.WeightedLossTrainer(
            model=fp.build_classifier(label_list, to_coarse),
            args=fp.make_training_args(Path(scratch), targs, use_bf16, False, on_cuda),
            train_dataset=fp.make_dataset(tr_chunks, tokenizer),
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            class_weights=fp.compute_balanced_class_weights(tr["label"].tolist(), len(label_list)),
        )
        trainer.train()
        proba = fp.predict_pooled_probabilities(trainer, ho_chunks, fp.make_dataset(ho_chunks, tokenizer), len(ho))
    pred = proba.argmax(axis=1)
    frame = fp.build_prediction_frame(ho, proba, pred, label_list, to_coarse, score_weights)
    frame["n_train"] = len(tr)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[{frac:.0%} s{seed}] train {len(tr)} bài -> Holdout macro-F1 "
          f"{mf1(frame['ground_truth_label'], frame['predicted_label']):.4f} ({(time.perf_counter() - t0) / 60:.1f} phút)",
          flush=True)
    del trainer
    if on_cuda:
        torch.cuda.empty_cache()


def summary(n_tune: int) -> None:
    rows = []
    for path in sorted(SWEEP.glob("lc_*_s*.csv")):
        pct, seed = path.stem[3:].split("_s")
        d = pd.read_csv(path, encoding="utf-8-sig")
        rows.append({"ty_le": int(pct), "seed": int(seed), "n_train": int(d["n_train"].iloc[0]),
                     "macro_f1": mf1(d["ground_truth_label"], d["predicted_label"]),
                     "accuracy": float((d["ground_truth_label"] == d["predicted_label"]).mean())})
    if FULL_PRED.exists():
        d = pd.read_csv(FULL_PRED, encoding="utf-8-sig")
        rows.append({"ty_le": 100, "seed": 0, "n_train": n_tune, "macro_f1": mf1(d["ground_truth_label"], d["predicted_label"]),
                     "accuracy": float((d["ground_truth_label"] == d["predicted_label"]).mean())})
    if not rows:
        print("Chưa có kết quả.")
        return
    table = pd.DataFrame(rows).sort_values(["ty_le", "seed"])
    table.to_csv(SWEEP / "lc_summary.csv", index=False, encoding="utf-8-sig")
    agg = table.groupby(["ty_le", "n_train"])["macro_f1"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    print("\nLearning curve - Holdout (610 bài), DAPT lr 1e-5, 8 epoch:")
    print(table.round(4).to_string(index=False))
    print("\nTheo tỷ lệ:")
    print(agg.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.plot(agg["n_train"], agg["mean"], color="#257de0", linewidth=2, label="Trung bình các tập con")
    ax.scatter(table["n_train"], table["macro_f1"], color="#257de0", s=36, edgecolor="white", linewidth=1.5,
               zorder=5, label="Từng tập con")
    for r in agg.itertuples():
        ax.annotate(f"{r.mean:.3f}", (r.n_train, r.mean), textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=8.5, color="#191919")
    ax.set_xticks(agg["n_train"])
    ax.set_xticklabels([f"{n}\n({p}%)" for n, p in zip(agg["n_train"], agg["ty_le"])])
    ax.set_xlabel("Số bài train (tỷ lệ của Tune)", color="#666666")
    ax.set_ylabel("Macro-F1 trên Holdout (5 lớp)", color="#666666")
    ax.set_title("Learning curve - DAPT, lr 1e-5, 8 epoch; Holdout 610 bài", fontsize=10.5, color="#191919", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    (SWEEP / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(SWEEP / "plots" / "learning_curve.png", dpi=160, facecolor="white")
    plt.close(fig)
    print(f"\nGhi {SWEEP / 'lc_summary.csv'} và {SWEEP / 'plots' / 'learning_curve.png'}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.5, 0.75])
    parser.add_argument("--subsets", type=int, default=3)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    tune, holdout = common.load_ground_truth_tune_holdout(fine=True)
    if not args.summary_only:
        for frac in args.fractions:
            for seed in range(args.subsets):
                run(frac, seed, tune, holdout)
    summary(len(tune))


if __name__ == "__main__":
    main()
