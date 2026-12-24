"""Dò learning rate x số epoch cho E3 bằng 5-fold CV trên Tune (KHÔNG đụng Holdout).

Mỗi (nhánh, lr): 5 fold, mỗi fold train --epochs epoch; cuối MỖI epoch chấm phần val của fold (cắt đoạn + gộp
như finetune_phobert) -> dự đoán ngoài fold cho từng epoch -> đường macro-F1 theo epoch. Lưu cả log_history
(train loss từng bước) để vẽ đường học.

Lưu ý: epoch k trong lần chạy 10 epoch KHÔNG giống hệt lần chạy k epoch (lịch lr tuyến tính giảm về 0 ở epoch
cuối, nên ở epoch k lr chưa về 0). Đường theo epoch là để chọn vùng tốt; model cuối train lại với đúng số epoch đã
chọn (e3_holdout_eval.py).

    python sentiment_label_model/improve/e3_lr_sweep.py                                  # 2 nhánh x 3 lr (2e-5, 1e-5, 5e-5) x 10 epoch
    python sentiment_label_model/improve/e3_lr_sweep.py --lrs 5e-6 --epochs 20           # lr 5e-6 (báo cáo: 20 epoch)
    python sentiment_label_model/improve/e3_lr_sweep.py --arms dapt --lrs 2e-5 1e-5      # chọn bớt
    python sentiment_label_model/improve/e3_lr_sweep.py --summary-only                   # chỉ in bảng từ file đã có

Ra: sentiment_label_model/data/sweep/  (oof_<nhánh>_lr<lr>.csv, log_<nhánh>_lr<lr>.json, sweep_summary.csv)
Chạy lại cùng (nhánh, lr) đã có file thì bỏ qua (xoá file để chạy lại).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from transformers import AutoTokenizer, DataCollatorWithPadding, TrainerCallback  # noqa: E402

from sentiment_label_model.model import common  # noqa: E402
from sentiment_label_model.model import finetune_phobert as fp  # noqa: E402

ARMS = {"dapt": common.BASE_MODEL_PATH, "nodapt": common.LOCAL_PHOBERT_BASE}
OUT_DIR = common.DATA_DIR / "sweep"


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    return float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0))


class EpochEval(TrainerCallback):
    """Cuối mỗi epoch: chấm phần val của fold, lưu xác suất đã gộp theo bài."""

    def __init__(self, chunks: pd.DataFrame, dataset, n_docs: int):
        self.chunks, self.dataset, self.n_docs = chunks, dataset, n_docs
        self.trainer = None
        self.proba_by_epoch: list[np.ndarray] = []

    def on_epoch_end(self, args, state, control, **kwargs):
        self.proba_by_epoch.append(
            fp.predict_pooled_probabilities(self.trainer, self.chunks, self.dataset, self.n_docs))
        self.trainer.model.train()
        return control


def run(arm: str, lr: float, epochs: int, folds: int, batch_size: int, tune: pd.DataFrame) -> None:
    tag = f"{arm}_lr{lr_tag(lr)}"
    oof_path, log_path = OUT_DIR / f"oof_{tag}.csv", OUT_DIR / f"log_{tag}.json"
    if oof_path.exists():
        print(f"[{tag}] đã có {oof_path.name}: bỏ qua", flush=True)
        return
    print(f"\n{'=' * 70}\n[{tag}] base={ARMS[arm]} lr={lr} epochs={epochs}\n{'=' * 70}", flush=True)

    fp.BASE_MODEL_PATH = ARMS[arm]
    label_list, to_coarse, _ = fp.label_scheme(5)
    n_classes = len(label_list)
    frame = tune.copy()
    frame["label"] = fp.encode_labels(frame["ground_truth_label"], label_list)
    frame = frame.reset_index(drop=True)
    y = frame["label"].to_numpy(dtype=int)
    n = len(frame)

    on_cuda = torch.cuda.is_available()
    use_bf16 = on_cuda and torch.cuda.is_bf16_supported()
    targs = argparse.Namespace(learning_rate=lr, batch_size=batch_size, epochs=float(epochs))
    tokenizer = AutoTokenizer.from_pretrained(ARMS[arm], use_fast=False, local_files_only=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    oof = np.full((epochs, n, n_classes), np.nan)
    fold_of_row = np.full(n, -1, dtype=int)
    logs = {}
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=common.RANDOM_SEED)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="sweep_") as scratch:
        for fold_id, (tr, va) in enumerate(skf.split(np.zeros(n), y), start=1):
            torch.manual_seed(common.RANDOM_SEED)
            t0 = time.perf_counter()
            fold_of_row[va] = fold_id
            train_frame, val_frame = frame.iloc[tr].reset_index(drop=True), frame.iloc[va].reset_index(drop=True)
            train_chunks, val_chunks = fp.build_chunk_frame(train_frame, tokenizer), fp.build_chunk_frame(val_frame, tokenizer)
            callback = EpochEval(val_chunks, fp.make_dataset(val_chunks, tokenizer), len(val_frame))
            trainer = fp.WeightedLossTrainer(
                model=fp.build_classifier(label_list, to_coarse),
                args=fp.make_training_args(Path(scratch) / f"f{fold_id}", targs, use_bf16, False, on_cuda),
                train_dataset=fp.make_dataset(train_chunks, tokenizer),
                data_collator=collator,
                class_weights=fp.compute_balanced_class_weights(train_frame["label"].tolist(), n_classes),
                callbacks=[callback],
            )
            callback.trainer = trainer
            trainer.train()
            for e, proba in enumerate(callback.proba_by_epoch):
                oof[e, va] = proba
            f1s = [macro_f1(y[va], p.argmax(1), n_classes) for p in callback.proba_by_epoch]
            print(f"[{tag}] fold {fold_id}/{folds} ({time.perf_counter() - t0:.0f}s) macro-F1 theo epoch: "
                  + " ".join(f"{v:.3f}" for v in f1s), flush=True)
            logs[f"fold_{fold_id}"] = [r for r in trainer.state.log_history if "loss" in r]
            del trainer, callback
            if on_cuda:
                torch.cuda.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in range(epochs):
        pred = oof[e].argmax(1)
        rows.append(pd.DataFrame({
            common.GT_KEY_COLUMN: frame[common.GT_KEY_COLUMN], "fold": fold_of_row, "epoch": e + 1,
            "ground_truth_label": frame["ground_truth_label"], "predicted_label": [label_list[i] for i in pred],
            **{f"prob5_{label}": oof[e][:, i] for i, label in enumerate(label_list)},
        }))
    pd.concat(rows).to_csv(oof_path, index=False, encoding="utf-8-sig")
    log_path.write_text(json.dumps(logs), encoding="utf-8")
    print(f"[{tag}] xong sau {(time.perf_counter() - start) / 60:.1f} phút -> {oof_path}", flush=True)


def summary() -> None:
    files = sorted(OUT_DIR.glob("oof_*.csv"))
    if not files:
        print("Chưa có kết quả.")
        return
    rows = []
    for path in files:
        arm, lr = path.stem[len("oof_"):].split("_lr")
        df = pd.read_csv(path, encoding="utf-8-sig")
        for epoch, g in df.groupby("epoch"):
            per_fold = [f1_score(h["ground_truth_label"], h["predicted_label"], labels=common.FINE_LABELS,
                                 average="macro", zero_division=0) for _, h in g.groupby("fold")]
            rows.append({"nhánh": arm, "lr": lr, "epoch": epoch,
                         "macro_f1_oof": f1_score(g["ground_truth_label"], g["predicted_label"],
                                                  labels=common.FINE_LABELS, average="macro", zero_division=0),
                         "fold_mean": np.mean(per_fold), "fold_std": np.std(per_fold, ddof=1),
                         "accuracy": (g["ground_truth_label"] == g["predicted_label"]).mean()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "sweep_summary.csv", index=False, encoding="utf-8-sig")
    wide = table.pivot_table(index="epoch", columns=["nhánh", "lr"], values="macro_f1_oof")
    print(f"\n{'=' * 70}\nMacro-F1 OOF trên Tune theo epoch (hàng) x (nhánh, lr) (cột)\n{'=' * 70}")
    print(wide.round(4).to_string())
    best = table.loc[table.groupby(["nhánh", "lr"])["macro_f1_oof"].idxmax()]
    print("\nTốt nhất mỗi (nhánh, lr):")
    print(best.round(4).to_string(index=False))
    print(f"\nGhi {OUT_DIR / 'sweep_summary.csv'}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--lrs", nargs="+", type=float, default=[2e-5, 1e-5, 5e-5])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        tune, _ = common.load_ground_truth_tune_holdout(fine=True)
        print(f"Tune: {len(tune)} bài (Holdout không dùng ở đây)", flush=True)
        for arm in args.arms:
            if not Path(ARMS[arm]).is_dir():
                sys.exit(f"Không thấy model {ARMS[arm]}")
            for lr in args.lrs:
                run(arm, lr, args.epochs, args.folds, args.batch_size, tune)
    summary()


if __name__ == "__main__":
    main()
