"""Mentor plan muc 1: bao cao mean +/- std macro-F1 cua E3 (fine-tune toan
phan) qua 5 seed khac nhau, thay vi 1 con so don le (vai nghin nhan, ~135M tham
so cua PhoBERT -> phuong sai theo seed co the lon).

Seed o day chi anh huong 2 thu: cach khoi tao NGAU NHIEN dau phan loai moi
(classifier.dense/out_proj) va THU TU xao tron du lieu train moi epoch -
KHONG anh huong cach chia fold (StratifiedKFold dung CO DINH 1 random_state
cho ca 5 lan chay, xem FOLD_SPLIT_SEED ben duoi) de tach rieng dung 1 nguon
phuong sai ma mentor de cap (phuong sai do fine-tune, khong tron voi phuong
sai do chia fold khac nhau - cai do improve/repeated_cv_tune_holdout.py da
kiem tra roi, la 1 cau hoi khac).

Nhan (--labels, mac dinh 5 nhu E3): 5 muc negative / neutral_negative / neutral /
neutral_positive / positive; bao cao them macro-F1 3 lop (_3: muc du doan gop ve 3 lop,
so voi nhan 3 lop goc sentiment_3) de so duoc voi E3 3 lop. --labels 3: E3 3 lop cu.
File ket qua 5 muc co tien to seed_variance_finetune5_ (khong de len ket qua 3 lop).

Chay (tu goc repo; can accelerate cho Trainer; CUDA, Apple MPS hoac CPU; can file nhan data_news/GT_final_ver2.csv)::

    .venv/bin/python sentiment_label_model/improve/seed_variance_finetune.py
    .venv/bin/python sentiment_label_model/improve/seed_variance_finetune.py --labels 3
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentiment_label_model.model.common import (  # noqa: E402
    BASE_MODEL_PATH,
    encode_labels,
    load_ground_truth,
)
from sentiment_label_model.model.finetune_phobert import (  # noqa: E402
    WeightedLossTrainer,
    build_chunk_frame,
    build_classifier,
    compute_balanced_class_weights,
    label_scheme,
    make_dataset,
    make_training_args,
    predict_pooled_probabilities,
    summary_row,
)

IMPROVE_DIR = Path(__file__).resolve().parent
DATA_DIR = IMPROVE_DIR / "data"

SEEDS = [42, 7, 123, 2024, 99]  # 5 seed, dung theo de xuat "3-5 seed" cua mentor
FOLD_SPLIT_SEED = 42  # CO DINH cho ca 5 lan chay - chi doi seed khoi tao/train


def parse_args() -> argparse.Namespace:
    """Khai báo tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=int, choices=[3, 5], default=5,
                        help="5 muc (mac dinh, nhu E3) hoac 3 lop cu")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def run_one_seed(
    seed: int,
    ground_truth_df: pd.DataFrame,
    y: np.ndarray,
    y3: np.ndarray,
    tokenizer,
    data_collator,
    args: argparse.Namespace,
    use_bf16: bool,
    use_fp16: bool,
    on_cuda: bool,
) -> dict:
    """Chạy cross-validation với 1 seed; cách chia fold giữ nguyên."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_rows = len(ground_truth_df)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=FOLD_SPLIT_SEED)
    label_list, to_coarse, _ = label_scheme(args.labels)
    oof_proba = np.zeros((n_rows, len(label_list)), dtype=np.float64)
    oof_pred = np.full(n_rows, -1, dtype=int)

    with tempfile.TemporaryDirectory(prefix=f"phobert_seedvar_{seed}_") as scratch:
        for fold_id, (train_idx, val_idx) in enumerate(skf.split(np.zeros(n_rows), y), start=1):
            train_frame = ground_truth_df.iloc[train_idx].reset_index(drop=True)
            val_frame = ground_truth_df.iloc[val_idx].reset_index(drop=True)

            class_weights = compute_balanced_class_weights(train_frame["label"].tolist(), len(label_list))
            train_chunk_frame = build_chunk_frame(train_frame, tokenizer)
            val_chunk_frame = build_chunk_frame(val_frame, tokenizer)
            train_dataset = make_dataset(train_chunk_frame, tokenizer)
            val_dataset = make_dataset(val_chunk_frame, tokenizer)

            model = build_classifier(label_list, to_coarse)
            trainer = WeightedLossTrainer(
                model=model,
                args=make_training_args(
                    Path(scratch) / f"fold_{fold_id}", args, use_bf16, use_fp16, on_cuda
                ),
                train_dataset=train_dataset,
                data_collator=data_collator,
                class_weights=class_weights,
            )
            trainer.train()

            probabilities = predict_pooled_probabilities(trainer, val_chunk_frame, val_dataset, len(val_frame))
            oof_proba[val_idx] = probabilities
            oof_pred[val_idx] = probabilities.argmax(axis=1)

            del trainer, model
            if on_cuda:
                torch.cuda.empty_cache()

    return {"seed": seed, **summary_row(y, oof_pred, y3, label_list, to_coarse)}


def main() -> None:
    """Chạy 5 seed, báo cáo trung bình ± độ lệch chuẩn để xem kết quả có ổn định không."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()

    on_cuda = torch.cuda.is_available()
    if on_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = on_cuda and not args.no_amp and not args.fp16 and torch.cuda.is_bf16_supported()
    use_fp16 = on_cuda and not args.no_amp and not use_bf16
    print("Base model :", BASE_MODEL_PATH)
    print("Device     :", torch.cuda.get_device_name(0) if on_cuda
          else "mps" if torch.backends.mps.is_available() else "cpu")
    print("Seeds      :", SEEDS, "| fold split seed (co dinh):", FOLD_SPLIT_SEED)

    label_list, _, _ = label_scheme(args.labels)
    print("Labels     :", len(label_list), label_list)
    ground_truth_df = load_ground_truth(fine=args.labels == 5)
    ground_truth_df = ground_truth_df.assign(
        label=encode_labels(ground_truth_df["ground_truth_label"], label_list)
    ).reset_index(drop=True)
    y = np.asarray(ground_truth_df["label"], dtype=int)
    y3 = np.asarray(encode_labels(ground_truth_df["ground_truth_label_3"]), dtype=int)
    print("Documents  :", len(ground_truth_df))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=False, local_files_only=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    rows = []
    overall_start = time.perf_counter()
    for seed in SEEDS:
        seed_start = time.perf_counter()
        result = run_one_seed(seed, ground_truth_df, y, y3, tokenizer, data_collator, args, use_bf16, use_fp16, on_cuda)
        rows.append(result)
        extra = f" macro_f1_3={result['macro_f1_3']:.4f}" if "macro_f1_3" in result else ""
        print(
            f"seed={seed}: macro_f1={result['macro_f1']:.4f} acc={result['accuracy']:.4f}{extra} "
            f"({time.perf_counter() - seed_start:.1f}s)"
        )

    per_seed_df = pd.DataFrame(rows)
    summary = {"model": "phobert_finetune" if args.labels == 3 else f"phobert_finetune{args.labels}"}
    for column in [c for c in per_seed_df.columns if c != "seed"]:
        summary[f"{column}_mean"] = float(per_seed_df[column].mean())
        summary[f"{column}_std"] = float(per_seed_df[column].std(ddof=1))
    summary_df = pd.DataFrame([summary])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "seed_variance_finetune" if args.labels == 3 else f"seed_variance_finetune{args.labels}"
    per_seed_df.to_csv(DATA_DIR / f"{stem}_per_seed.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(DATA_DIR / f"{stem}_summary.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== Ket qua tung seed (5-fold CV, {len(ground_truth_df)} bai, fold split co dinh) ===")
    print(per_seed_df.to_string(index=False))
    print(f"\n=== Mean +/- std qua {len(SEEDS)} seed ===")
    print(summary_df.to_string(index=False))
    print(f"\nTong thoi gian: {time.perf_counter() - overall_start:.1f}s")


if __name__ == "__main__":
    main()
