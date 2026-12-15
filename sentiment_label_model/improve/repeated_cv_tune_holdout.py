"""Repeated CV on Tune + one-shot Holdout check, mentor plan mục A discipline,
for the Transfer_Learning branch (E3 full fine-tune; the E2 frozen-feature
probe was removed 09/12/2026).

Why this exists
----------------
``model/finetune_phobert.py`` runs a
single 5-fold CV over the *entire* ground truth and reports that as the
headline number. That is exactly the pattern mentor feedback point 1-2 warned
about for the Lexicon_based branch: one split, one number, no sense of how
much it would move on a different split. Traditional_ML fixed this for the
sklearn models with repeated CV (``Common/repeated_cv.py``, run once per
model by ``Common/production_cv.py``: 10 repeats of 5-fold CV, mean +/- std), and the project uses one fixed, stratified 70/30
Tune/Holdout split of GT_final.csv (on the Mac: ``model/common.py::load_ground_truth_tune_holdout``
builds it once under data_news/sentiment/train/tune_holdout/ and keeps it)
so a final, once-only check exists that was never touched while anything was
being tuned.

This script gives Transfer_Learning the same two things, reusing the exact
same Tune/Holdout row split (by ``gt_key``, via
``model.common.load_ground_truth_tune_holdout``) so PhoBERT-based methods and
the sklearn baselines are evaluated on identical rows - a prerequisite for
comparing them with a paired bootstrap/McNemar test on the Holdout rows later
(this script only produces the predictions; the paired test itself is a
separate step once Traditional_ML has its own Holdout predictions too).

Self-contained like ``Traditional_ML/Common/repeated_cv.py``: it only
*imports* pure helpers from ``model/common.py``
and ``model/finetune_phobert.py`` (tokenization, model construction, the
WeightedLossTrainer, the metric functions) and does its own CV/Holdout wiring
here. It does not edit or monkeypatch any of those files.

Labels (``--labels``, default 5 like E3): the 5 levels of GT_final_ver2.csv. Every
metric is also reported for the 3-class view (suffix ``_3`` / scheme ``3_collapsed``:
predicted level mapped to 3 classes against the original ``sentiment_3`` labels), so
it compares directly with the old 3-class E3. ``--labels 3`` runs the old 3-class
model. Tune/Holdout is the same row split either way. 5-level output files get a
``finetune5_`` prefix (3-class files ``finetune_`` are not overwritten).

Run (from the repo root; needs accelerate for the Trainer; CUDA, Apple MPS or CPU)::

    .venv/bin/python sentiment_label_model/improve/repeated_cv_tune_holdout.py \
        --method finetune                      # ~25-30 min on the RTX 5060 (50 fine-tunes + 1 final fit)

    ... --method finetune --repeats 2 --epochs 1 --batch-size 8   # quick smoke test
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
    load_ground_truth_tune_holdout,
)
from sentiment_label_model.model.finetune_phobert import (  # noqa: E402
    WeightedLossTrainer,
    build_chunk_frame,
    build_classifier,
    build_hf_compute_metrics,
    build_prediction_frame,
    compute_balanced_class_weights,
    evaluation_tables,
    label_scheme,
    make_dataset,
    make_training_args,
    predict_pooled_probabilities,
    print_overall,
    summary_row,
)


IMPROVE_DIR = Path(__file__).resolve().parent
DATA_DIR = IMPROVE_DIR / "data"

N_SPLITS = 5
N_REPEATS = 10  # matches Traditional_ML/improve/repeated_cv.py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Only "finetune" is left (E2 "frozen" removed); kept so old command lines still work.
    parser.add_argument("--method", choices=["finetune"], default="finetune")
    parser.add_argument("--labels", type=int, choices=[3, 5], default=5,
                        help="5 levels (default, like E3) or the old 3 classes")
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--no-amp", action="store_true", help="fp32")
    parser.add_argument("--fp16", action="store_true", help="force fp16")
    return parser.parse_args()


def summarize_repeats(per_repeat_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """3 labels: same column layout as Traditional_ML/improve/repeated_cv_summary.csv;
    5 levels add the per-level F1 and the _3 (3-class view) columns."""
    row = {"model": model_name}
    for column in [c for c in per_repeat_df.columns if c != "repeat"]:
        row[f"{column}_mean"] = float(per_repeat_df[column].mean())
        row[f"{column}_std"] = float(per_repeat_df[column].std(ddof=1))
    return pd.DataFrame([row])


def write_holdout_outputs(
    method: str, prediction_df: pd.DataFrame, metrics_df: pd.DataFrame, confusion_df: pd.DataFrame, n_holdout: int
) -> None:
    """3 labels: the same 3 files as before (finetune_holdout_*.csv; plus a scheme column);
    5 levels: method finetune5, schemes 5 and 3_collapsed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(DATA_DIR / f"{method}_holdout_metrics.csv", index=False, encoding="utf-8-sig")
    prediction_df.to_csv(
        DATA_DIR / f"{method}_holdout_predictions.csv", index=False, encoding="utf-8-sig"
    )
    confusion_df.to_csv(
        DATA_DIR / f"{method}_holdout_confusion_matrix.csv", index=False, encoding="utf-8-sig"
    )

    print(f"\n=== Holdout ({n_holdout} rows, single check) - {method} ===")
    print(metrics_df.to_string(index=False))
    print("\nConfusion matrix:")
    print(confusion_df.to_string(index=False))
    print()
    print_overall(metrics_df, "Holdout")


# ---------------------------------------------------------------------------
# finetune (E3): repeated CV + holdout, fine-tuning PhoBERT per fold
# ---------------------------------------------------------------------------


def run_finetune(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    on_cuda = torch.cuda.is_available()
    if on_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = on_cuda and not args.no_amp and not args.fp16 and torch.cuda.is_bf16_supported()
    use_fp16 = on_cuda and not args.no_amp and not use_bf16
    print("Base model :", BASE_MODEL_PATH)
    print("Device     :", torch.cuda.get_device_name(0) if on_cuda
          else "mps" if torch.backends.mps.is_available() else "cpu")

    label_list, to_coarse, score_weights = label_scheme(args.labels)
    num_classes = len(label_list)
    method = "finetune" if args.labels == 3 else f"finetune{args.labels}"
    print("Labels     :", num_classes, label_list)

    tune_df, holdout_df = load_ground_truth_tune_holdout(fine=args.labels == 5)
    tune_df = tune_df.assign(label=encode_labels(tune_df["ground_truth_label"], label_list))
    holdout_df = holdout_df.assign(label=encode_labels(holdout_df["ground_truth_label"], label_list))
    y_tune = np.asarray(tune_df["label"], dtype=int)
    y_holdout = np.asarray(holdout_df["label"], dtype=int)
    y3_tune = np.asarray(encode_labels(tune_df["ground_truth_label_3"]), dtype=int)
    y3_holdout = np.asarray(encode_labels(holdout_df["ground_truth_label_3"]), dtype=int)
    print(f"Tune: {len(tune_df)} rows | Holdout: {len(holdout_df)} rows")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=False, local_files_only=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print(f"\n{args.repeats} repeats x {args.folds}-fold CV on Tune (seed = repeat index):")
    per_repeat_rows = []
    overall_start = time.perf_counter()
    for repeat in range(args.repeats):
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=repeat)
        oof_pred = np.full(len(y_tune), -1, dtype=int)
        repeat_start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"phobert_rcv_r{repeat}_") as scratch:
            for fold_id, (train_idx, val_idx) in enumerate(
                splitter.split(np.zeros(len(y_tune)), y_tune), start=1
            ):
                train_frame = tune_df.iloc[train_idx].reset_index(drop=True)
                val_frame = tune_df.iloc[val_idx].reset_index(drop=True)
                # Class weights from DOCUMENT-level counts (not chunk counts),
                # same reasoning as model/finetune_phobert.py::main.
                class_weights = compute_balanced_class_weights(train_frame["label"].tolist(), num_classes)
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
                    compute_metrics=build_hf_compute_metrics(label_list),
                    class_weights=class_weights,
                )
                trainer.train()
                probabilities = predict_pooled_probabilities(
                    trainer, val_chunk_frame, val_dataset, len(val_frame)
                )
                oof_pred[val_idx] = probabilities.argmax(axis=1)

                del trainer, model
                if on_cuda:
                    torch.cuda.empty_cache()

        row = {"repeat": repeat, **summary_row(y_tune, oof_pred, y3_tune, label_list, to_coarse)}
        per_repeat_rows.append(row)
        extra = f" | macro-F1 3 lop {row['macro_f1_3']:.4f}" if "macro_f1_3" in row else ""
        print(
            f"  repeat {repeat}: macro-F1 {row['macro_f1']:.4f} | acc {row['accuracy']:.4f}{extra} "
            f"({time.perf_counter() - repeat_start:.1f}s)"
        )

    per_repeat_df = pd.DataFrame(per_repeat_rows)
    summary_df = summarize_repeats(per_repeat_df, f"phobert_{method}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    per_repeat_df.to_csv(
        DATA_DIR / f"{method}_repeated_cv_per_repeat.csv", index=False, encoding="utf-8-sig"
    )
    summary_df.to_csv(DATA_DIR / f"{method}_repeated_cv_summary.csv", index=False, encoding="utf-8-sig")

    print(f"\nRepeated CV wall time: {time.perf_counter() - overall_start:.1f}s")
    print(f"\n=== Repeated CV summary (Tune, {len(y_tune)} rows) ===")
    print(summary_df.to_string(index=False))

    print("\nFine-tuning final model on all of Tune, checking Holdout once ...")
    final_start = time.perf_counter()
    class_weights = compute_balanced_class_weights(tune_df["label"].tolist(), num_classes)
    train_chunk_frame = build_chunk_frame(tune_df, tokenizer)
    holdout_chunk_frame = build_chunk_frame(holdout_df, tokenizer)
    train_dataset = make_dataset(train_chunk_frame, tokenizer)
    holdout_dataset = make_dataset(holdout_chunk_frame, tokenizer)
    model = build_classifier(label_list, to_coarse)
    with tempfile.TemporaryDirectory(prefix="phobert_rcv_final_") as scratch:
        trainer = WeightedLossTrainer(
            model=model,
            args=make_training_args(Path(scratch), args, use_bf16, use_fp16, on_cuda),
            train_dataset=train_dataset,
            data_collator=data_collator,
            compute_metrics=build_hf_compute_metrics(label_list),
            class_weights=class_weights,
        )
        trainer.train()
        holdout_proba = predict_pooled_probabilities(
            trainer, holdout_chunk_frame, holdout_dataset, len(holdout_df)
        )
    holdout_pred = holdout_proba.argmax(axis=1)
    print(f"Final fit + Holdout predict: {time.perf_counter() - final_start:.1f}s")

    prediction_df = build_prediction_frame(holdout_df, holdout_proba, holdout_pred, label_list, to_coarse, score_weights)
    metrics_df, confusion_df = evaluation_tables(y_holdout, holdout_pred, y3_holdout, label_list, to_coarse)
    write_holdout_outputs(method, prediction_df, metrics_df, confusion_df, len(holdout_df))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_finetune(parse_args())


if __name__ == "__main__":
    main()
