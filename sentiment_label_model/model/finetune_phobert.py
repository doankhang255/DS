"""E3 - Fine-tune the domain-adapted PhoBERT on the manually labeled ground truth.

Starts from ``Model_Output/phobert_domain_adapted`` (the E1 DAPT checkpoint, a
``RobertaForMaskedLM``). ``AutoModelForSequenceClassification.from_pretrained(...,
num_labels=N, ignore_mismatched_sizes=True)`` drops the MLM head and initializes
a fresh classifier head on top of the adapted encoder.

Labels (``--labels``, default 5): 5 levels from the ``sentiment`` column of
``data_news/GT_final_ver2.csv`` - negative / neutral_negative / neutral /
neutral_positive / positive (``common.FINE_LABELS``), softmax over 5 classes.
Besides the 5-class metrics, the run also reports 3-class metrics on the same
out-of-fold predictions: the predicted level mapped to 3 classes (neutral_* ->
neutral, the rule inference/score_equity_news.py uses for the web label) against
the original 3-class labels (``sentiment_3``), so it is directly comparable to
the old 3-class E3. ``--labels 3`` trains the old 3-class model (labels from
``sentiment_3``). inference/score_equity_news.py reads either kind of model.

Evaluation is 5-fold stratified cross-validation with out-of-fold predictions -
the same protocol the Traditional_ML branch uses - so the two method families are
compared on an equal footing rather than on a single 80/20 split. Each fold
trains a fresh classifier with ``WeightedLossTrainer`` (balanced-class-weight
CrossEntropyLoss, weights taken from that fold's training rows) and predicts the
held-out fold; the reported metrics / confusion matrix are computed once on the
pooled out-of-fold predictions covering every ground-truth row.

After CV, one final model is trained on all rows (class weights from all rows)
and saved to ``Model_Output/phobert_finetuned_candidate/`` - NOT over the model
in production (``Model_Output/phobert_finetuned_ground_truth/``, also on R2 as
models/E3-article). Promote it by hand once its CV numbers are checked, with a
new model_version. The CV numbers are the honest performance estimate for it.

Data (store, see model/common.py): labels from ``data_news/GT_final_ver2.csv``,
text taken from the 4 clean files and word-segmented with underthesea, like the
scorer.

GPU perf (copied from the E1 ``domain_adaptive_pretrain.py`` script): TF32
matmul, bf16 autocast by default on CUDA (``--fp16`` forces fp16, ``--no-amp``
disables mixed precision), 0 dataloader workers (Windows spawn/pickle overhead
outweighs the gain here), pinned host memory on CUDA.

Run (from the repo root; needs ``accelerate`` for the Trainer; CUDA, Apple MPS or CPU)::

    .venv/bin/python sentiment_label_model/model/finetune_phobert.py

Quick smoke test (2 folds, 1 epoch, small batch)::

    ... finetune_phobert.py --folds 2 --epochs 1 --batch-size 8

Old 3-class model::

    ... finetune_phobert.py --labels 3
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentiment_label_model.model.common import (  # noqa: E402
    BASE_MODEL_PATH,
    CANDIDATE_MODEL_DIR,
    DATA_DIR,
    FINE_LABELS,
    FINE_SCORE_WEIGHTS,
    FINE_TO_COARSE,
    MAX_LENGTH,
    RANDOM_SEED,
    SENTENCES_COLUMN,
    TEXT_COLUMN,
    VALID_LABELS,
    build_sentence_strings,
    chunk_sentences_into_windows,
    compute_metrics_table,
    confusion_matrix,
    encode_labels,
    load_ground_truth,
    pool_chunks_by_weight,
    PREDICTION_ID_COLUMNS,
)


# 5-fold stratified CV with out-of-fold predictions, matching the protocol the
# Traditional_ML models use, so PhoBERT fine-tuning and the sklearn baselines are
# evaluated identically. Running the full model 5x + once more on all rows is
# cheap enough on the RTX 5060 that a single 80/20 split (the old
# model_sentiment_v1/v2 protocol) is not worth the weaker estimate it gives.
# Never the production model folder (common.PRODUCTION_MODEL_DIR): see the module docstring
OUTPUT_DIR = CANDIDATE_MODEL_DIR

WEIGHT_DECAY = 0.01


def output_paths(n_labels: int) -> tuple[Path, Path, Path]:
    """metrics / predictions / confusion CSVs. 3 labels keep the old names; 5 labels
    get a ``phobert_finetuned5_`` prefix so the 3-class results are not overwritten."""
    stem = "phobert_finetuned" if n_labels == 3 else f"phobert_finetuned{n_labels}"
    return (
        DATA_DIR / f"{stem}_metrics.csv",
        DATA_DIR / f"{stem}_predictions.csv",
        DATA_DIR / f"{stem}_confusion_matrix.csv",
    )


def label_scheme(n_labels: int) -> tuple[list[str], dict[str, str], dict[str, float]]:
    """(label list, label -> 3-class label, label -> score weight) for --labels."""
    if n_labels == 5:
        return FINE_LABELS, FINE_TO_COARSE, FINE_SCORE_WEIGHTS
    return (
        VALID_LABELS,
        {label: label for label in VALID_LABELS},
        {"negative": -1.0, "neutral": 0.0, "positive": 1.0},
    )


def collapse_to_coarse(probabilities: np.ndarray, label_list: list[str], to_coarse: dict[str, str]) -> np.ndarray:
    """Sum fine-label probabilities into the 3 VALID_LABELS columns."""
    out = np.zeros((probabilities.shape[0], len(VALID_LABELS)), dtype=np.float64)
    for label_id, label in enumerate(label_list):
        out[:, VALID_LABELS.index(to_coarse[label])] += probabilities[:, label_id]
    return out


def coarse_ids(pred: np.ndarray, label_list: list[str], to_coarse: dict[str, str]) -> np.ndarray:
    """Predicted label ids -> VALID_LABELS ids (neutral_* -> neutral): the rule
    inference/score_equity_news.py uses for the web label, so label and level never disagree."""
    return np.array([VALID_LABELS.index(to_coarse[label_list[i]]) for i in pred], dtype=int)


def _schemes(y, pred, y3, label_list, to_coarse) -> list[tuple[str, list[str], np.ndarray, np.ndarray]]:
    schemes = [(str(len(label_list)), label_list, np.asarray(y), np.asarray(pred))]
    if len(label_list) != len(VALID_LABELS):
        schemes.append(("3_collapsed", VALID_LABELS, np.asarray(y3), coarse_ids(pred, label_list, to_coarse)))
    return schemes


def evaluation_tables(
    y: np.ndarray, pred: np.ndarray, y3: np.ndarray, label_list: list[str], to_coarse: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metrics, confusion) with a ``scheme`` column: "<N>" = the trained labels; for a
    5-level run also "3_collapsed" = predicted level mapped to 3 classes against the
    original 3-class labels (y3), comparable to the old 3-class E3."""
    schemes = _schemes(y, pred, y3, label_list, to_coarse)
    metrics_df = pd.concat(
        [compute_metrics_table(true, p, names).assign(scheme=name) for name, names, true, p in schemes],
        ignore_index=True,
    )
    confusion_df = pd.concat(
        [
            pd.DataFrame(
                confusion_matrix(true, p, names),
                index=[f"true_{label}" for label in names],
                columns=[f"pred_{label}" for label in names],
            ).reset_index(names="true_label").assign(scheme=name)
            for name, names, true, p in schemes
        ],
        ignore_index=True,
    )
    first = lambda df: df[["scheme", *[c for c in df.columns if c != "scheme"]]]  # noqa: E731
    return first(metrics_df), first(confusion_df)


def summary_row(
    y: np.ndarray, pred: np.ndarray, y3: np.ndarray, label_list: list[str], to_coarse: dict[str, str]
) -> dict:
    """macro_f1 / accuracy / f1_<label> of the trained labels (3 labels: the same keys as
    Traditional_ML's repeated-CV summaries); a 5-level run adds macro_f1_3 / accuracy_3 /
    f1_3_<label> of the 3_collapsed scheme."""
    row = {}
    for name, names, true, p in _schemes(y, pred, y3, label_list, to_coarse):
        suffix = "" if name == str(len(label_list)) else "_3"
        table = compute_metrics_table(true, p, names)
        overall = table.loc[table["metric_scope"].eq("overall")].iloc[0]
        per_class = table.set_index("metric_scope")["f1"]
        row[f"macro_f1{suffix}"] = float(overall["f1"])
        row[f"accuracy{suffix}"] = float(overall["accuracy"])
        for label in names:
            row[f"f1{suffix}_{label}"] = float(per_class[label])
    return row


def build_prediction_frame(
    frame: pd.DataFrame,
    proba: np.ndarray,
    pred: np.ndarray,
    label_list: list[str],
    to_coarse: dict[str, str],
    score_weights: dict[str, float],
) -> pd.DataFrame:
    """Per-article predictions: PREDICTION_ID_COLUMNS, predicted_label; a 5-level run adds
    ground_truth_label_3, predicted_label_3 and prob5_<level>. prob_negative / prob_neutral /
    prob_positive are always the 3 summed classes (same columns as the DB);
    sentiment_score_ml = probability-weighted score (5 levels: same formula as the DB score)."""
    out = frame[PREDICTION_ID_COLUMNS].copy()
    out["predicted_label"] = [label_list[index] for index in pred]
    if len(label_list) != len(VALID_LABELS):
        out["ground_truth_label_3"] = frame["ground_truth_label_3"].to_numpy()
        out["predicted_label_3"] = [VALID_LABELS[index] for index in coarse_ids(pred, label_list, to_coarse)]
        for label_id, label in enumerate(label_list):
            out[f"prob{len(label_list)}_{label}"] = proba[:, label_id]
    proba3 = collapse_to_coarse(proba, label_list, to_coarse)
    for label_id, label in enumerate(VALID_LABELS):
        out[f"prob_{label}"] = proba3[:, label_id]
    out["sentiment_score_ml"] = proba @ np.array([score_weights[label] for label in label_list])
    out["is_correct"] = out["ground_truth_label"].eq(out["predicted_label"])
    return out


def print_overall(metrics_df: pd.DataFrame, prefix: str) -> None:
    """'<prefix> macro F1 [scheme]' + accuracy lines for every scheme in an evaluation_tables() metrics table."""
    for name in metrics_df["scheme"].unique():
        overall = metrics_df.loc[metrics_df["scheme"].eq(name) & metrics_df["metric_scope"].eq("overall")].iloc[0]
        print(f"{prefix} macro F1 [{name}] : {overall['f1']:.4f}")
        print(f"{prefix} accuracy [{name}] : {overall['accuracy']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        type=int,
        choices=(3, 5),
        default=5,
        help="5 = 5-level softmax from the sentiment column (default); 3 = old 3-class model from sentiment_3.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision entirely (train in fp32).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Force fp16 mixed precision instead of the bf16 default (bf16 is "
        "native on this RTX 5060 / Blackwell and needs no loss scaler).",
    )
    return parser.parse_args()


def compute_balanced_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    label_counts = pd.Series(labels).value_counts().sort_index()
    missing_labels = set(range(num_classes)).difference(label_counts.index)
    if missing_labels:
        raise ValueError(f"Missing labels in training split: {sorted(missing_labels)}")

    total_samples = len(labels)
    weights = [
        total_samples / (num_classes * label_counts[label_id])
        for label_id in range(num_classes)
    ]
    return torch.tensor(weights, dtype=torch.float32)


class WeightedLossTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs["logits"]

        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def build_hf_compute_metrics(label_list: list[str]):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics_df = compute_metrics_table(np.asarray(labels), np.asarray(preds), label_list)
        overall = metrics_df.loc[metrics_df["metric_scope"].eq("overall")].iloc[0]
        return {
            "accuracy": float(overall["accuracy"]),
            "f1_macro": float(overall["f1"]),
        }

    return compute_metrics


def build_classifier(label_list: list[str], to_coarse: dict[str, str]) -> AutoModelForSequenceClassification:
    """A fresh sequence-classification model from the E1 domain-adapted encoder.

    ``ignore_mismatched_sizes=True`` drops the incoming MLM head and randomly
    initializes the N-way classifier head - the intended behaviour here. The
    label -> 3-class map is stored in config.json (``label_to_coarse``) so a later
    scorer can collapse 5-level probabilities the same way this script does.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_PATH,
        num_labels=len(label_list),
        label2id={label: index for index, label in enumerate(label_list)},
        id2label=dict(enumerate(label_list)),
        local_files_only=True,
        ignore_mismatched_sizes=True,
    )
    model.config.label_to_coarse = dict(to_coarse)
    return model


def build_chunk_frame(frame: pd.DataFrame, tokenizer) -> pd.DataFrame:
    """One row per <=MAX_LENGTH-token chunk of every document in `frame`
    (chunk_sentences_into_windows - never splitting a sentence), carrying the
    PARENT document's label - a chunk is a weak-label augmentation, not an
    independently labeled example, since ~1/3 of these rows are longer than
    MAX_LENGTH and would otherwise be silently truncated to their first
    window. `doc_position` (0-based row order in `frame`) and `chunk_weight`
    (word count) let the caller pool per-chunk predictions back into one
    prediction per document with pool_chunks_by_weight.
    """
    rows = []
    for doc_position, (sentences, label) in enumerate(
        zip(frame[SENTENCES_COLUMN], frame["label"])
    ):
        chunks = chunk_sentences_into_windows(build_sentence_strings(sentences), tokenizer, MAX_LENGTH)
        for chunk in chunks:
            rows.append(
                {
                    TEXT_COLUMN: chunk,
                    "label": label,
                    "doc_position": doc_position,
                    "chunk_weight": max(len(chunk.split(" ")), 1),
                }
            )
    return pd.DataFrame(rows)


def predict_pooled_probabilities(
    trainer: Trainer, chunk_frame: pd.DataFrame, chunk_dataset: Dataset, n_docs: int
) -> np.ndarray:
    """Run the model on every chunk, then weighted-mean-pool chunk-level
    probabilities back to one probability vector per document (matching the
    pooling inference/score_equity_news.py applies to the equity articles), so
    CV metrics stay comparable to the pre-chunking protocol - one prediction
    per document, not per chunk."""
    chunk_logits = trainer.predict(chunk_dataset).predictions
    chunk_probabilities = torch.softmax(torch.tensor(chunk_logits), dim=-1).numpy()
    doc_probabilities = pool_chunks_by_weight(
        chunk_probabilities.astype(np.float64),
        chunk_frame["doc_position"].to_numpy(),
        chunk_frame["chunk_weight"].to_numpy(dtype=np.float64),
        n_docs,
    )
    empty_doc_mask = np.isnan(doc_probabilities).any(axis=1)
    if empty_doc_mask.any():
        doc_probabilities[empty_doc_mask] = 1.0 / doc_probabilities.shape[1]
    return doc_probabilities


def make_dataset(frame: pd.DataFrame, tokenizer) -> Dataset:
    def tokenize_batch(batch):
        return tokenizer(batch[TEXT_COLUMN], truncation=True, max_length=MAX_LENGTH)

    dataset = Dataset.from_pandas(frame[[TEXT_COLUMN, "label"]], preserve_index=False)
    dataset = dataset.map(tokenize_batch, batched=True).remove_columns([TEXT_COLUMN])
    return dataset.with_format("torch")


def make_training_args(
    output_dir: Path,
    args: argparse.Namespace,
    use_bf16: bool,
    use_fp16: bool,
    on_cuda: bool,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=10,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=WEIGHT_DECAY,
        bf16=use_bf16,
        fp16=use_fp16,
        # 0 on purpose: on Windows, DataLoader worker processes (spawn + pickle
        # the Arrow dataset) add far more overhead than they save at this data size.
        dataloader_num_workers=0,
        dataloader_pin_memory=on_cuda,
        report_to="none",
        seed=RANDOM_SEED,
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    on_cuda = torch.cuda.is_available()
    if on_cuda:
        # Blackwell has fast TF32 matmul; free, accuracy-neutral speedup.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_bf16 = (
        on_cuda and not args.no_amp and not args.fp16 and torch.cuda.is_bf16_supported()
    )
    use_fp16 = on_cuda and not args.no_amp and not use_bf16
    precision = "bf16" if use_bf16 else "fp16" if use_fp16 else "fp32"

    label_list, to_coarse, score_weights = label_scheme(args.labels)
    num_classes = len(label_list)
    metrics_path, predictions_path, confusion_path = output_paths(num_classes)

    ground_truth_df = load_ground_truth(fine=args.labels == 5)
    labels = encode_labels(ground_truth_df["ground_truth_label"], label_list)
    ground_truth_df = ground_truth_df.assign(label=labels).reset_index(drop=True)
    y = np.asarray(ground_truth_df["label"], dtype=int)
    y3 = np.asarray(encode_labels(ground_truth_df["ground_truth_label_3"]), dtype=int)
    n_rows = len(ground_truth_df)

    print("Labels     :", num_classes, label_list)
    print("Base model :", BASE_MODEL_PATH)
    print(
        "Device     :",
        torch.cuda.get_device_name(0) if on_cuda
        else "mps" if torch.backends.mps.is_available() else "cpu",
        "| precision:",
        precision,
    )
    print("Documents  :", n_rows)
    print("Label counts:")
    print(ground_truth_df["ground_truth_label"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        use_fast=False,
        local_files_only=True,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ------------------------------------------------------------------
    # 5-fold stratified CV -> out-of-fold probabilities for every row
    # ------------------------------------------------------------------
    skf = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=RANDOM_SEED
    )
    oof_proba = np.zeros((n_rows, num_classes), dtype=np.float64)
    oof_pred = np.full(n_rows, -1, dtype=int)
    fold_of_row = np.full(n_rows, -1, dtype=int)

    cv_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="phobert_cv_") as scratch:
        for fold_id, (train_idx, val_idx) in enumerate(
            skf.split(np.zeros(n_rows), y), start=1
        ):
            fold_start = time.perf_counter()
            fold_of_row[val_idx] = fold_id

            train_frame = ground_truth_df.iloc[train_idx].reset_index(drop=True)
            val_frame = ground_truth_df.iloc[val_idx].reset_index(drop=True)

            # Class weights from DOCUMENT-level counts (not chunk counts) so a
            # class whose articles happen to run longer doesn't get extra
            # implicit weight just from producing more chunks.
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
            oof_proba[val_idx] = probabilities
            oof_pred[val_idx] = probabilities.argmax(axis=1)

            fold_acc = float((oof_pred[val_idx] == y[val_idx]).mean())
            fold_acc3 = float((coarse_ids(oof_pred[val_idx], label_list, to_coarse) == y3[val_idx]).mean())
            print(
                f"Fold {fold_id}/{args.folds}: train={len(train_idx)} "
                f"val={len(val_idx)} acc={fold_acc:.4f} acc3={fold_acc3:.4f} "
                f"({time.perf_counter() - fold_start:.1f}s)"
            )

            del trainer, model
            if on_cuda:
                torch.cuda.empty_cache()

    if (fold_of_row < 0).any():
        raise AssertionError("Some rows were never assigned to a validation fold.")
    cv_wall = time.perf_counter() - cv_start

    # ------------------------------------------------------------------
    # Metrics / outputs from the pooled out-of-fold predictions
    # ------------------------------------------------------------------
    # scheme "<N>": the trained labels; scheme "3_collapsed" (5-level run only): the predicted
    # 5-level label mapped to its 3-class label, scored against the original 3-class labels.
    metrics_df, confusion_df = evaluation_tables(y, oof_pred, y3, label_list, to_coarse)
    prediction_df = build_prediction_frame(ground_truth_df, oof_proba, oof_pred, label_list, to_coarse, score_weights)
    prediction_df["fold"] = fold_of_row

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    prediction_df.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    confusion_df.to_csv(confusion_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Final model: retrain on ALL rows, save as the downstream artifact
    # ------------------------------------------------------------------
    print(f"\nTraining final model on all {n_rows} rows ...")
    final_weights = compute_balanced_class_weights(ground_truth_df["label"].tolist(), num_classes)
    final_chunk_frame = build_chunk_frame(ground_truth_df, tokenizer)
    final_dataset = make_dataset(final_chunk_frame, tokenizer)
    final_model = build_classifier(label_list, to_coarse)

    final_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="phobert_final_") as final_scratch:
        final_trainer = WeightedLossTrainer(
            model=final_model,
            args=make_training_args(
                Path(final_scratch), args, use_bf16, use_fp16, on_cuda
            ),
            train_dataset=final_dataset,
            data_collator=data_collator,
            compute_metrics=build_hf_compute_metrics(label_list),
            class_weights=final_weights,
        )
        final_trainer.train()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # Drop stale checkpoint dirs from earlier (single-split) runs of this
        # script so the saved artifact is just the model + tokenizer.
        for stale in OUTPUT_DIR.glob("checkpoint-*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
        final_trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    final_wall = time.perf_counter() - final_start

    print(f"\n=== {args.folds}-fold cross-validation (out-of-fold, {n_rows} rows) ===")
    print(metrics_df.to_string(index=False))
    print("\nConfusion matrix (out-of-fold):")
    print(confusion_df.to_string(index=False))
    print()
    print_overall(metrics_df, "OOF")
    print(
        f"Wall time    : CV {cv_wall:.1f}s + final fit {final_wall:.1f}s "
        f"= {cv_wall + final_wall:.1f}s"
    )
    print("\nSaved final fine-tuned model to:", OUTPUT_DIR)
    print("Output metrics    :", metrics_path)
    print("Output predictions:", predictions_path)
    print("Output confusion  :", confusion_path)


if __name__ == "__main__":
    main()
