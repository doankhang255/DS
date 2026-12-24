"""Chấm Holdout (test) cho các cấu hình đã dò bằng e3_lr_sweep.py.

Mỗi (nhánh, lr) có trong data/sweep/sweep_summary.csv: lấy số epoch có macro-F1 ngoài fold (CV trên Tune) cao nhất,
train lại 1 model trên TOÀN BỘ Tune (1421 bài) với đúng (lr, số epoch) đó, chấm Holdout (610 bài) một lần.
Số epoch chọn bằng CV, KHÔNG nhìn Holdout. Holdout của mọi cấu hình chỉ để báo cáo, không dùng để chọn lại.

    python sentiment_label_model/improve/e3_holdout_eval.py
    python sentiment_label_model/improve/e3_holdout_eval.py --summary-only

Ra: data/sweep/holdout_<nhánh>_lr<lr>_ep<k>.csv (dự đoán), holdout_log_*.json (train loss), holdout_summary.csv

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
from transformers import AutoTokenizer, DataCollatorWithPadding  # noqa: E402

from sentiment_label_model.model import common  # noqa: E402
from sentiment_label_model.model import finetune_phobert as fp  # noqa: E402

ARMS = {"dapt": common.BASE_MODEL_PATH, "nodapt": common.LOCAL_PHOBERT_BASE}
SWEEP = common.DATA_DIR / "sweep"
N_BOOT = 2000


def mf1(y, pred) -> float:
    return float(f1_score(y, pred, labels=common.FINE_LABELS, average="macro", zero_division=0))


def chosen_configs() -> pd.DataFrame:
    table = pd.read_csv(SWEEP / "sweep_summary.csv", encoding="utf-8-sig", dtype={"lr": str})
    best = table.loc[table.groupby(["nhánh", "lr"])["macro_f1_oof"].idxmax()]
    return best[["nhánh", "lr", "epoch", "macro_f1_oof"]].reset_index(drop=True)


def pred_path(arm: str, lr: str, epoch: int) -> Path:
    return SWEEP / f"holdout_{arm}_lr{lr}_ep{epoch}.csv"


def run(arm: str, lr: str, epochs: int, tune: pd.DataFrame, holdout: pd.DataFrame, batch_size: int) -> None:
    out = pred_path(arm, lr, epochs)
    if out.exists():
        print(f"[{arm} lr{lr} ep{epochs}] đã có: bỏ qua", flush=True)
        return
    print(f"\n{'=' * 70}\n[{arm} lr{lr} ep{epochs}] train trên Tune ({len(tune)}), chấm Holdout ({len(holdout)})\n"
          f"{'=' * 70}", flush=True)
    t0 = time.perf_counter()
    torch.manual_seed(common.RANDOM_SEED)
    np.random.seed(common.RANDOM_SEED)
    fp.BASE_MODEL_PATH = ARMS[arm]
    label_list, to_coarse, score_weights = fp.label_scheme(5)
    tr = tune.assign(label=fp.encode_labels(tune["ground_truth_label"], label_list)).reset_index(drop=True)
    ho = holdout.assign(label=fp.encode_labels(holdout["ground_truth_label"], label_list)).reset_index(drop=True)

    on_cuda = torch.cuda.is_available()
    use_bf16 = on_cuda and torch.cuda.is_bf16_supported()
    targs = argparse.Namespace(learning_rate=float(lr), batch_size=batch_size, epochs=float(epochs))
    tokenizer = AutoTokenizer.from_pretrained(ARMS[arm], use_fast=False, local_files_only=True)
    tr_chunks, ho_chunks = fp.build_chunk_frame(tr, tokenizer), fp.build_chunk_frame(ho, tokenizer)
    with tempfile.TemporaryDirectory(prefix="holdout_") as scratch:
        trainer = fp.WeightedLossTrainer(
            model=fp.build_classifier(label_list, to_coarse),
            args=fp.make_training_args(Path(scratch), targs, use_bf16, False, on_cuda),
            train_dataset=fp.make_dataset(tr_chunks, tokenizer),
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            class_weights=fp.compute_balanced_class_weights(tr["label"].tolist(), len(label_list)),
        )
        trainer.train()
        proba = fp.predict_pooled_probabilities(trainer, ho_chunks, fp.make_dataset(ho_chunks, tokenizer), len(ho))
        log = [r for r in trainer.state.log_history if "loss" in r]
    pred = proba.argmax(axis=1)
    frame = fp.build_prediction_frame(ho, proba, pred, label_list, to_coarse, score_weights)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    out.with_name(out.name.replace("holdout_", "holdout_log_").replace(".csv", ".json")).write_text(
        json.dumps(log), encoding="utf-8")
    print(f"[{arm} lr{lr} ep{epochs}] Holdout macro-F1 {mf1(frame['ground_truth_label'], frame['predicted_label']):.4f}"
          f" ({(time.perf_counter() - t0) / 60:.1f} phút)", flush=True)
    del trainer
    if on_cuda:
        torch.cuda.empty_cache()


def load_pred(arm: str, lr: str, epoch: int) -> pd.DataFrame:
    return pd.read_csv(pred_path(arm, lr, epoch), encoding="utf-8-sig", dtype={common.GT_KEY_COLUMN: str})


def paired(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float, float, float, int, int]:
    """(chênh macro-F1 a-b, KTC 2.5%, 97.5%, p McNemar, chỉ a đúng, chỉ b đúng) trên cùng các bài."""
    from scipy.stats import binomtest
    m = a.merge(b, on=common.GT_KEY_COLUMN, suffixes=("_a", "_b"), validate="one_to_one")
    y, pa, pb = (m["ground_truth_label_a"].to_numpy(), m["predicted_label_a"].to_numpy(),
                 m["predicted_label_b"].to_numpy())
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        boot.append(mf1(y[i], pa[i]) - mf1(y[i], pb[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    only_a, only_b = int(((pa == y) & (pb != y)).sum()), int(((pb == y) & (pa != y)).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return mf1(y, pa) - mf1(y, pb), float(lo), float(hi), float(p), only_a, only_b


def summary(configs: pd.DataFrame) -> None:
    rows = []
    for c in configs.itertuples():
        if not pred_path(c.nhánh, c.lr, c.epoch).exists():
            continue
        p = load_pred(c.nhánh, c.lr, c.epoch)
        y, pred = p["ground_truth_label"], p["predicted_label"]
        per = f1_score(y, pred, labels=common.FINE_LABELS, average=None, zero_division=0)
        rows.append({"nhánh": c.nhánh, "lr": c.lr, "epoch": c.epoch, "cv_macro_f1": c.macro_f1_oof,
                     "holdout_macro_f1": mf1(y, pred), "holdout_accuracy": float((y == pred).mean()),
                     "holdout_macro_f1_3lop": float(f1_score(p["ground_truth_label_3"], p["predicted_label_3"],
                                                             average="macro", zero_division=0)),
                     **{f"f1_{label}": float(v) for label, v in zip(common.FINE_LABELS, per)}})
    if not rows:
        print("Chưa có kết quả Holdout.")
        return
    table = pd.DataFrame(rows)
    table.to_csv(SWEEP / "holdout_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n{'=' * 70}\nHOLDOUT (610 bài) - model train trên toàn bộ Tune, số epoch chọn bằng CV\n{'=' * 70}")
    print(table.round(4).to_string(index=False))

    print(f"\n{'-' * 70}\nDAPT so với base PhoBERT, cùng lr (chênh = dapt - nodapt, trên Holdout)\n{'-' * 70}")
    by = {(r["nhánh"], r["lr"]): int(r["epoch"]) for r in rows}
    for lr in sorted({r["lr"] for r in rows}):
        if ("dapt", lr) in by and ("nodapt", lr) in by:
            d, lo, hi, p, oa, ob = paired(load_pred("dapt", lr, by[("dapt", lr)]),
                                          load_pred("nodapt", lr, by[("nodapt", lr)]))
            print(f"lr {lr}: chênh {d:+.4f}, KTC 95% [{lo:+.4f}, {hi:+.4f}], "
                  f"McNemar: chỉ dapt đúng {oa}, chỉ nodapt đúng {ob}, p = {p:.3f}")
    print(f"\nGhi {SWEEP / 'holdout_summary.csv'}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    configs = chosen_configs()
    print("Cấu hình (số epoch chọn theo CV):")
    print(configs.round(4).to_string(index=False))
    if not args.summary_only:
        tune, holdout = common.load_ground_truth_tune_holdout(fine=True)
        for c in configs.itertuples():
            run(c.nhánh, c.lr, int(c.epoch), tune, holdout, args.batch_size)
    summary(configs)


if __name__ == "__main__":
    main()
