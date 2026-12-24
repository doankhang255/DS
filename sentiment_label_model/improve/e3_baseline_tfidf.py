"""Baseline TF-IDF + Logistic Regression cho E3, cùng Tune / Holdout và cùng 5 fold với PhoBERT.

- Văn bản: các câu đã tách từ (Tokenize_content_sentences, từ ghép nối bằng _), nối lại, chữ thường.
- TF-IDF sublinear_tf (1 + log tf), chuẩn hoá L2; LR đa lớp, class_weight="balanced" (= N/(K N_c), như PhoBERT).
- Chọn (ngram, min_df, C) bằng macro-F1 OOF trên Tune (cùng StratifiedKFold(5, seed 42) như e3_lr_sweep),
  rồi train lại trên toàn Tune và chấm Holdout một lần. Kèm baseline "đoán lớp đông nhất".
- So cặp với PhoBERT trên Holdout (bootstrap 2.000 + McNemar), dùng file holdout_*.csv của e3_holdout_eval.

    python sentiment_label_model/improve/e3_baseline_tfidf.py
Ra: sentiment_label_model/data/sweep/tfidf_lr_cv.csv, holdout_tfidf_lr.csv.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy.stats import binomtest  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from sentiment_label_model.model import common  # noqa: E402

OUT_DIR = common.DATA_DIR / "sweep"
LABELS = common.FINE_LABELS
GRID = {"ngram": [(1, 1), (1, 2)], "min_df": [1, 2], "C": [0.3, 1.0, 3.0, 10.0]}


def to_text(frame: pd.DataFrame) -> list[str]:
    return [" ".join(common.build_sentence_strings(s)).lower() for s in frame[common.SENTENCES_COLUMN]]


def make_model(ngram, min_df, C):
    return make_pipeline(
        TfidfVectorizer(ngram_range=ngram, min_df=min_df, sublinear_tf=True, token_pattern=r"(?u)\S+"),
        LogisticRegression(C=C, class_weight="balanced", max_iter=3000),
    )


def folds_of(y_labels: np.ndarray) -> list:
    """Cùng 5 fold như e3_lr_sweep (split trên nhãn mã hoá số, cùng thứ tự dòng, cùng seed)."""
    y_ids = np.array([LABELS.index(v) for v in y_labels])
    return list(StratifiedKFold(5, shuffle=True, random_state=common.RANDOM_SEED).split(np.zeros(len(y_ids)), y_ids))


def mf1(y, p) -> float:
    return float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def paired(name: str, y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> None:
    """a - b trên cùng bài: chênh macro-F1, KTC bootstrap 95%, McNemar."""
    rng = np.random.default_rng(common.RANDOM_SEED)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(mf1(y[i], a[i]) - mf1(y[i], b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    only_a, only_b = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    print(f"{name}: chênh {mf1(y, a) - mf1(y, b):+.4f}, KTC 95% [{lo:+.4f}, {hi:+.4f}], "
          f"chỉ bên trái đúng {only_a}, chỉ bên phải đúng {only_b}, McNemar p = {p:.3g}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tune, holdout = common.load_ground_truth_tune_holdout(fine=True)
    tune, holdout = tune.reset_index(drop=True), holdout.reset_index(drop=True)
    x_tune, x_hold = np.array(to_text(tune), dtype=object), np.array(to_text(holdout), dtype=object)
    y_tune, y_hold = tune["ground_truth_label"].to_numpy(), holdout["ground_truth_label"].to_numpy()

    folds = folds_of(y_tune)

    rows = []
    for ngram, min_df, C in itertools.product(GRID["ngram"], GRID["min_df"], GRID["C"]):
        oof = np.empty(len(y_tune), dtype=object)
        per_fold = []
        for tr, va in folds:
            m = make_model(ngram, min_df, C).fit(x_tune[tr], y_tune[tr])
            oof[va] = m.predict(x_tune[va])
            per_fold.append(mf1(y_tune[va], oof[va]))
        rows.append({"ngram": f"{ngram[0]}-{ngram[1]}", "min_df": min_df, "C": C, "cv_macro_f1": mf1(y_tune, oof),
                     "fold_std": float(np.std(per_fold, ddof=1)), "cv_accuracy": float((oof == y_tune).mean())})
        print(f"ngram {ngram} min_df {min_df} C {C:>5}: CV macro-F1 {rows[-1]['cv_macro_f1']:.4f} "
              f"(ĐLC fold {rows[-1]['fold_std']:.3f})", flush=True)
    cv = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUT_DIR / "tfidf_lr_cv.csv", index=False, encoding="utf-8-sig")
    best = cv.iloc[0]
    ngram = tuple(int(v) for v in best["ngram"].split("-"))
    print(f"\nTốt nhất trên CV: ngram {ngram}, min_df {best['min_df']}, C {best['C']} -> {best['cv_macro_f1']:.4f}")

    model = make_model(ngram, int(best["min_df"]), float(best["C"])).fit(x_tune, y_tune)
    pred = model.predict(x_hold)
    per = f1_score(y_hold, pred, labels=LABELS, average=None, zero_division=0)
    print(f"\nHoldout TF-IDF + LR: macro-F1 {mf1(y_hold, pred):.4f}, accuracy {(pred == y_hold).mean():.4f}")
    print("F1 từng lớp: " + "; ".join(f"{l} {v:.3f}" for l, v in zip(LABELS, per)))
    major = pd.Series(y_tune).mode()[0]
    maj = np.full(len(y_hold), major, dtype=object)
    print(f"Holdout đoán lớp đông nhất ({major}): macro-F1 {mf1(y_hold, maj):.4f}, accuracy {(maj == y_hold).mean():.4f}")
    pd.DataFrame({common.GT_KEY_COLUMN: holdout[common.GT_KEY_COLUMN], "ground_truth_label": y_hold,
                  "predicted_label": pred}).to_csv(OUT_DIR / "holdout_tfidf_lr.csv", index=False, encoding="utf-8-sig")

    # từ có trọng số lớn nhất mỗi lớp (để kiểm tra mô hình học gì)
    vec, lr = model.steps[0][1], model.steps[1][1]
    vocab = np.array(vec.get_feature_names_out())
    print("\nTừ nặng nhất mỗi lớp:")
    for k, label in enumerate(lr.classes_):
        print(f"  {label}: " + ", ".join(vocab[np.argsort(lr.coef_[k])[::-1][:12]]))

    print("\nSo cặp trên Holdout (TF-IDF − PhoBERT):")
    key = common.GT_KEY_COLUMN
    ours = pd.DataFrame({key: holdout[key].astype(str), "tfidf": pred, "y": y_hold})
    for f in sorted(OUT_DIR.glob("holdout_*_lr*_ep*.csv")):
        other = pd.read_csv(f, encoding="utf-8-sig", dtype={key: str})[[key, "predicted_label"]]
        m = ours.merge(other, on=key, how="inner")
        assert len(m) == len(ours), f.name
        paired(f.stem.replace("holdout_", ""), m["y"].to_numpy(), m["tfidf"].to_numpy(),
               m["predicted_label"].to_numpy())


if __name__ == "__main__":
    main()
