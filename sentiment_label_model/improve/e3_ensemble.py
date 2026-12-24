"""Gộp xác suất PhoBERT (DAPT, lr 1e-5, 8 epoch) với TF-IDF + LR: p = w * PhoBERT + (1 - w) * TF-IDF.

w chọn bằng macro-F1 OOF trên Tune (cùng 5 fold), rồi áp lên Holdout. Cần chạy e3_baseline_tfidf.py trước.
Ra: in kết quả; sentiment_label_model/data/sweep/ensemble_summary.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentiment_label_model.improve.e3_baseline_tfidf import folds_of, make_model, mf1, paired, to_text  # noqa: E402
from sentiment_label_model.model import common  # noqa: E402

D = common.DATA_DIR / "sweep"
L = common.FINE_LABELS
KEY = common.GT_KEY_COLUMN


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    best = pd.read_csv(D / "tfidf_lr_cv.csv", encoding="utf-8-sig").iloc[0]
    params = (tuple(int(v) for v in best["ngram"].split("-")), int(best["min_df"]), float(best["C"]))
    tune, holdout = common.load_ground_truth_tune_holdout(fine=True)
    tune, holdout = tune.reset_index(drop=True), holdout.reset_index(drop=True)
    xt, xh = np.array(to_text(tune), dtype=object), np.array(to_text(holdout), dtype=object)
    yt, yh = tune["ground_truth_label"].to_numpy(), holdout["ground_truth_label"].to_numpy()

    # TF-IDF: xác suất OOF trên Tune và xác suất Holdout (cột theo thứ tự L)
    tf_oof = np.zeros((len(yt), len(L)))
    for tr, va in folds_of(yt):
        m = make_model(*params).fit(xt[tr], yt[tr])
        tf_oof[va] = m.predict_proba(xt[va])[:, [list(m.classes_).index(l) for l in L]]
    m = make_model(*params).fit(xt, yt)
    tf_hold = m.predict_proba(xh)[:, [list(m.classes_).index(l) for l in L]]

    # PhoBERT: OOF epoch 8 của lr 1e-5 (DAPT) và dự đoán Holdout của mô hình train trên toàn Tune
    cols = [f"prob5_{l}" for l in L]
    oof = pd.read_csv(D / "oof_dapt_lr1e-5.csv", encoding="utf-8-sig", dtype={KEY: str})
    oof = oof[oof["epoch"] == 8].set_index(KEY).loc[tune[KEY].astype(str)]
    pb_oof = oof[cols].to_numpy()
    hold = pd.read_csv(D / "holdout_dapt_lr1e-5_ep8.csv", encoding="utf-8-sig", dtype={KEY: str})
    pb_hold = hold.set_index(KEY).loc[holdout[KEY].astype(str)][cols].to_numpy()
    assert (oof["ground_truth_label"].to_numpy() == yt).all()

    rows = []
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        cv = mf1(yt, np.array(L)[(w * pb_oof + (1 - w) * tf_oof).argmax(1)])
        ho_pred = np.array(L)[(w * pb_hold + (1 - w) * tf_hold).argmax(1)]
        rows.append({"w_phobert": w, "cv_macro_f1": cv, "holdout_macro_f1": mf1(yh, ho_pred),
                     "holdout_accuracy": float((ho_pred == yh).mean())})
    table = pd.DataFrame(rows)
    table.to_csv(D / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    print(table.round(4).to_string(index=False))
    w = float(table.loc[table["cv_macro_f1"].idxmax(), "w_phobert"])
    ens = np.array(L)[(w * pb_hold + (1 - w) * tf_hold).argmax(1)]
    pb = np.array(L)[pb_hold.argmax(1)]
    print(f"\nw chọn theo CV = {w}")
    paired("Ensemble − PhoBERT", yh, ens, pb)


if __name__ == "__main__":
    main()
