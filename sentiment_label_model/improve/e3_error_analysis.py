"""Phân tích lỗi trên Holdout: PhoBERT (DAPT, lr 1e-5, 8 epoch) so với baseline TF-IDF + LR.

In: bảng ai đúng / ai sai, nhãn đúng của các bài hai mô hình đoán khác nhau, độ dài bài theo nhóm, kết quả theo
nguồn nhãn (đồng thuận / đa số / phân xử). Ghi danh sách bài đoán khác nhau để đọc tay.
Cần chạy e3_holdout_eval.py và e3_baseline_tfidf.py trước.

    python sentiment_label_model/improve/e3_error_analysis.py
Ra: sentiment_label_model/data/sweep/holdout_bat_dong_tfidf_phobert.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentiment_label_model.model import common  # noqa: E402

D = common.DATA_DIR / "sweep"
KEY = common.GT_KEY_COLUMN
PHOBERT_FILE = "holdout_dapt_lr1e-5_ep8.csv"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _, holdout = common.load_ground_truth_tune_holdout(fine=True)
    holdout = holdout.assign(**{KEY: holdout[KEY].astype(str)})
    tfidf = (pd.read_csv(D / "holdout_tfidf_lr.csv", encoding="utf-8-sig", dtype={KEY: str})[[KEY, "predicted_label"]]
             .rename(columns={"predicted_label": "tfidf"}))
    phobert = pd.read_csv(D / PHOBERT_FILE, encoding="utf-8-sig", dtype={KEY: str})
    phobert["phobert_conf"] = phobert[[f"prob5_{label}" for label in common.FINE_LABELS]].max(axis=1)
    phobert = phobert[[KEY, "predicted_label", "phobert_conf"]].rename(columns={"predicted_label": "phobert"})
    m = holdout.merge(tfidf, on=KEY).merge(phobert, on=KEY)
    assert len(m) == len(holdout), "thiếu dự đoán cho một số bài Holdout"

    y = m["ground_truth_label"]
    tf_ok, pb_ok = m["tfidf"].eq(y), m["phobert"].eq(y)
    m["ai_dung"] = np.select([tf_ok & pb_ok, pb_ok, tf_ok], ["ca_hai", "chi_phobert", "chi_tfidf"], "ca_hai_sai")
    m["n_words"] = m["text"].fillna("").str.split().str.len()
    m["year"] = pd.to_datetime(m["publication_date"], errors="coerce").dt.year

    print("Ai đúng (610 bài Holdout):")
    print(m["ai_dung"].value_counts().to_string())
    diff = m[m["tfidf"] != m["phobert"]]
    print(f"\nHai mô hình đoán khác nhau: {len(diff)} bài")
    print(pd.crosstab(diff["ground_truth_label"], diff["ai_dung"]).to_string())
    print("\nTrung vị số chữ theo nhóm:")
    print(m.groupby("ai_dung")["n_words"].median().to_string())

    print("\nTheo nguồn nhãn (tỉ lệ trong nhóm):")
    print(pd.crosstab(m["nguon_nhan"], m["ai_dung"], normalize="index").round(2).to_string())
    acc = m.groupby("nguon_nhan").agg(n=(KEY, "size"), acc_phobert=("phobert", lambda s: s.eq(y[s.index]).mean()),
                                      acc_tfidf=("tfidf", lambda s: s.eq(y[s.index]).mean()))
    print(acc.round(3).to_string())

    cols = [KEY, "year", "ai_dung", "ground_truth_label", "tfidf", "phobert", "phobert_conf", "nguon_nhan",
            "nhan_ban", "nhan_duc", "nhan_dat", "n_words", "title", "description", "link"]
    out = D / "holdout_bat_dong_tfidf_phobert.csv"
    diff.sort_values(["ai_dung", "ground_truth_label"])[cols].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nGhi {out}")


if __name__ == "__main__":
    main()
