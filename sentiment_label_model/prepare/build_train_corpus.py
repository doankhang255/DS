"""Bước 0: dựng kho chữ để train PhoBERT từ 4 file sạch trên máy Mac.

- Bài: is_equity = True trong data_news/firm_extract/equity_news_articles.csv, văn bản lấy từ
  data_news/clean/<trang>_clean.parquet đúng như bước chấm (score_equity_news.load_articles: nội dung, không có thì sapo,
  không có nữa thì tiêu đề).
- Chỉ lấy bài có publication_date tới hết TRAIN_UNTIL (31/12/2025): bài từ 2026 để riêng cho backtest, model không
  được thấy chúng lúc train.
- Tách câu + tách từ bằng underthesea (model/common.py::segment_text, cùng cách với bước chấm).
- Ra data_news/sentiment/train/equity_corpus_tokenized.parquet: link, article_id, publication_date, domain_norm,
  text_source, Tokenize_content_sentences (list câu, mỗi câu là list từ, từ ghép nối bằng _).

Chạy theo từng phần --part-size bài, mỗi phần ghi 1 file trong <out>.parts/: dừng giữa chừng thì chạy lại lệnh cũ, chỉ
làm tiếp các phần còn thiếu. Ghép xong thì xoá thư mục phần. Bài có nhãn KHÔNG bị loại ở đây (file nhãn thêm sau): bước
E1 loại lúc chạy.

Chạy (từ gốc repo):
    .venv/bin/python sentiment_label_model/prepare/build_train_corpus.py                  # bài equity tới 31/12/2025
    .venv/bin/python sentiment_label_model/prepare/build_train_corpus.py --limit 50 --out /tmp/thu.parquet   # thử
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentiment_label_model.model.common import (  # noqa: E402
    CLEAN_DIR,
    CORPUS_PATH,
    EQUITY_PATH,
    KEY_COLUMN,
    SENTENCES_COLUMN,
    scorer,
    segment_texts,
    underthesea_version,
)

OUT_COLUMNS = [KEY_COLUMN, "article_id", "publication_date", "domain_norm", "text_source", SENTENCES_COLUMN]
# Bài sau ngày này (năm 2026) dành cho backtest: không đưa vào train
TRAIN_UNTIL = "2025-12-31"


def parse_args() -> argparse.Namespace:
    """Khai báo tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=CORPUS_PATH)
    parser.add_argument("--limit", type=int, default=None, help="chỉ lấy chừng này bài mỗi trang (chạy thử)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="số tiến trình tách từ")
    parser.add_argument("--part-size", type=int, default=5000, help="số bài mỗi phần (mỗi phần 1 file, chạy lại làm tiếp)")
    parser.add_argument("--until", default=TRAIN_UNTIL,
                        help="chỉ lấy bài có publication_date tới hết ngày này, dạng YYYY-MM-DD (mặc định %(default)s)")
    args = parser.parse_args()
    pd.Timestamp(args.until)
    if len(args.until) != 10:
        parser.error("--until phải có dạng YYYY-MM-DD")
    return args


def select_articles(limit: int | None, until: str) -> pd.DataFrame:
    """Lấy bài equity đăng tới hết 2025; bài từ 2026 để dành cho backtest."""
    sc = scorer()
    articles = sc.load_articles(limit, EQUITY_PATH, sc.clean_files(CLEAN_DIR))
    dates = pd.read_csv(EQUITY_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False,
                        usecols=[KEY_COLUMN, "publication_date", "is_equity"])
    dates = dates[dates["is_equity"].eq("True")].set_index(KEY_COLUMN)["publication_date"]
    articles.insert(2, "publication_date", articles[KEY_COLUMN].map(dates))
    day = articles["publication_date"].str[:10]
    if day.isna().any() or day.eq("").any():
        raise SystemExit(f"{int((day.isna() | day.eq('')).sum()):,} bài không có publication_date trong {EQUITY_PATH.name}")
    keep = day.le(until)
    print(f"{len(articles):,} bài is_equity: giữ {int(keep.sum()):,} bài tới hết {until}, "
          f"bỏ {int((~keep).sum()):,} bài sau đó (để backtest)", flush=True)
    return articles[keep].reset_index(drop=True)


def main() -> None:
    """Tách từ toàn bộ kho theo từng phần, gộp thành file dữ liệu để học tiếp (DAPT)."""
    args = parse_args()
    sc = scorer()
    articles = select_articles(args.limit, args.until)
    print(f"Văn bản: {articles['text_source'].value_counts().to_dict()}", flush=True)

    parts_dir = args.out.parent / f"{args.out.stem}.parts"
    manifest = {
        "inputs": sc.inputs_fingerprint(EQUITY_PATH, CLEAN_DIR),
        "limit": args.limit,
        "until": args.until,
        "part_size": args.part_size,
        "n_articles": len(articles),
        "underthesea": underthesea_version(),
    }
    manifest_path = parts_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise SystemExit(f"{parts_dir} là của lần chạy với đầu vào / tham số khác: chuyển thư mục này vào Thùng rác rồi "
                         "chạy lại")
    parts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    bounds = [(s, min(s + args.part_size, len(articles))) for s in range(0, len(articles), args.part_size)]
    pending = [(s, e) for s, e in bounds if not (parts_dir / f"part_{s:07d}.parquet").exists()]
    if len(pending) < len(bounds):
        print(f"Đã có {len(bounds) - len(pending)}/{len(bounds)} phần, làm tiếp {len(pending)} phần", flush=True)
    started = time.time()
    for done, (s, e) in enumerate(pending, start=1):
        part = articles.iloc[s:e]
        segmented = segment_texts(part["text"].tolist(), args.workers)
        out = part[OUT_COLUMNS[:-1]].assign(**{SENTENCES_COLUMN: segmented})
        tmp = parts_dir / f"part_{s:07d}.parquet.tmp"
        out.to_parquet(tmp, index=False)
        tmp.replace(parts_dir / f"part_{s:07d}.parquet")
        elapsed = time.time() - started
        print(f"[{done}/{len(pending)}] bài {s:,}-{e - 1:,} ({elapsed / 60:.1f} phút, còn ~"
              f"{elapsed / done * (len(pending) - done) / 60:.0f} phút)", flush=True)

    corpus = pd.concat([pd.read_parquet(parts_dir / f"part_{s:07d}.parquet") for s, _ in bounds], ignore_index=True)
    if corpus[KEY_COLUMN].tolist() != articles[KEY_COLUMN].tolist():
        raise SystemExit(f"Các phần trong {parts_dir} không khớp danh sách bài: chuyển thư mục vào Thùng rác rồi chạy lại")
    empty = corpus[SENTENCES_COLUMN].map(len).eq(0)
    corpus = corpus[~empty].reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    corpus[OUT_COLUMNS].to_parquet(tmp, index=False)
    tmp.replace(args.out)
    shutil.rmtree(parts_dir)
    n_tokens = int(corpus[SENTENCES_COLUMN].map(lambda s: sum(len(x) for x in s)).sum())
    print(f"\n{args.out}: {len(corpus):,} bài, {n_tokens:,} từ ({int(empty.sum())} bài không có chữ bị bỏ); "
          f"đã xoá {parts_dir.name}/")
    print(f"Ngày đăng: {corpus['publication_date'].min()} -> {corpus['publication_date'].max()}")
    print(corpus["domain_norm"].value_counts().to_string())


if __name__ == "__main__":
    main()
