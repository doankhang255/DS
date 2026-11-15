"""Chạy extract_symbols_offline cho toàn bộ corpus (equity_news_clean_content.parquet), xuất CSV theo chunk.

Mỗi chunk (mặc định 5.000 bài) ghi ra file tạm rồi mới đổi tên (os.replace), nên lần
chạy bị ngắt giữa chừng không để lại file hỏng; chạy lại thì bỏ qua các chunk đã có
(đổi extractor, danh sách mã hay corpus thì phải xoá thư mục chunks trước khi chạy lại: tên chunk
theo vị trí dòng trong corpus).
Cuối cùng kiểm tra từng chunk đủ đúng các bài của nó rồi gộp thành firm_symbols.csv: bài có ít
nhất 1 mã, mỗi mã 1 dòng: article_id (16 ký tự đầu sha1(link), xem filter_equity_news.article_id; không
đổi khi corpus được gộp / sắp lại, khác source_row_id), matched_by, evidence, symbol, position (tiêu đề /
sapo / nội dung), mentions (số lần công ty được nhắc), body_mentions (số lần nhắc riêng trong phần nội
dung, không tính tiêu đề/sapo), first_word (số chữ đứng trước lần nhắc đầu tiên, đếm từ đầu tiêu đề - cho
luật "tên trong 25 chữ đầu" của Tetlock).

Bài không có mã nào: xem equity_news_articles.csv (symbols rỗng). Bài chỉ nhắc tên dùng chung cho nhiều mã
("CTCP Nam Việt" = ANV/NAV) mà không ghi mã nào trong số đó và không có mã nào khác thì in ra khi chạy.

    python Firm_extractor/run_firm_extractor.py [--chunk-size 5000] [--workers 4]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from call_firm_extractor import SHARED_NAME_EXCLUDED, extract_symbols_offline
from filter_equity_news import article_id

ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "data_news" / "equity_news_clean_content.parquet"
OUT_DIR = ROOT / "data_news" / "firm_extract"
COLUMNS = ["article_id", "matched_by", "evidence", "symbol", "position", "mentions", "body_mentions", "first_word"]
# Cột của corpus cần để gắn mã
TAG_COLUMNS = ["article_id", "title", "description", "content", "publication_date"]


def chunk_path(chunk_dir: Path, start: int, end: int) -> Path:
    return chunk_dir / f"rows_{start:06d}_{end - 1:06d}.csv"


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def read_chunk(path: Path) -> pd.DataFrame:
    # dtype=str + keep_default_na=False: đọc lại đúng nguyên văn, không biến "NA"/"NULL" thành rỗng
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def mask_copied_content(corpus: pd.DataFrame) -> pd.DataFrame:
    """Bài không crawl được nội dung: clean_content.py thay content bằng description và đánh dấu ở
    content_from_description -> bỏ content khi gắn mã để sapo không bị đếm 2 lần."""
    if "content_from_description" not in corpus:
        return corpus
    corpus = corpus.copy()
    copied = corpus["content_from_description"].fillna(False).to_numpy(dtype=bool)
    corpus.loc[copied, "content"] = None
    return corpus


def tag_articles(articles: pd.DataFrame) -> pd.DataFrame:
    """Gắn mã cho từng bài (cột TAG_COLUMNS) -> các dòng COLUMNS; bài không có mã: 1 dòng chỉ có article_id."""
    records = []
    for key, title, description, content, publication_date in articles[TAG_COLUMNS].itertuples(index=False, name=None):
        found = extract_symbols_offline(title, description, content, publication_date)
        if not found:
            records.append({"article_id": key})
        for item in found:
            records.append({"article_id": key, **item})
    df = pd.DataFrame(records, columns=COLUMNS)
    for column in ("mentions", "body_mentions", "first_word"):  # bài không có mã để trống, không thành "6.0"
        df[column] = df[column].astype("Int64")
    return df


def process_chunk(articles: pd.DataFrame, path: Path) -> tuple[Path, int, int]:
    df = tag_articles(articles)
    write_csv_atomic(df, path)
    return path, len(articles), len(df)


def check_chunk(path: Path, expected_ids: pd.Series) -> pd.DataFrame:
    df = read_chunk(path)
    if list(df.columns) != COLUMNS or set(df["article_id"]) != set(expected_ids):
        raise ValueError(f"{path.name}: thiếu/thừa bài hoặc sai cột - xoá file này rồi chạy lại")
    return df


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="chỉ chạy N bài đầu (để thử)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    chunk_dir = args.out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    columns = ["link", "title", "description", "content", "publication_date"]
    if "content_from_description" in pq.read_schema(INPUT_PATH).names:
        columns.append("content_from_description")
    corpus = pd.read_parquet(INPUT_PATH, columns=columns)
    corpus.insert(0, "article_id", corpus["link"].map(article_id))
    corpus = mask_copied_content(corpus).reset_index(drop=True)
    if args.limit:
        corpus = corpus.head(args.limit)
    n = len(corpus)
    bounds = [(s, min(s + args.chunk_size, n)) for s in range(0, n, args.chunk_size)]
    todo = [(s, e) for s, e in bounds if not chunk_path(chunk_dir, s, e).exists()]
    print(f"{n:,} bài, {len(bounds)} chunk; đã có {len(bounds) - len(todo)}, cần chạy {len(todo)}", flush=True)

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(process_chunk, corpus.iloc[s:e][TAG_COLUMNS], chunk_path(chunk_dir, s, e)) for s, e in todo
        ]
        for done, future in enumerate(as_completed(futures), 1):
            path, n_articles, n_rows = future.result()
            print(f"[{done}/{len(todo)}] {path.name}: {n_articles:,} bài -> {n_rows:,} dòng "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)

    merged = pd.concat(
        [check_chunk(chunk_path(chunk_dir, s, e), corpus["article_id"].iloc[s:e]) for s, e in bounds],
        ignore_index=True,
    )
    has_symbol = merged["symbol"].ne("")
    matched = merged[has_symbol]
    write_csv_atomic(matched, args.out_dir / "firm_symbols.csv")

    n_articles = merged["article_id"].nunique()
    print(f"\nĐã gộp {len(bounds)} chunk vào {args.out_dir}")
    print(f"firm_symbols.csv: {matched['article_id'].nunique():,}/{n_articles:,} bài có ít nhất 1 mã, "
          f"{len(matched):,} cặp bài-mã")
    print(matched["matched_by"].value_counts().to_string())
    shared = merged[merged["matched_by"] == SHARED_NAME_EXCLUDED]
    print(f"{n_articles - matched['article_id'].nunique():,} bài không có mã; {len(shared)} bài trong số đó chỉ nhắc tên "
          "dùng chung nhiều mã:")
    for key, evidence in zip(shared["article_id"], shared["evidence"]):
        print(f"  {key}: {evidence}")


if __name__ == "__main__":
    main()
