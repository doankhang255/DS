"""Kéo các bảng từ Neon về data_news/db_cache/<bảng>.parquet để train / backtest đọc tại máy.

Chỉ kéo lại khi database có lần nạp mới (so last_load_run trong app_settings với lần kéo trước), để không
tốn giới hạn tải ra của Neon. Content / sapo không có trên Neon: nối cache với kho parquet theo link.

    python db/pull_cache.py                    # kéo nếu có dữ liệu mới
    python db/pull_cache.py --force            # kéo lại dù không có gì mới
    python db/pull_cache.py --tables articles article_company

Kết nối: DATABASE_URL_DIRECT trong .env.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data_news" / "db_cache"
STAMP = CACHE_DIR / "_last_load_run.txt"
TABLES = ["sources", "companies", "company_symbols", "company_names", "articles", "article_company",
          "sentiment_predictions", "pipeline_runs"]
TIME_COLUMNS = {"publication_date", "first_seen_at", "scored_at", "started_at", "finished_at", "computed_at",
                "updated_at", "created_at"}
TEXT_COLUMNS = {"article_id", "link", "symbol", "name", "evidence", "content_hash", "title", "category", "note",
                "valid_from", "valid_to"}
REAL_COLUMNS = {"prob_negative", "prob_neutral", "prob_positive", "prob_neutral_negative", "prob_neutral_positive",
                "score", "confidence", "rank_score"}


def pull_table(conn, table: str) -> pd.DataFrame:
    """Tải 1 bảng từ Neon về máy, đổi đúng kiểu dữ liệu."""
    buffer = io.BytesIO()
    with conn.cursor().copy(f"COPY (SELECT * FROM {table}) TO STDOUT (FORMAT csv, HEADER)") as copy:
        for block in copy:
            buffer.write(block)
    buffer.seek(0)
    df = pd.read_csv(buffer, dtype=str, keep_default_na=False, na_values=[""])
    for column in df.columns:
        if column in TEXT_COLUMNS:
            continue
        if column in TIME_COLUMNS:
            df[column] = pd.to_datetime(df[column], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
            continue
        values = set(df[column].dropna().unique())
        if values and values <= {"t", "f"}:
            df[column] = df[column].map({"t": True, "f": False})
            continue
        try:
            numbers = pd.to_numeric(df[column])
        except (ValueError, TypeError):
            continue
        if column not in REAL_COLUMNS and (numbers.dropna() % 1 == 0).all():
            numbers = numbers.astype("Int64")
        df[column] = numbers
    return df


def main() -> None:
    """Kéo các bảng về db_cache; Neon không có gì mới thì bỏ qua."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", nargs="+", default=TABLES, choices=TABLES)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--url-env", default="DATABASE_URL_DIRECT")
    args = parser.parse_args()

    import psycopg
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    url = os.environ.get(args.url_env)
    if not url:
        sys.exit(f"Thiếu biến {args.url_env} (đặt trong .env)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(url, connect_timeout=30) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = 'last_load_run'").fetchone()
        last_run = row[0] if row else ""
        if not args.force and STAMP.exists() and STAMP.read_text().strip() == last_run:
            print(f"Cache đã mới (lần nạp {last_run}), không kéo lại. Dùng --force để kéo lại.")
            return
        for table in args.tables:
            started = time.time()
            df = pull_table(conn, table)
            df.to_parquet(CACHE_DIR / f"{table}.parquet", index=False)
            print(f"  {table:<22} {len(df):>9,} dòng  ({time.time() - started:.1f}s)")
    STAMP.write_text(last_run)
    print(f"Đã ghi {CACHE_DIR} (lần nạp {last_run})")


if __name__ == "__main__":
    main()
