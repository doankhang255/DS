"""Nạp dữ liệu từ file trên máy lên database Neon (lược đồ db/schema.sql).

Đọc:
- kho tin đã làm sạch: 4 file data_news/clean/<trang>_clean.parquet (vietstock, stockbiz, dantri, baodautu).
  Lấy link, ngày, nguồn, chuyên mục, tiêu đề, và
  content_hash = sha1(title, description, content). content / description KHÔNG được gửi lên database.
- data_news/firm_extract/equity_news_articles.csv (article_type, is_equity, subject_symbols)
  và firm_symbols.csv (cặp bài–mã).
- data_news/vn_stock_symbols.csv, name_history.csv, subsidiary_names.csv (danh mục công ty).
- file điểm sentiment (--scores, nếu có): link, prob_negative, prob_neutral, prob_positive của cả bài (model 5 mức
  có thêm level, prob_neutral_negative, prob_neutral_positive);
  nhãn cả bài được gán cho mọi công ty chủ thể của bài. File là bản đầy đủ của model --model-version: điểm của
  model đó trên database mà không còn trong file (vd cặp không còn là chủ thể) bị xoá, cùng ngưỡng
  --max-delete-share. Chỉ ghi dòng điểm mới / đổi (scored_at = lúc ghi). Không có --scores thì không đụng điểm.

Ghi: so với bản đang có trên database theo khoá, rồi thêm / sửa / xoá trong 1 giao dịch (web vẫn đọc bản cũ
cho tới khi xong). Bài không còn trong kho thì bị xoá (kèm cặp bài–mã và điểm); từ chối nếu số bài (hay số điểm
của model) bị xoá vượt --max-delete-share, trừ khi có --force-delete. Mỗi lần chạy ghi 1 dòng pipeline_runs.

Khoá: article_id = 16 ký tự đầu sha1(link), dùng đúng hàm article_id của Firm_extractor/call_firm_extractor.py.
Công ty: 1 dòng vn_stock_symbols.csv = 1 công ty, trừ nhóm SAME_COMPANY_SYMBOLS của Firm_extractor
(ANI + SIC = 1 công ty, mã chính là mã đang niêm yết). Cặp bài–mã trùng công ty sau khi gộp nhóm thì gộp làm
1 dòng: giữ dòng không phải "cùng công ty", số lần nhắc lớn nhất, vị trí sớm nhất.

    python db/load_data.py --dry-run                   # đọc + kiểm tra, không kết nối database
    python db/load_data.py --apply-schema              # tạo bảng (db/schema.sql) rồi nạp
    python db/load_data.py                             # cập nhật sau khi kho / Firm_extractor / model chạy lại
    python db/load_data.py --scores PATH --model-version E3-article
    python db/load_data.py --corpus data_news/clean/dantri_clean.parquet ...   # chỉ định từng file kho
    python db/load_data.py --delta --corpus W/clean/*.parquet --firm-dir W/firm --scores W/scores.parquet \
        --lookup-dir W/state                           # nút Cập nhật trên mạng: chỉ thêm / sửa các bài này

--delta (pipeline/online.py): kho, firm_extract và file điểm CHỈ gồm các bài mới / đổi. Không xoá bài nào khác;
cặp / điểm cũ của chính các bài này mà không còn thì xoá. Bài mới (cả 2 chế độ) có first_run_id = lần nạp này.

Kết nối: biến DATABASE_URL_DIRECT trong .env (chuỗi direct của Neon, không có -pooler).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Firm_extractor.call_firm_extractor import SAME_COMPANY_SYMBOLS, article_id  # noqa: E402

DATA_DIR = ROOT / "data_news"
DEFAULT_CORPUS = DATA_DIR / "clean"                 # thư mục chứa <trang>_clean.parquet
CORPUS_GLOB = "*_clean.parquet"
DEFAULT_FIRM_DIR = DATA_DIR / "firm_extract"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
TZ = "Asia/Ho_Chi_Minh"

SOURCE_NAMES = {"vietstock.vn": "Vietstock", "stockbiz.vn": "Stockbiz",
                "baodautu.vn": "Báo Đầu tư", "dantri.com.vn": "Dân trí"}
MATCHED_BY = {"mã CK", "tên công ty", "thương hiệu", "tên rút gọn", "cùng công ty"}
SAME_COMPANY_COPY = "cùng công ty"        # dòng Firm_extractor chép sang mã cùng công ty
POSITION_ORDER = {"tiêu đề": 0, "sapo": 1, "nội dung": 2}
ARTICLE_TYPES = {"tin công ty", "tin tổng hợp và thị trường", "không có công ty niêm yết",
                 "tin tức khác", "nội dung rỗng", "quảng cáo"}
NAME_TYPES = {"tên hiện tại": "official", "tên cũ": "old"}
RULE_PREFIX = "luật ngày - "
LABELS = ["negative", "neutral", "positive"]   # thứ tự cột prob_*
# Model 5 mức: cột thêm trong file điểm (score_equity_news.py) và trên sentiment_predictions; level -> label 3 lớp
FINE_COLUMNS = ["level", "prob_neutral_negative", "prob_neutral_positive"]
LEVEL_TO_LABEL = {"positive": "positive", "positive-neutral": "neutral", "neutral": "neutral",
                  "neutral-negative": "neutral", "negative": "negative"}


# ---------------------------------------------------------------- đọc và chuẩn hoá file

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def split_names(value: str) -> list[str]:
    """Các tên cách nhau " | " trong vn_stock_symbols.csv."""
    return [name.strip() for name in re.split(r"\s*\|\s*", value) if name.strip()]


def fold(text: str) -> str:
    """Viết thường, bỏ dấu (đ -> d), gộp khoảng trắng: để tìm "hoa phat" ra HPG."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(text.lower().split())


def day(value: str) -> date | None:
    return date.fromisoformat(value) if value else None


def empty_to_none(series: pd.Series) -> pd.Series:
    return series.where(series.ne(""), None)


def build_companies(lookup_dir: Path) -> dict:
    """companies, company_symbols, company_names, subsidiary_names (tham chiếu công ty bằng mã chính)."""
    vs = read_csv(lookup_dir / "vn_stock_symbols.csv")
    nh = read_csv(lookup_dir / "name_history.csv")
    sub = read_csv(lookup_dir / "subsidiary_names.csv")

    status = dict(zip(vs["symbol"], vs["status"]))
    key_to_company = {symbol: symbol for symbol in vs["symbol"]}
    for symbols, _names in SAME_COMPANY_SYMBOLS:
        present = [s for s in symbols if s in status]
        listed = sorted(s for s in present if status[s] == "listed")
        primary = (listed or sorted(present))[0]
        for symbol in present:
            key_to_company[symbol] = primary

    names: dict[tuple, dict] = {}

    def add_name(company: str, name: str, name_type: str, **meta) -> None:
        record = names.setdefault((company, name, name_type), {
            "company_symbol": company, "name": name, "name_type": name_type, "valid_from": None,
            "valid_to": None, "basis": None, "source_url": None, "confidence": None, "note": None})
        for field, value in meta.items():
            if value not in (None, ""):
                record[field] = value

    companies = []
    for row in vs.itertuples(index=False):
        company = key_to_company[row.symbol]
        for column, name_type in (("organ_name", "official"), ("old_names", "old"),
                                  ("brand_name", "brand"), ("popular_names", "popular")):
            for name in split_names(getattr(row, column)):
                add_name(company, name, name_type)
        if row.symbol == company:
            brands = split_names(row.brand_name)
            companies.append({"symbol": company, "organ_name": split_names(row.organ_name)[0],
                              "short_name": brands[0] if brands else None, "status": row.status})

    def exchange(value: str) -> str | None:
        value = value.strip()
        return None if not value or value.upper() == "DELISTED" else value

    symbols = [{"company_symbol": key_to_company[row.symbol], "symbol": row.symbol,
                "exchange": exchange(row.exchange), "valid_from": None, "valid_to": None}
               for row in vs.itertuples(index=False)]

    is_rule = nh["loai"].str.startswith(RULE_PREFIX)
    for row in nh[~is_rule].itertuples(index=False):
        if row.loai not in NAME_TYPES:
            raise ValueError(f"name_history.csv: loai lạ {row.loai!r}")
        add_name(key_to_company[row.symbol], row.ten.strip(), NAME_TYPES[row.loai],
                 valid_from=day(row.tu), valid_to=day(row.den), basis=row.can_cu,
                 source_url=row.nguon_url, confidence=row.do_tin_cay, note=row.ghi_chu)

    # Dòng "luật ngày": mã / tên chỉ thuộc công ty trong [tu, den]; trước khoảng thuộc công ty ở cột truoc,
    # sau khoảng thuộc công ty ở cột sau (trống: không thuộc ai).
    for row in nh[is_rule].itertuples(index=False):
        kind = row.loai[len(RULE_PREFIX):]
        start, end = day(row.tu), day(row.den)
        before = start - timedelta(days=1) if start else None
        after = end + timedelta(days=1) if end else None
        if kind == "mã":
            own = next(s for s in symbols if s["symbol"] == row.symbol
                       and s["company_symbol"] == key_to_company[row.symbol])
            own["valid_from"], own["valid_to"] = start, end
            if row.truoc and start:
                symbols.append({"company_symbol": key_to_company[row.truoc], "symbol": row.symbol,
                                "exchange": None, "valid_from": None, "valid_to": before})
            if row.sau and end:
                symbols.append({"company_symbol": key_to_company[row.sau], "symbol": row.symbol,
                                "exchange": None, "valid_from": after, "valid_to": None})
        elif kind == "tên":
            meta = {"basis": row.can_cu, "confidence": row.do_tin_cay, "note": row.ghi_chu}
            add_name(key_to_company[row.symbol], row.ten.strip(), "short", valid_from=start, valid_to=end, **meta)
            if row.truoc and start:
                add_name(key_to_company[row.truoc], row.ten.strip(), "short", valid_to=before, **meta)
            if row.sau and end:
                add_name(key_to_company[row.sau], row.ten.strip(), "short", valid_from=after, **meta)
        else:
            raise ValueError(f"name_history.csv: loai lạ {row.loai!r}")

    companies = pd.DataFrame(companies)
    symbols = pd.DataFrame(symbols)
    names = pd.DataFrame(list(names.values()))
    words = (pd.concat([symbols.rename(columns={"symbol": "word"})[["company_symbol", "word"]],
                        names.rename(columns={"name": "word"})[["company_symbol", "word"]]])
             .groupby("company_symbol")["word"].agg(lambda s: " ".join(dict.fromkeys(s))))
    companies["search_text"] = companies["symbol"].map(words).fillna(companies["symbol"]).map(fold)

    subsidiaries = pd.DataFrame({"name": sub["ten"].str.strip(),
                                 "parent_symbol": sub["cong_ty_me"].map(key_to_company),
                                 "note": empty_to_none(sub["ghi_chu"])})
    return {"companies": companies, "company_symbols": symbols, "company_names": names,
            "subsidiary_names": subsidiaries, "key_to_company": key_to_company}


def corpus_files(paths: list[Path], need_all: bool = True) -> list[Path]:
    """Thư mục -> mọi <trang>_clean.parquet trong đó (phải đủ 4 trang, trừ khi need_all=False); file -> giữ nguyên."""
    files = []
    for path in paths:
        if path.is_dir():
            found = sorted(path.glob(CORPUS_GLOB))
            if need_all and len(found) < len(SOURCE_NAMES):
                sys.exit(f"{path}: chỉ có {len(found)} file {CORPUS_GLOB} ({[f.name for f in found]}), "
                         f"cần đủ {len(SOURCE_NAMES)} trang. Muốn nạp riêng vài trang thì chỉ định từng file.")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            sys.exit(f"Không thấy kho: {path}")
    return files


def content_hashes(df: pd.DataFrame) -> list[str]:
    """sha1(title, description, content): cột articles.content_hash trên Neon, cũng ghi trong file R2."""
    sep = "\x1f"
    return [hashlib.sha1(f"{t}{sep}{d}{sep}{c}".encode("utf-8")).hexdigest()
            for t, d, c in zip(df["title"].fillna(""), df["description"].fillna(""), df["content"].fillna(""))]


def local_time(values: pd.Series) -> pd.Series:
    """Giờ trong kho là giờ Việt Nam, không có múi giờ: gắn Asia/Ho_Chi_Minh."""
    published = pd.to_datetime(values)
    return published.dt.tz_localize(TZ) if published.dt.tz is None else published


def build_articles(corpus: list[Path], firm_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(articles, equity_news_articles.csv đã đọc). content / description chỉ dùng để tính content_hash."""
    columns = ["link", "publication_date", "domain_norm", "category", "title", "description", "content"]
    df = pd.concat([pd.read_parquet(path, columns=columns) for path in corpus], ignore_index=True)
    df["article_id"] = df["link"].map(article_id)
    df["content_hash"] = content_hashes(df)
    df = df.drop(columns=["description", "content"])
    df["publication_date"] = local_time(df["publication_date"])

    ea = read_csv(firm_dir / "equity_news_articles.csv")
    extract = ea[["article_id", "article_type", "is_equity"]].copy()
    extract["article_type"] = empty_to_none(extract["article_type"])
    extract["is_equity"] = extract["is_equity"].map({"True": True, "False": False})
    df = df.merge(extract, on="article_id", how="left")
    df = df.rename(columns={"domain_norm": "domain"})
    df["is_equity"] = df["is_equity"].astype(object).where(df["is_equity"].notna(), None)
    return df, ea


def build_pairs(firm_dir: Path, ea: pd.DataFrame, key_to_company: dict, article_ids: set) -> tuple[pd.DataFrame, dict]:
    """article_company (tham chiếu công ty bằng mã chính) và số liệu kiểm tra."""
    fs = read_csv(firm_dir / "firm_symbols.csv")
    stats = {"firm_rows": len(fs), "unknown_symbols": sorted(set(fs["symbol"]) - key_to_company.keys()),
             "bad_numbers": int(sum((~fs[c].str.fullmatch(r"\d+")).sum() for c in ("mentions", "body_mentions", "first_word"))),
             "bad_matched_by": sorted(set(fs["matched_by"]) - MATCHED_BY),
             "bad_position": sorted(set(fs["position"]) - POSITION_ORDER.keys())}
    subject = {(a, s) for a, symbols in zip(ea["article_id"], ea["subject_symbols"]) if symbols
               for s in symbols.split(",")}
    pair_set = set(zip(fs["article_id"], fs["symbol"]))
    stats["subject_without_row"] = sum(1 for p in subject if p not in pair_set)

    in_corpus = fs["article_id"].isin(article_ids)
    stats["rows_not_in_corpus"] = int((~in_corpus).sum())
    stats["articles_not_in_corpus"] = int(fs.loc[~in_corpus, "article_id"].nunique())
    fs = fs[in_corpus & fs["symbol"].isin(key_to_company.keys())].copy()
    if stats["bad_numbers"] or stats["bad_matched_by"] or stats["bad_position"]:
        return fs, stats

    fs["company_symbol"] = fs["symbol"].map(key_to_company)
    fs["is_subject"] = [(a, s) in subject for a, s in zip(fs["article_id"], fs["symbol"])]
    for column in ("mentions", "body_mentions", "first_word"):
        fs[column] = fs[column].astype(int)
    fs["evidence"] = empty_to_none(fs["evidence"])

    key = ["article_id", "company_symbol"]
    dup = fs.duplicated(key, keep=False)
    stats["merged_rows"] = int(dup.sum())
    if dup.any():
        part = fs[dup].assign(is_copy=fs["matched_by"].eq(SAME_COMPANY_COPY),
                              pos_rank=fs["position"].map(POSITION_ORDER))
        part = part.sort_values(key + ["is_copy", "pos_rank", "mentions"], ascending=[True, True, True, True, False])
        groups = part.groupby(key, sort=False)
        merged = groups[["matched_by", "position"]].first().join(groups.agg(
            mentions=("mentions", "max"), body_mentions=("body_mentions", "max"),
            first_word=("first_word", "min"), is_subject=("is_subject", "any"),
            evidence=("evidence", lambda s: " | ".join(dict.fromkeys(x for x in s if x)) or None))).reset_index()
        fs = pd.concat([fs[~dup], merged], ignore_index=True)
    fs = fs.rename(columns={"mentions": "mention_count"})
    columns = ["article_id", "company_symbol", "matched_by", "evidence", "mention_count", "body_mentions",
               "position", "first_word", "is_subject"]
    return fs[columns].reset_index(drop=True), stats


def build_scores(path: Path, model_version: str, pairs: pd.DataFrame) -> pd.DataFrame:
    """Nhãn cả bài gán cho mọi công ty chủ thể của bài.

    File điểm của model 5 mức có thêm level, prob_neutral_negative, prob_neutral_positive: label = level gộp về 3
    lớp (như file điểm). Model 3 lớp: 3 cột này để trống (NULL), label = xác suất lớn nhất."""
    import pyarrow.parquet as pq

    present = set(pq.read_schema(path).names)
    fine = [c for c in FINE_COLUMNS if c in present]
    if fine and len(fine) != len(FINE_COLUMNS):
        raise SystemExit(f"{path}: có {fine} nhưng thiếu {sorted(set(FINE_COLUMNS) - set(fine))}")
    scores = pd.read_parquet(path, columns=["link", "prob_negative", "prob_neutral", "prob_positive", *fine])
    scores["article_id"] = scores["link"].map(article_id)
    if fine:
        bad = set(scores["level"].dropna()) - set(LEVEL_TO_LABEL)
        if bad or scores["level"].isna().any():
            raise SystemExit(f"{path}: cột level có giá trị lạ / trống: {sorted(bad)[:5]}")
        scores["label"] = scores["level"].map(LEVEL_TO_LABEL)
    else:
        probs = scores[["prob_negative", "prob_neutral", "prob_positive"]].to_numpy()
        scores["label"] = [LABELS[i] for i in probs.argmax(axis=1)]
        for column in FINE_COLUMNS:
            scores[column] = None
    subject = pairs.loc[pairs["is_subject"], ["article_id", "company_symbol"]]
    out = subject.merge(scores.drop(columns="link"), on="article_id")
    out["model_version"] = model_version
    return out[STAGE_COLUMNS["stg_scores"]]


# ---------------------------------------------------------------- kiểm tra

def check(data: dict, extract_stats: dict, ea: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(lỗi chặn nạp, lệch giữa firm_extract và kho)."""
    errors, mismatch = [], []
    articles, pairs = data["articles"], data["article_company"]
    companies, symbols = data["companies"], data["company_symbols"]

    if articles["article_id"].duplicated().any() or articles["link"].duplicated().any():
        errors.append("kho có link / article_id trùng")
    if articles["title"].isna().any():
        errors.append(f"{int(articles['title'].isna().sum())} bài không có tiêu đề")
    bad_type = set(articles["article_type"].dropna()) - ARTICLE_TYPES
    if bad_type:
        errors.append(f"article_type lạ: {sorted(bad_type)}")
    for name in ("unknown_symbols", "bad_matched_by", "bad_position"):
        if extract_stats[name]:
            errors.append(f"firm_symbols.csv, {name}: {extract_stats[name][:10]}")
    if extract_stats["bad_numbers"]:
        errors.append(f"firm_symbols.csv: {extract_stats['bad_numbers']} ô số không hợp lệ")
    if companies["symbol"].duplicated().any():
        errors.append("vn_stock_symbols.csv có mã trùng")
    if data["subsidiary_names"]["name"].duplicated().any():
        errors.append("subsidiary_names.csv có tên trùng")
    if data["subsidiary_names"]["parent_symbol"].isna().any():
        errors.append("subsidiary_names.csv có công ty mẹ không có trong vn_stock_symbols.csv")
    for symbol, group in symbols.groupby("symbol"):
        spans = sorted((g.valid_from or date.min, g.valid_to or date.max) for g in group.itertuples())
        if any(prev[1] >= nxt[0] for prev, nxt in zip(spans, spans[1:])):
            errors.append(f"mã {symbol} có 2 khoảng hiệu lực chồng nhau")

    if extract_stats["rows_not_in_corpus"]:
        mismatch.append(f"{extract_stats['articles_not_in_corpus']:,} bài đã gắn mã không còn trong kho "
                        f"({extract_stats['rows_not_in_corpus']:,} dòng firm_symbols bị bỏ)")
    no_extract = int(articles["article_type"].isna().sum())
    if no_extract:
        by_domain = articles.loc[articles["article_type"].isna(), "domain"].value_counts().to_dict()
        mismatch.append(f"{no_extract:,} bài trong kho chưa được Firm_extractor xử lý {by_domain}")
    ea_missing = int((~ea["article_id"].isin(set(articles["article_id"]))).sum())
    if ea_missing:
        mismatch.append(f"{ea_missing:,} dòng equity_news_articles.csv không có trong kho")
    return errors, mismatch


def report(data: dict, extract_stats: dict, errors: list, mismatch: list) -> None:
    print("\nSố dòng sẽ nạp:")
    for name in ("companies", "company_symbols", "company_names", "subsidiary_names", "articles",
                 "article_company", "sentiment_predictions"):
        print(f"  {name:<22} {len(data[name]):>9,}")
    pairs = data["article_company"]
    if len(pairs) and "is_subject" in pairs:
        print(f"  (cặp chủ thể: {int(pairs['is_subject'].sum()):,}; dòng gộp do cùng công ty: "
              f"{extract_stats.get('merged_rows', 0):,})")
    articles = data["articles"]
    print(f"  bài theo nguồn: {articles['domain'].value_counts().to_dict()}")
    print(f"  ngày đăng: {articles['publication_date'].min()} → {articles['publication_date'].max()}")
    if mismatch:
        print("\nfirm_extract lệch với kho (Firm_extractor chưa chạy lại trên kho này?):")
        for line in mismatch:
            print("  -", line)
    if errors:
        print("\nLỖI, không nạp:")
        for line in errors:
            print("  -", line)


# ---------------------------------------------------------------- ghi lên database

STAGING = """
CREATE TEMP TABLE stg_sources (domain text, display_name text) ON COMMIT DROP;
CREATE TEMP TABLE stg_companies (symbol text, organ_name text, short_name text, status text, search_text text) ON COMMIT DROP;
CREATE TEMP TABLE stg_company_symbols (company_symbol text, symbol text, exchange text, valid_from date, valid_to date) ON COMMIT DROP;
CREATE TEMP TABLE stg_company_names (company_symbol text, name text, name_type text, valid_from date, valid_to date,
  basis text, source_url text, confidence text, note text) ON COMMIT DROP;
CREATE TEMP TABLE stg_subsidiary_names (name text, parent_symbol text, note text) ON COMMIT DROP;
CREATE TEMP TABLE stg_articles (article_id text, link text, domain text, category text, title text,
  publication_date timestamptz, content_hash text, article_type text, is_equity boolean) ON COMMIT DROP;
CREATE TEMP TABLE stg_pairs (article_id text, company_symbol text, matched_by text, evidence text, mention_count integer,
  body_mentions integer, position text, first_word integer, is_subject boolean) ON COMMIT DROP;
CREATE TEMP TABLE stg_scores (article_id text, company_symbol text, model_version text, label text,
  prob_negative real, prob_neutral real, prob_positive real, level text, prob_neutral_negative real,
  prob_neutral_positive real) ON COMMIT DROP;
"""

STAGE_COLUMNS = {
    "stg_sources": ["domain", "display_name"],
    "stg_companies": ["symbol", "organ_name", "short_name", "status", "search_text"],
    "stg_company_symbols": ["company_symbol", "symbol", "exchange", "valid_from", "valid_to"],
    "stg_company_names": ["company_symbol", "name", "name_type", "valid_from", "valid_to", "basis", "source_url",
                          "confidence", "note"],
    "stg_subsidiary_names": ["name", "parent_symbol", "note"],
    "stg_articles": ["article_id", "link", "domain", "category", "title",
                     "publication_date", "content_hash", "article_type", "is_equity"],
    "stg_pairs": ["article_id", "company_symbol", "matched_by", "evidence", "mention_count", "body_mentions",
                  "position", "first_word", "is_subject"],
    "stg_scores": ["article_id", "company_symbol", "model_version", "label", "prob_negative", "prob_neutral",
                   "prob_positive", "level", "prob_neutral_negative", "prob_neutral_positive"],
}


def copy_frame(cur, table: str, df: pd.DataFrame, chunk: int = 50_000) -> None:
    columns = STAGE_COLUMNS[table]
    with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN (FORMAT csv, NULL '\\N')") as copy:
        for start in range(0, len(df), chunk):
            text = df.iloc[start:start + chunk][columns].to_csv(index=False, header=False, na_rep="\\N")
            copy.write(text.encode("utf-8"))


def scalar(cur, sql: str, params=None):
    return cur.execute(sql, params).fetchone()[0]


def write(conn, data: dict, args, input_path: str) -> dict:
    """Mọi thay đổi trong 1 giao dịch; trả số dòng thêm / sửa / xoá."""
    cur = conn.cursor()
    cur.execute("SET timezone TO 'Asia/Ho_Chi_Minh'")
    if args.apply_schema:
        cur.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
        print("Đã chạy db/schema.sql")
    note = "rollback test" if args.rollback else (args.note or ("delta" if args.delta else None))
    run_id = scalar(cur, "INSERT INTO pipeline_runs (kind, input_path, note) VALUES ('load', %s, %s) RETURNING run_id",
                    (input_path, note))
    cur.execute(STAGING)

    symbols = data["company_symbols"].copy()
    symbols["valid_from"] = symbols["valid_from"].map(lambda d: d.isoformat() if d else "-infinity")
    sources = pd.DataFrame({"domain": sorted(data["articles"]["domain"].unique())})
    sources["display_name"] = sources["domain"].map(SOURCE_NAMES).fillna(sources["domain"])
    for table, df in (("stg_sources", sources), ("stg_companies", data["companies"]),
                      ("stg_company_symbols", symbols), ("stg_company_names", data["company_names"]),
                      ("stg_subsidiary_names", data["subsidiary_names"]), ("stg_articles", data["articles"]),
                      ("stg_pairs", data["article_company"]), ("stg_scores", data["sentiment_predictions"])):
        started = time.time()
        copy_frame(cur, table, df)
        print(f"  gửi {table:<22} {len(df):>9,} dòng  ({time.time() - started:.1f}s)")
    cur.execute("ANALYZE stg_articles; ANALYZE stg_pairs")

    n = {}
    cur.execute("""INSERT INTO sources (domain, display_name) SELECT domain, display_name FROM stg_sources
                   ON CONFLICT (domain) DO NOTHING""")
    cur.execute("""INSERT INTO companies (symbol, organ_name, short_name, status, search_text)
                   SELECT symbol, organ_name, short_name, status, search_text FROM stg_companies
                   ON CONFLICT (symbol) DO UPDATE SET organ_name = EXCLUDED.organ_name, short_name = EXCLUDED.short_name,
                     status = EXCLUDED.status, search_text = EXCLUDED.search_text
                   WHERE (companies.organ_name, companies.short_name, companies.status, companies.search_text)
                     IS DISTINCT FROM (EXCLUDED.organ_name, EXCLUDED.short_name, EXCLUDED.status, EXCLUDED.search_text)""")
    n["companies_changed"] = cur.rowcount
    n["companies_stale"] = scalar(cur, """SELECT count(*) FROM companies c
                                          WHERE NOT EXISTS (SELECT 1 FROM stg_companies s WHERE s.symbol = c.symbol)""")
    # 3 bảng tên / mã không có bảng nào trỏ tới: xoá hết rồi nạp lại.
    cur.execute("DELETE FROM company_symbols")
    cur.execute("""INSERT INTO company_symbols (company_id, symbol, exchange, valid_from, valid_to)
                   SELECT c.company_id, s.symbol, s.exchange, s.valid_from, s.valid_to
                   FROM stg_company_symbols s JOIN companies c ON c.symbol = s.company_symbol""")
    cur.execute("DELETE FROM company_names")
    cur.execute("""INSERT INTO company_names (company_id, name, name_type, valid_from, valid_to, basis, source_url,
                     confidence, note)
                   SELECT c.company_id, s.name, s.name_type, s.valid_from, s.valid_to, s.basis, s.source_url,
                     s.confidence, s.note
                   FROM stg_company_names s JOIN companies c ON c.symbol = s.company_symbol""")
    cur.execute("DELETE FROM subsidiary_names")
    cur.execute("""INSERT INTO subsidiary_names (name, parent_company_id, note)
                   SELECT s.name, c.company_id, s.note FROM stg_subsidiary_names s
                   JOIN companies c ON c.symbol = s.parent_symbol""")

    scores_before = scalar(cur, "SELECT count(*) FROM sentiment_predictions")
    if args.delta:
        n["articles_deleted"] = 0  # kho chỉ gồm bài mới / đổi: không xoá bài nào
    else:
        existing = scalar(cur, "SELECT count(*) FROM articles")
        to_delete = scalar(cur, """SELECT count(*) FROM articles a
                                   WHERE NOT EXISTS (SELECT 1 FROM stg_articles s WHERE s.article_id = a.article_id)""")
        if existing and to_delete > args.max_delete_share * existing and not args.force_delete:
            raise SystemExit(f"Sẽ xoá {to_delete:,} / {existing:,} bài (> {args.max_delete_share:.0%}). "
                             "Kiểm tra lại đường dẫn kho, hoặc chạy lại với --force-delete.")
        cur.execute("""DELETE FROM articles a
                       WHERE NOT EXISTS (SELECT 1 FROM stg_articles s WHERE s.article_id = a.article_id)""")
        n["articles_deleted"] = cur.rowcount
    # --delta: chỉ đụng cặp / điểm của các bài trong lần nạp
    only_staged = " AND {alias}.article_id IN (SELECT article_id FROM stg_articles)" if args.delta else ""
    cur.execute("""UPDATE articles a SET link = s.link, source_id = src.source_id, category = s.category,
                     title = s.title, publication_date = s.publication_date, content_hash = s.content_hash,
                     article_type = s.article_type, is_equity = s.is_equity
                   FROM stg_articles s JOIN sources src ON src.domain = s.domain
                   WHERE a.article_id = s.article_id
                     AND (a.link, a.source_id, a.category, a.title,
                          a.publication_date, a.content_hash, a.article_type, a.is_equity)
                     IS DISTINCT FROM (s.link, src.source_id, s.category, s.title,
                          s.publication_date, s.content_hash, s.article_type, s.is_equity)""")
    n["articles_updated"] = cur.rowcount
    cur.execute("""INSERT INTO articles (article_id, link, source_id, category, title,
                     publication_date, first_run_id, content_hash, article_type, is_equity)
                   SELECT s.article_id, s.link, src.source_id, s.category, s.title,
                     s.publication_date, %s, s.content_hash,
                     s.article_type, s.is_equity
                   FROM stg_articles s JOIN sources src ON src.domain = s.domain
                   WHERE NOT EXISTS (SELECT 1 FROM articles a WHERE a.article_id = s.article_id)""", (run_id,))
    n["articles_new"] = cur.rowcount

    cur.execute("""CREATE TEMP TABLE stg_pairs_r ON COMMIT DROP AS
                   SELECT p.*, c.company_id FROM stg_pairs p JOIN companies c ON c.symbol = p.company_symbol""")
    cur.execute("ANALYZE stg_pairs_r")
    cur.execute("""DELETE FROM article_company ac WHERE NOT EXISTS (
                     SELECT 1 FROM stg_pairs_r s WHERE s.article_id = ac.article_id AND s.company_id = ac.company_id)"""
                + only_staged.format(alias="ac"))
    n["pairs_deleted"] = cur.rowcount
    n["pairs_new"] = scalar(cur, """SELECT count(*) FROM stg_pairs_r s WHERE NOT EXISTS (
                                      SELECT 1 FROM article_company ac
                                      WHERE ac.article_id = s.article_id AND ac.company_id = s.company_id)""")
    cur.execute("""INSERT INTO article_company (article_id, company_id, matched_by, evidence, mention_count,
                     body_mentions, position, first_word, is_subject)
                   SELECT article_id, company_id, matched_by, evidence, mention_count, body_mentions, position,
                     first_word, is_subject FROM stg_pairs_r
                   ON CONFLICT (article_id, company_id) DO UPDATE SET matched_by = EXCLUDED.matched_by,
                     evidence = EXCLUDED.evidence, mention_count = EXCLUDED.mention_count,
                     body_mentions = EXCLUDED.body_mentions, position = EXCLUDED.position,
                     first_word = EXCLUDED.first_word, is_subject = EXCLUDED.is_subject
                   WHERE (article_company.matched_by, article_company.evidence, article_company.mention_count,
                          article_company.body_mentions, article_company.position, article_company.first_word,
                          article_company.is_subject)
                     IS DISTINCT FROM (EXCLUDED.matched_by, EXCLUDED.evidence, EXCLUDED.mention_count,
                          EXCLUDED.body_mentions, EXCLUDED.position, EXCLUDED.first_word, EXCLUDED.is_subject)""")
    n["pairs_updated"] = cur.rowcount - n["pairs_new"]

    # Điểm. Bài / cặp bị xoá ở trên thì điểm của chúng đã đi theo FK CASCADE.
    cur.execute("""CREATE TEMP TABLE stg_scores_r ON COMMIT DROP AS
                   SELECT s.*, c.company_id FROM stg_scores s JOIN companies c ON c.symbol = s.company_symbol""")
    cur.execute("ANALYZE stg_scores_r")
    if args.scores:
        # File điểm là bản đầy đủ của model này: dòng của model không còn trong file thì xoá.
        stale = """FROM sentiment_predictions sp WHERE sp.model_version = %s AND NOT EXISTS (
                     SELECT 1 FROM stg_scores_r s WHERE s.article_id = sp.article_id AND s.company_id = sp.company_id
                       AND s.model_version = sp.model_version)""" + only_staged.format(alias="sp")
        model_rows = scalar(cur, "SELECT count(*) FROM sentiment_predictions WHERE model_version = %s",
                            (args.model_version,))
        to_delete = scalar(cur, "SELECT count(*) " + stale, (args.model_version,))
        # --delta: chỉ xoá điểm của chính các bài trong lần nạp, không cần ngưỡng
        if not args.delta and model_rows and to_delete > args.max_delete_share * model_rows and not args.force_delete:
            raise SystemExit(f"Sẽ xoá {to_delete:,} / {model_rows:,} điểm của {args.model_version} "
                             f"(> {args.max_delete_share:.0%}). Kiểm tra lại file điểm, hoặc chạy lại với --force-delete.")
        cur.execute("DELETE " + stale, (args.model_version,))
    n["scored_new"] = scalar(cur, """SELECT count(*) FROM stg_scores_r s WHERE NOT EXISTS (
                                       SELECT 1 FROM sentiment_predictions sp WHERE sp.article_id = s.article_id
                                         AND sp.company_id = s.company_id AND sp.model_version = s.model_version)""")
    cur.execute("""INSERT INTO sentiment_predictions (article_id, company_id, model_version, label, prob_negative,
                     prob_neutral, prob_positive, level, prob_neutral_negative, prob_neutral_positive)
                   SELECT article_id, company_id, model_version, label::sentiment_label, prob_negative,
                     prob_neutral, prob_positive, level::sentiment_level, prob_neutral_negative,
                     prob_neutral_positive FROM stg_scores_r
                   ON CONFLICT (article_id, company_id, model_version) DO UPDATE SET label = EXCLUDED.label,
                     prob_negative = EXCLUDED.prob_negative, prob_neutral = EXCLUDED.prob_neutral,
                     prob_positive = EXCLUDED.prob_positive, level = EXCLUDED.level,
                     prob_neutral_negative = EXCLUDED.prob_neutral_negative,
                     prob_neutral_positive = EXCLUDED.prob_neutral_positive, scored_at = now()
                   WHERE (sentiment_predictions.label, sentiment_predictions.prob_negative,
                          sentiment_predictions.prob_neutral, sentiment_predictions.prob_positive,
                          sentiment_predictions.level, sentiment_predictions.prob_neutral_negative,
                          sentiment_predictions.prob_neutral_positive)
                     IS DISTINCT FROM (EXCLUDED.label, EXCLUDED.prob_negative, EXCLUDED.prob_neutral,
                          EXCLUDED.prob_positive, EXCLUDED.level, EXCLUDED.prob_neutral_negative,
                          EXCLUDED.prob_neutral_positive)""")
    n["scored_updated"] = cur.rowcount - n["scored_new"]
    # Gồm cả điểm đi theo bài / cặp bị xoá (CASCADE), mọi model.
    n["scored_deleted"] = (scores_before + n["scored_new"]
                           - scalar(cur, "SELECT count(*) FROM sentiment_predictions"))

    cur.execute("""INSERT INTO app_settings (key, value)
                   SELECT 'data_through', max(publication_date)::date::text FROM articles
                   UNION ALL SELECT 'last_load_run', %s::text
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()""", (run_id,))
    # clock_timestamp(): now() là giờ bắt đầu giao dịch, nên finished_at - started_at luôn bằng 0
    cur.execute("""UPDATE pipeline_runs SET status = 'success', finished_at = clock_timestamp(), n_new_articles = %s,
                     n_updated = %s, n_deleted = %s, n_scored = %s WHERE run_id = %s""",
                (n["articles_new"], n["articles_updated"], n["articles_deleted"],
                 n["scored_new"] + n["scored_updated"], run_id))

    counts = {t: scalar(cur, f"SELECT count(*) FROM {t}") for t in (
        "companies", "company_symbols", "company_names", "subsidiary_names", "articles", "article_company",
        "sentiment_predictions")}
    counts["subject_pairs"] = scalar(cur, "SELECT count(*) FROM article_company WHERE is_subject")
    n["run_id"] = run_id
    return {"changes": n, "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, nargs="+", default=[DEFAULT_CORPUS],
                        help="thư mục kho sạch (đủ 4 file <trang>_clean.parquet) hoặc từng file parquet")
    parser.add_argument("--firm-dir", type=Path, default=DEFAULT_FIRM_DIR, help="thư mục đầu ra Firm_extractor")
    parser.add_argument("--lookup-dir", type=Path, default=DATA_DIR, help="thư mục vn_stock_symbols.csv...")
    parser.add_argument("--scores", type=Path, help="file điểm sentiment (parquet, theo link)")
    parser.add_argument("--model-version", default="E3-article")
    parser.add_argument("--dry-run", action="store_true", help="chỉ đọc + kiểm tra, không kết nối database")
    parser.add_argument("--apply-schema", action="store_true", help="chạy db/schema.sql trước khi nạp")
    parser.add_argument("--allow-mismatch", action="store_true",
                        help="firm_extract lệch với kho vẫn nạp: bỏ cặp của bài không còn trong kho")
    parser.add_argument("--max-delete-share", type=float, default=0.10)
    parser.add_argument("--force-delete", action="store_true")
    parser.add_argument("--url-env", default="DATABASE_URL_DIRECT", help="tên biến chứa chuỗi kết nối")
    parser.add_argument("--rollback", action="store_true", help="chạy hết rồi huỷ giao dịch (để thử)")
    parser.add_argument("--delta", action="store_true",
                        help="kho / firm_extract / điểm chỉ gồm bài mới hoặc đổi: không xoá bài khác (nút Cập nhật trên mạng)")
    parser.add_argument("--note", help="ghi vào pipeline_runs.note (vd run_key của lần Cập nhật)")
    args = parser.parse_args()

    started = time.time()
    corpus = corpus_files(args.corpus, need_all=not args.delta)
    input_path = ", ".join(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for path in corpus)
    print(f"Đọc kho: {input_path}")
    articles, ea = build_articles(corpus, args.firm_dir)
    lookup = build_companies(args.lookup_dir)
    pairs, extract_stats = build_pairs(args.firm_dir, ea, lookup["key_to_company"], set(articles["article_id"]))
    scores = (build_scores(args.scores, args.model_version, pairs) if args.scores
              else pd.DataFrame(columns=STAGE_COLUMNS["stg_scores"]))
    data = {**{k: v for k, v in lookup.items() if k != "key_to_company"},
            "articles": articles, "article_company": pairs, "sentiment_predictions": scores}
    errors, mismatch = check(data, extract_stats, ea)
    report(data, extract_stats, errors, mismatch)
    print(f"\nĐọc + kiểm tra: {time.time() - started:.0f}s")
    if errors:
        sys.exit(1)
    if mismatch and not args.allow_mismatch:
        print("\nDừng: firm_extract lệch với kho. Chạy lại Firm_extractor trên kho này, "
              "hoặc thêm --allow-mismatch để nạp phần khớp.")
        if not args.dry_run:
            sys.exit(1)
    if args.dry_run:
        return

    import psycopg
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    url = os.environ.get(args.url_env)
    if not url:
        sys.exit(f"Thiếu biến {args.url_env} (đặt trong .env)")
    with psycopg.connect(url, connect_timeout=30) as conn:
        try:
            result = write(conn, data, args, input_path)
        except BaseException as exc:
            conn.rollback()
            if not args.rollback and not isinstance(exc, KeyboardInterrupt):
                with conn.cursor() as cur:
                    if scalar(cur, "SELECT to_regclass('pipeline_runs') IS NOT NULL"):
                        cur.execute("""INSERT INTO pipeline_runs (kind, status, finished_at, input_path, error)
                                       VALUES ('load', 'failed', now(), %s, %s)""", (input_path, str(exc)[:2000]))
                conn.commit()
            raise
        if args.rollback:
            conn.rollback()
            print("\n--rollback: đã huỷ giao dịch, database không đổi.")
        else:
            conn.commit()
    print("\nThay đổi:", result["changes"])
    print("Số dòng trên database:", result["counts"])
    print(f"Tổng thời gian: {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
