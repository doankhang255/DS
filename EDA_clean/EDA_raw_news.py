"""Khâu dữ liệu thô: đọc bộ dữ liệu crawl của từng trang, ghép thành 1 bảng thô, in số liệu EDA.

    python EDA_clean/EDA_raw_news.py      # ghép 4 nguồn -> data_news/raw_news.parquet

Bảng thô có 7 cột RAW_NEWS_COLUMNS, chưa qua bước làm sạch nào (lọc năm, lọc sapo, làm sạch content
đều nằm ở EDA_clean/clean_content.py). Riêng stockbiz / baodautu chỉ còn bản crawler đã đưa về format
kho và chạy 5 bước của clean_content.py lúc xuất, không còn bản thô.

Các hàm tiện ích bên dưới: normalize_text_columns và count_words_in_text được code crawler và
EDA_clean/clean_content.py import, nên giữ tên và cách gọi.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
from typing import Iterable
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_NEWS_DIR = PROJECT_ROOT / "data_news"
CRAWLER_DATA_DIR = PROJECT_ROOT / "Crawler" / "data"
RAW_NEWS_PATH = DATA_NEWS_DIR / "raw_news.parquet"
RAW_NEWS_COLUMNS = ["link", "publication_date", "domain_norm", "category", "title", "description", "content"]
VIETSTOCK_PATH = CRAWLER_DATA_DIR / "vietstock" / "vietstock_news.parquet"
STOCKBIZ_PATH = CRAWLER_DATA_DIR / "stockbiz_news.parquet"
# Crawl bù stockbiz (bài chưa có trong STOCKBIZ_PATH), bản thô dạng jsonl; chưa có thì bỏ qua
STOCKBIZ_BACKFILL_PATH = CRAWLER_DATA_DIR / "stockbiz_backfill" / "stockbiz_articles.jsonl"
BAODAUTU_PATH = CRAWLER_DATA_DIR / "baodautu_news.parquet"
# Crawler dantri ghi nối từng bài vào jsonl (bản thô đầy đủ nhất, kể cả khi đang crawl)
DANTRI_PATH = CRAWLER_DATA_DIR / "dantri_articles.jsonl"

TEXT_COLUMNS = [
    "link",
    "domain",
    "category",
    "title",
    "description",
    "keywords",
    "author",
]
NULL_LIKE_VALUES = {"", "0", "null", "nan", "none"}


def load_input_data(path: str | Path) -> pd.DataFrame:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Input file not found: {source_path}")
    elif source_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(source_path)
    else:
        raise ValueError("INPUT_PATH must point to a .parquet file.")
    return df


def normalize_text_columns(df: pd.DataFrame, text_columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for column in text_columns:
        out[column] = out[column].astype("string")
        out[column] = out[column].str.replace(r"[\x00-\x1F\x7F-\x9F]", " ", regex=True)
        out[column] = out[column].str.replace(r"\s+", " ", regex=True).str.strip()
    return out


def build_missing_records(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for column in df.columns:
        series = df[column]
        if column == "description":
            missing_mask = series.apply(count_words_in_text).eq(0)
        elif pd.api.types.is_string_dtype(series) or str(series.dtype) in {"object", "string"}:
            text_series = series.astype("string").str.strip()
            missing_value_mask = text_series.isna()
            null_like_mask = text_series.fillna("").str.lower().isin(NULL_LIKE_VALUES)
            missing_mask = missing_value_mask | null_like_mask

            if column == "publication_date":
                publication_date_text = text_series.fillna("")
                publication_date_text = publication_date_text.str.replace(r"\s*\(GMT[+-]\d+\)\s*$", "", regex=True)
                publication_date_digits = publication_date_text.str.replace(r"\D", "", regex=True)
                zero_publication_date_mask = (
                    publication_date_digits.ne("")
                    & publication_date_digits.str.fullmatch(r"0+", na=False)
                )
                missing_mask = missing_mask | zero_publication_date_mask
        else:
            missing_mask = series.isna()

        records.append(
            {
                "column": column,
                "number_of_missing_rows": int(missing_mask.sum()),
            }
        )
    missing_records = pd.DataFrame(records)
    return missing_records


def parse_publication_date_series(series: pd.Series) -> pd.Series:
    text_series = series.astype("string").str.strip()
    text_series = text_series.str.replace(r"\s*\(GMT[+-]\d+\)\s*$", "", regex=True)
    text_series = text_series.str.replace(r"([+-]\d{2}:?\d{2}|Z)$", "", regex=True)
    text_series = text_series.mask(text_series.str.lower().isin(NULL_LIKE_VALUES))
    text_series = text_series.mask(text_series.eq("0000-00-00 00:00:00"))
    # Ngày gốc dạng năm-tháng-ngày ("2010-08-02 14:57:00.0"): đọc theo ISO trước. Không dùng
    # dayfirst=True cho chuỗi ISO - pandas sẽ đọc 2010-08-02 thành ngày 8 tháng 2 (lỗi đảo
    # ngày/tháng với mọi ngày <= 12, đã sửa 2026-10-20). Chỉ chuỗi không phải ISO mới đọc ngày trước.
    parsed_publication_date = pd.to_datetime(text_series, errors="coerce", format="ISO8601")
    rest = parsed_publication_date.isna() & text_series.notna()
    if rest.any():
        parsed_publication_date[rest] = pd.to_datetime(
            text_series[rest],
            errors="coerce",
            format="mixed",
            dayfirst=True,
        )
    return parsed_publication_date


def count_words_in_text(raw: object) -> int:
    if pd.isna(raw):
        return 0

    text = str(raw).strip()
    text = re.sub(r"[\x00-\x1F\x7F-\x9F]", " ", text) 

    if text == "" or text.lower() in NULL_LIKE_VALUES:
        return 0

    normalized_text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    tokens = normalized_text.split()
    word_tokens = [
        token
        for token in tokens
        if token.lower() not in NULL_LIKE_VALUES
        and re.search(r"[^\W\d_]", token, flags=re.UNICODE)
    ]
    return len(word_tokens)


def add_description_word_count(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["description_word_count"] = out["description"].apply(count_words_in_text)
    return out


def calculate_description_word_count_percentiles(df: pd.DataFrame) -> dict[str, float]:
    series = df["description_word_count"].dropna()
    if series.empty:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p5": 0.0}

    return {
        "p50": round(float(series.quantile(0.50)), 2),
        "p90": round(float(series.quantile(0.90)), 2),
        "p99": round(float(series.quantile(0.99)), 2),
        "p5": round(float(series.quantile(0.05)), 2)
    }


def split_missing_description_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = add_description_word_count(df)
    has_description_mask = out["description_word_count"].gt(0)
    has_description_df = out.loc[has_description_mask].copy().reset_index(drop=True)
    missing_description_df = out.loc[~has_description_mask].copy().reset_index(drop=True)
    return has_description_df, missing_description_df


def build_duplicate_link_date_rows(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.loc[df.duplicated(subset=["link", "publication_date"], keep=False)]
        .sort_values(["link", "publication_date"], kind="mergesort")
        .reset_index(drop=True)
    )


def build_year_record_counts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out["publication_date"] = parse_publication_date_series(out["publication_date"])
    out["year_from_publication_date"] = out["publication_date"].dt.year.astype("Int64")
    out["analysis_year"] = out["year_from_publication_date"].where(
        out["year_from_publication_date"].notna(),
        out["year"],
    )
    year_record_counts = (
        out.loc[out["analysis_year"].notna()]
        .groupby("analysis_year", dropna=False)
        .size()
        .reset_index(name="number_of_records")
        .rename(columns={"analysis_year": "year"})
        .sort_values("year", kind="mergesort")
        .reset_index(drop=True)
    )
    return year_record_counts


def build_year_before_2010_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out["publication_date"] = parse_publication_date_series(out["publication_date"])
    out["year_from_publication_date"] = out["publication_date"].dt.year.astype("Int64")
    analysis_year = out["year_from_publication_date"].where(
        out["year_from_publication_date"].notna(),
        out["year"],
    )
    valid_analysis_year_mask = analysis_year.notna() & analysis_year.ge(1901)
    year_before_2010_rows = out.loc[valid_analysis_year_mask & analysis_year.lt(2010)].copy()
    return year_before_2010_rows


def build_unique_value_counts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    series = df[column]
    if pd.api.types.is_string_dtype(series) or str(series.dtype) in {"object", "string"}:
        text_series = series.astype("string").str.strip()
        valid_mask = ~(text_series.isna() | text_series.fillna("").str.lower().isin(NULL_LIKE_VALUES))
        value_series = text_series.loc[valid_mask]
    else:
        valid_mask = series.notna()
        value_series = series.loc[valid_mask]

    summary = (
        value_series
        .astype("string")
        .value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="row_count")
        .sort_values(["row_count", column], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    return summary


def build_unique_domains(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["domain"] = out["domain"].astype("string").str.strip().str.lower()
    unique_domains = build_unique_value_counts(out, "domain")[["domain"]].copy()
    return unique_domains


def build_unique_categories(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["category"] = out["category"].astype("string").str.strip().str.lower()
    unique_categories = build_unique_value_counts(out, "category")[["category"]].copy()
    return unique_categories


def build_domain_record_counts(df: pd.DataFrame) -> pd.DataFrame:
    domain_series = df["domain"].astype("string").str.strip().str.lower()
    valid_domain_mask = ~(domain_series.isna() | domain_series.fillna("").isin(NULL_LIKE_VALUES))
    domain_record_counts = (
        domain_series.loc[valid_domain_mask]
        .value_counts(dropna=False)
        .rename_axis("domain")
        .reset_index(name="number_of_records")
        .sort_values(["number_of_records", "domain"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    return domain_record_counts


# ---------------------------------------------------------------------------
# Đọc bộ dữ liệu crawl của từng trang -> bảng thô 7 cột
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> pd.DataFrame:
    """Đọc file jsonl của crawler (chỉ đọc). Crawler có thể đang ghi nối: dòng cuối ghi dở thì bỏ qua."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows)


def to_raw_news(df: pd.DataFrame, domain: str) -> pd.DataFrame:
    """Đưa bảng của 1 trang về RAW_NEWS_COLUMNS: giữ nguyên chữ, chỉ đặt domain_norm và đọc ngày đăng."""
    out = pd.DataFrame(index=df.index)
    for column in RAW_NEWS_COLUMNS:
        out[column] = df[column] if column in df.columns else pd.NA
    out["domain_norm"] = domain
    if not pd.api.types.is_datetime64_any_dtype(out["publication_date"]):
        out["publication_date"] = parse_publication_date_series(out["publication_date"])
    out["publication_date"] = out["publication_date"].astype("datetime64[us]")
    for column in RAW_NEWS_COLUMNS:
        if column != "publication_date":
            out[column] = out[column].astype("string")
    return out.reset_index(drop=True)


def load_vietstock(path: Path = VIETSTOCK_PATH) -> pd.DataFrame:
    """Bản thô của crawler vietstock (13 cột); bỏ article_id (mã số của vietstock), author, source..."""
    return to_raw_news(pd.read_parquet(path), "vietstock.vn")


def load_stockbiz(path: Path = STOCKBIZ_PATH, backfill_path: Path = STOCKBIZ_BACKFILL_PATH) -> pd.DataFrame:
    """File đã xuất (đã qua 5 bước làm sạch) + phần crawl bù (thô); trùng link giữ bản trong file đã xuất."""
    frames = [to_raw_news(pd.read_parquet(path), "stockbiz.vn")]
    if backfill_path.exists():
        frames.append(to_raw_news(read_jsonl(backfill_path), "stockbiz.vn"))
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["link"], keep="first")


def load_baodautu(path: Path = BAODAUTU_PATH) -> pd.DataFrame:
    return to_raw_news(pd.read_parquet(path), "baodautu.vn")


def load_dantri(path: Path = DANTRI_PATH) -> pd.DataFrame:
    return to_raw_news(read_jsonl(path), "dantri.com.vn").drop_duplicates(subset=["link"], keep="first")


# Thứ tự cũng là thứ tự ưu tiên khi trùng link giữa 2 trang
LOADERS = (
    ("vietstock.vn", load_vietstock),
    ("stockbiz.vn", load_stockbiz),
    ("baodautu.vn", load_baodautu),
    ("dantri.com.vn", load_dantri),
)


def build_raw_store() -> pd.DataFrame:
    """Ghép bộ dữ liệu thô của các trang, bỏ trùng link (giữ bản của trang đứng trước trong LOADERS)."""
    frames = []
    for domain, loader in LOADERS:
        frame = loader()
        print(f"Doc {domain}: {len(frame)} bai")
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    duplicated = raw["link"].duplicated(keep="first")
    print("Trung link giua cac trang:", int(duplicated.sum()))
    return raw.loc[~duplicated, RAW_NEWS_COLUMNS].reset_index(drop=True)


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Ghi ra file tạm rồi đổi tên: bị ngắt giữa chừng không để lại file hỏng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def print_raw_summary(raw: pd.DataFrame) -> None:
    year = raw["publication_date"].dt.year.astype("Int64")
    print("\nSo bai theo trang x nam:")
    print(pd.crosstab(year, raw["domain_norm"], margins=True, margins_name="Tong").to_string())
    print("\nSo bai thieu (rong / null) theo cot x trang:")
    empty = raw[["title", "description", "content"]].apply(lambda s: s.fillna("").str.strip().eq(""))
    empty["publication_date"] = raw["publication_date"].isna()
    print(empty.groupby(raw["domain_norm"]).sum().to_string())


def main() -> None:
    raw = build_raw_store()
    write_parquet_atomic(raw, RAW_NEWS_PATH)
    print(f"Bang tho: {len(raw)} bai -> {RAW_NEWS_PATH}")
    print_raw_summary(raw)


if __name__ == "__main__":
    main()
