from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
import unicodedata
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_NEWS_DIR = PROJECT_ROOT / "data_news"
INPUT_PATH = DATA_NEWS_DIR / "equity_news.parquet"
OUTPUT_PATH = DATA_NEWS_DIR / "equity_news_clean_content.parquet"

CONTENT_REMOVE_PHRASES = ("Khóa học online - Phân tích Ngành",)
CONTENT_KEEP_START = ("DIC Corp hoàn tất mua thêm để nâng sở hữu công ty con DIC Hospitality lên 99,36% vốn")
CONTENT_KEEP_END = ("Chủ tịch Nam Việt đăng ký thoái toàn bộ 900.000 cổ phiếu -")
RELATED_CONTENT_MARKER = (
    "Có thể bạn quan tâm",
    "Xem đáp án tại đây",
    "Xem thêm tại đây",
)
# Câu mẫu của trang, không phải nội dung bài: thông báo bình luận của diendandoanhnghiep (bài không
# crawl được nội dung thì chỉ còn 2 câu này).
BOILERPLATE_SENTENCES = (
    "Bình luận của bạn đã được gửi và sẽ hiển thị sau khi được duyệt bởi ban biên tập.",
    "Ban biên tập giữ quyền biên tập nội dung bình luận để phù hợp với qui định nội dung của Báo.",
)
# Dòng bỏ ở mọi vị trí: khung bảng "Top cổ phiếu đáng chú ý" (bảng mã không crawl được: "2 phiên",
# "Giao dịch nhiều trong 5 phiên gần nhất", "* Danh sách các mã tăng, giảm..."), dấu "Bài cập nhật",
# dòng tác giả kèm giờ đăng của diendandoanhnghiep ("Tiến Thành•13/08/2021 14:49").
BOILERPLATE_LINE = re.compile(
    r"(?i)(?:\d\s*phiên:?\s*)+|giao dịch nhiều(?::| trong \d+ phiên gần nhất)?|\* danh sách các mã tăng, giảm giá nhiều nhất.*"
    r"|\* dữ liệu sàn \w+ tính đến phiên giao dịch.*|top cổ phiếu đáng chú ý.*|\[?bài cập nhật\]?"
    r"|.{2,40}•\s*\d{1,2}/\d{1,2}/\d{4}.*"
)
# Khối quảng cáo khóa học cuối bài nhận định thị trường của Vietstock: bỏ từ dấu này tới hết bài.
AD_BLOCK_MARKERS = ("THÔNG TIN CHI TIẾT VỀ KHÓA HỌC", "MỌI THÔNG TIN CHI TIẾT LIÊN HỆ", "Hotline:")
# Dòng tên tác giả / nguồn ("Minh An", "FILI", "HOSE", "infonet", "Như Ý (Vietstock)", "Viết Vinh
# tổng hợp"): dòng ngắn (<= SIGNATURE_MAX_WORDS chữ, không phân biệt hoa thường) là dòng cuối của
# >= SIGNATURE_MIN_DOCS bài trong kho, hoặc là dòng ngay trước 1 dòng như thế ở cuối >= SIGNATURE_MIN_DOCS
# bài ("Giang Thanh" trước "đầu tư chứng khoán"), hoặc có đuôi "(Vietstock)" / "tổng hợp" / "(Theo ...)".
# Bỏ ở mọi vị trí, vì bài điểm tin ghép nhiều tin mà tin nào cũng kèm tên tác giả. Tên tác giả để
# lại thì bộ tách công ty có thể khớp nhầm ("Phú Long", "Trần Anh").
SIGNATURE_MAX_WORDS = 6
SIGNATURE_MIN_DOCS = 20
SIGNATURE_PATTERN = re.compile(r"^.{2,40}?(?:\((?:Vietstock|[Tt]ổng hợp|Theo [^)]{2,40})\)|\s[Tt]ổng hợp)$")
# Sau khi bỏ các dòng trên, content < SHORT_CONTENT_WORDS chữ là bài không crawl được nội dung (chỉ
# còn sót tên tác giả, khung bảng) -> thay bằng description. Đo trên kho: từ 10 chữ trở lên là nội
# dung thật dù ngắn ("Việc góp vốn trên là hình thức cấn trừ các khoản công nợ..."), ngưỡng cũ 30
# chữ thay mất cả những bài này.
SHORT_CONTENT_WORDS = 10
# Chữ tiếng Việt có dấu lưu được 2 cách: dựng sẵn (NFC, "ế" là 1 ký tự) và tổ hợp (NFD, "e" + dấu
# mũ + dấu sắc). Nhìn giống nhau nhưng so chuỗi / regex không khớp chéo: ~5.000 tiêu đề và ~3.800
# sapo của kho là NFD, nên "Đọc gì trước giờ giao dịch" (luật bài điểm tin) hay "chứng khoán" (ngữ
# cảnh mã) không khớp, tiêu đề NFD cũng không bị cắt khỏi đầu content. Đưa cả 3 cột về NFC trước
# mọi luật; tiêu đề / sapo (không có xuống dòng) gộp khoảng trắng liền nhau thành 1 ("Đọc  gì").
TEXT_COLUMNS = ("title", "description", "content")
SINGLE_LINE_COLUMNS = ("title", "description")


def normalize_text(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Đưa title / description / content về Unicode NFC; title, description gộp khoảng trắng."""
    out = df.copy()
    changed = pd.Series(False, index=out.index)
    for column in TEXT_COLUMNS:
        def normalize(raw: object) -> object:
            if pd.isna(raw):
                return raw
            text = unicodedata.normalize("NFC", str(raw))
            if column in SINGLE_LINE_COLUMNS:
                text = re.sub(r"\s+", " ", text).strip()
            return text

        normalized = out[column].map(normalize)
        changed |= normalized.astype("string").fillna("") != out[column].astype("string").fillna("")
        out[column] = normalized
    print("Rows changed by Unicode NFC / whitespace normalization:", int(changed.sum()))
    return out, int(changed.sum())


def remove_records_by_content1(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:

    content_series = df["content"].astype("string")
    remove_mask = pd.Series(False, index=df.index)
    for phrase in CONTENT_REMOVE_PHRASES:
        remove_mask = remove_mask | content_series.str.contains(
            phrase,
            case=False,
            na=False,
            regex=False,
        )

    removed_rows = int(remove_mask.sum())
    out = df.loc[~remove_mask].copy()
    print("Rows after content filter:", len(out))
    return out, removed_rows


def keep_content_between_dic_and_nav(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    def keep_between_markers(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False

        text = str(raw)
        search_text = text.casefold()
        start_marker = CONTENT_KEEP_START.casefold()
        end_marker = CONTENT_KEEP_END.casefold()

        start_index = search_text.find(start_marker)
        if start_index == -1:
            return raw, False

        content_start_index = start_index + len(CONTENT_KEEP_START)
        end_index = search_text.find(end_marker, content_start_index)
        if end_index == -1:
            return raw, False

        return text[content_start_index:end_index].strip(), True

    out = df.copy()
    cleaned_values = []
    changed_rows = 0
    for value in out["content"]:
        cleaned_value, changed = keep_between_markers(value)
        cleaned_values.append(cleaned_value)
        changed_rows += int(changed)

    out["content"] = cleaned_values
    print("Rows cleaned by DIC/Nav content range:", changed_rows)
    return out, changed_rows


def remove_title_description_from_content(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    required_columns = {"content", "title", "description"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Input data must contain columns: {sorted(missing_columns)}")

    def build_flexible_pattern(value: object) -> str | None:
        if pd.isna(value):
            return None

        text = str(value).strip()
        if text == "":
            return None

        parts = re.split(r"\s+", text)
        return r"\s+".join(re.escape(part) for part in parts)

    def clean_row_content(row: pd.Series) -> tuple[object, bool]:
        if pd.isna(row["content"]):
            return row["content"], False

        content = str(row["content"])
        cleaned_content = content
        patterns = [
            pattern
            for pattern in (
                build_flexible_pattern(row["description"]),
                build_flexible_pattern(row["title"]),
            )
            if pattern is not None
        ]
        patterns = sorted(set(patterns), key=len, reverse=True)

        for pattern in patterns:
            cleaned_content = re.sub(
                pattern,
                " ",
                cleaned_content,
                flags=re.IGNORECASE,
            )

        cleaned_content = re.sub(r"[ \t]+", " ", cleaned_content)
        cleaned_content = re.sub(r"\n{3,}", "\n\n", cleaned_content)
        cleaned_content = cleaned_content.strip()
        return cleaned_content, cleaned_content != content

    out = df.copy()
    cleaned_values = []
    changed_rows = 0
    for _, row in out.iterrows():
        cleaned_value, changed = clean_row_content(row)
        cleaned_values.append(cleaned_value)
        changed_rows += int(changed)

    out["content"] = cleaned_values
    print("Rows cleaned by title/description removal:", changed_rows)
    return out, changed_rows


def keep_content_before_interest_marker(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:

    def keep_before_marker(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False

        text = str(raw)
        marker_indexes = [
            marker_index
            for marker in RELATED_CONTENT_MARKER
            if (marker_index := text.casefold().find(marker.casefold())) != -1
        ]
        if not marker_indexes:
            return raw, False

        marker_index = min(marker_indexes)
        return text[:marker_index].strip(), True

    out = df.copy()
    cleaned_values = []
    changed_rows = 0
    for value in out["content"]:
        cleaned_value, changed = keep_before_marker(value)
        cleaned_values.append(cleaned_value)
        changed_rows += int(changed)

    out["content"] = cleaned_values
    print("Rows cleaned by related-content marker:", changed_rows)
    return out, changed_rows


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def remove_boilerplate_lines(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Bỏ câu mẫu, khung bảng, quảng cáo khóa học và dòng tên tác giả / nguồn khỏi content."""
    all_lines = [[_normalize_line(line).casefold() for line in str(raw).split("\n") if line.strip()]
                 for raw in df["content"].dropna()]
    short = lambda line: len(line.split()) <= SIGNATURE_MAX_WORDS
    last_lines = Counter(lines[-1] for lines in all_lines if lines)
    signatures = {line for line, n in last_lines.items() if n >= SIGNATURE_MIN_DOCS and short(line)}
    before_last = Counter(lines[-2] for lines in all_lines if len(lines) > 1 and lines[-1] in signatures)
    signatures |= {line for line, n in before_last.items() if n >= SIGNATURE_MIN_DOCS and short(line)}

    def is_junk(line: str) -> bool:
        return (BOILERPLATE_LINE.fullmatch(line) is not None or line.casefold() in signatures
                or (short(line) and SIGNATURE_PATTERN.match(line) is not None))

    def clean(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False
        text = str(raw)
        for sentence in BOILERPLATE_SENTENCES:
            text = text.replace(sentence, "")
        ad_indexes = [i for marker in AD_BLOCK_MARKERS if (i := text.find(marker)) != -1]
        if ad_indexes:
            text = text[: min(ad_indexes)]
        text = re.sub(r"(?i)^\s*\[?bài cập nhật\]?\s*", "", text)
        kept =[line for line in text.split("\n") if not is_junk(_normalize_line(line))]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        return text, text != str(raw).strip()

    out = df.copy()
    cleaned = [clean(value) for value in out["content"]]
    out["content"] = [value for value, _ in cleaned]
    changed_rows = sum(changed for _, changed in cleaned)
    print(f"Rows cleaned by boilerplate / signature lines ({len(signatures)} signature lines):", changed_rows)
    return out, changed_rows


def replace_short_content_with_description(
    df: pd.DataFrame,
    min_word_count: int = SHORT_CONTENT_WORDS,
) -> tuple[pd.DataFrame, int]:
    """content < min_word_count chữ (bài không crawl được nội dung) -> description, đánh dấu ở cột
    content_from_description để bước sau không đếm sapo 2 lần."""
    required_columns = {"content", "description"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Input data must contain columns: {sorted(missing_columns)}")

    def count_words(raw: object) -> int:
        if pd.isna(raw):
            return 0

        text = str(raw).strip()
        if text == "":
            return 0

        normalized_text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        return len(normalized_text.split())

    def clean_description(raw: object) -> object:
        if pd.isna(raw):
            return raw

        description = str(raw).strip()
        marker_indexes = [
            marker_index
            for marker in RELATED_CONTENT_MARKER
            if (marker_index := description.casefold().find(marker.casefold())) != -1
        ]
        if marker_indexes:
            description = description[: min(marker_indexes)]

        return description.strip()

    out = df.copy()
    content_word_count = out["content"].apply(count_words)
    short_content_mask = content_word_count.lt(min_word_count)
    out.loc[short_content_mask, "content"] = out.loc[
        short_content_mask,
        "description",
    ].apply(clean_description)

    # Kể cả bài đã được thay từ lần làm sạch trước (content trùng y description)
    same_as_description = out["content"].fillna("").str.strip() == out["description"].fillna("").str.strip()
    out["content_from_description"] = short_content_mask | same_as_description

    replaced_rows = int(short_content_mask.sum())
    print(f"Rows replaced with description because content < {min_word_count} words:", replaced_rows)
    return out, replaced_rows


def main() -> None:
    equity_news_df = pd.read_parquet(INPUT_PATH)
    print("Input rows:", len(equity_news_df))

    equity_news_df, normalized_rows = normalize_text(equity_news_df)
    content_clean_df, removed_by_content_rows = remove_records_by_content1(equity_news_df)
    content_clean_df, cleaned_range_rows = keep_content_between_dic_and_nav(content_clean_df)
    content_clean_df, cleaned_related_marker_rows = keep_content_before_interest_marker(content_clean_df)
    content_clean_df, cleaned_title_description_rows = remove_title_description_from_content(content_clean_df)
    content_clean_df, cleaned_boilerplate_rows = remove_boilerplate_lines(content_clean_df)
    content_clean_df, replaced_short_content_rows = replace_short_content_with_description(content_clean_df)

    # Sắp theo ngày đăng (trùng giờ thì giữ thứ tự gốc); source_row_id = số thứ tự dòng sau khi
    # sắp, là khóa nối với nhãn GT và các file article_scores
    content_clean_df = content_clean_df.sort_values("publication_date", kind="mergesort").reset_index(drop=True)
    content_clean_df.insert(0, "source_row_id", range(len(content_clean_df)))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    content_clean_df.to_parquet(OUTPUT_PATH, index=False)

    print("Output path:", OUTPUT_PATH)
    print("Rows changed by Unicode NFC / whitespace normalization:", normalized_rows)
    print("Rows removed by content filter:", removed_by_content_rows)
    print("Rows cleaned by DIC/Nav content range:", cleaned_range_rows)
    print("Rows cleaned by related-content marker:", cleaned_related_marker_rows)
    print("Rows cleaned by title/description removal:", cleaned_title_description_rows)
    print("Rows cleaned by boilerplate / signature lines:", cleaned_boilerplate_rows)
    print(f"Rows replaced with description because content < {SHORT_CONTENT_WORDS} words:", replaced_short_content_rows)
    print("Content clean rows:", len(content_clean_df))


if __name__ == "__main__":
    main()
