"""Hợp đồng API (response). Trang /docs của FastAPI sinh từ các model này.

Quy ước: tên trường snake_case; trường không có giá trị trả null (không bỏ trường); ngày dạng YYYY-MM-DD,
thời điểm ISO 8601 có +07:00; nhãn positive / neutral / negative, cặp chưa chấm là null.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class _Out(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


# ---------------------------------------------------------------- /api/meta

class SourceOut(_Out):
    key: str = Field(description="khoá nguồn dùng trong tham số source (domain, VD vietstock.vn)")
    short_key: str = Field(description="khoá ngắn, cũng nhận được trong tham số source (VD vietstock)")
    name: str
    n_articles: int
    min_date: date | None
    max_date: date | None


class ArticleTypeOut(_Out):
    key: str
    name: str
    is_equity: bool
    n_articles: int


class ModelOut(_Out):
    version: str
    n_pairs: int
    scored_at: datetime | None


class LastLoadOut(_Out):
    run_id: int
    finished_at: datetime | None
    n_new_articles: int
    n_updated: int
    n_deleted: int
    n_scored: int


class FeaturesOut(_Out):
    sentiment: bool = Field(description="có điểm sentiment của model đang hiển thị")
    snippet: bool = Field(description="đọc được sapo từ R2 cho /api/articles/{id}")


class MetaOut(_Out):
    data_through: date
    last_load: LastLoadOut | None
    n_articles: int
    n_unprocessed: int = Field(description="bài chưa qua Firm_extractor (article_type NULL): không đếm, không liệt kê")
    model: ModelOut | None
    features: FeaturesOut
    sources: list[SourceOut]
    article_types: list[ArticleTypeOut]
    labels: list[str]
    levels: list[str] = Field(description="5 mức sentiment, từ tích cực tới tiêu cực")
    strong_threshold: float = Field(description="xác suất tối thiểu để positive / negative là mức rõ; dưới đó là mức hơi")
    local_view: bool = Field(False, description="mở web ngay trên máy chạy backend (localhost): hiện thêm loại Quảng cáo, "
                             "Nội dung rỗng")
    update_mode: str | None = Field(None, description='"github": nút Cập nhật chạy trên GitHub Actions; null: không có nút')
    update_public: bool = Field(False, description="chế độ github: ai cũng thấy nút (false = chỉ admin đã đăng nhập)")


# ---------------------------------------------------------------- công ty

class CompanyHit(_Out):
    symbol: str
    organ_name: str
    short_name: str | None
    exchange: str | None
    status: str
    n_articles: int = Field(description="số bài công ty là chủ thể (cả kho)")
    matched_name: str | None = Field(description="tên khác khớp với chuỗi gõ (tên cũ, thương hiệu, mã cũ)")


class CompanySearchOut(_Out):
    items: list[CompanyHit]


class SymbolPeriodOut(_Out):
    symbol: str
    exchange: str | None
    valid_from: date | None
    valid_to: date | None


class NameOut(_Out):
    name: str
    type: str
    valid_from: date | None
    valid_to: date | None


class CompanyOut(_Out):
    symbol: str
    requested_symbol: str | None = Field(description="mã gửi lên nếu khác mã chính (VD SIC -> ANI); web đổi URL")
    organ_name: str
    short_name: str | None
    exchange: str | None
    status: str
    symbols: list[SymbolPeriodOut]
    names: list[NameOut]
    n_articles: int
    first_date: date | None
    last_date: date | None


class SentimentCounts(_Out):
    positive: int
    neutral: int
    negative: int
    unscored: int
    avg_score: float | None
    levels: dict[str, int] = Field(description="số tin theo 5 mức (positive, positive-neutral, neutral, neutral-negative, "
                                   "negative); tổng = positive + neutral + negative")


class SummaryOut(_Out):
    symbol: str
    date_from: date = Field(alias="from")
    date_to: date = Field(alias="to")
    source: str
    mentions: bool
    total: int = Field(description="số tin")
    n_articles: int = Field(description="số bài; luôn bằng total (không còn gộp tin trùng), giữ để không đổi API")
    model_version: str | None
    sentiment: SentimentCounts | None = Field(description="null khi chưa có điểm sentiment")
    by_source: dict[str, int]
    by_type: dict[str, int]


class SeriesPoint(_Out):
    period: date
    total: int
    values: dict[str, int]


class TimeseriesOut(_Out):
    symbol: str
    date_from: date = Field(alias="from")
    date_to: date = Field(alias="to")
    source: str
    bucket: str
    group_by: str
    keys: list[str]
    items: list[SeriesPoint]


# ---------------------------------------------------------------- bài báo

class ArticleItem(_Out):
    article_id: str
    title: str
    link: str
    source: str
    source_name: str
    category: str | None
    category_label: str | None
    publication_date: datetime
    article_type: str | None
    is_subject: bool | None = Field(description="chỉ có ở danh sách bài của 1 công ty")
    label: str | None
    level: str | None = Field(None, description="5 mức tính từ label + confidence; chỉ có khi bài kèm nhãn của 1 công ty")
    score: float | None
    subjects: list[str] = Field(description="mã các công ty chủ thể của bài")
    subject_levels: dict[str, str | None] = Field(
        default_factory=dict, description="mức sentiment (5 mức) của từng mã chủ thể; null = chưa chấm")


class ArticlePage(_Out):
    total: int
    page: int
    page_size: int
    items: list[ArticleItem]


class ArticleCountsOut(_Out):
    total: int
    counts: dict[str, int]


class ArticleCompanyOut(_Out):
    symbol: str
    organ_name: str
    is_subject: bool
    matched_by: str
    position: str
    mention_count: int
    label: str | None
    level: str | None
    score: float | None


class ArticleDetail(ArticleItem):
    companies: list[ArticleCompanyOut]
    snippet: str | None = Field(description="sapo đọc từ R2; null khi chưa bật R2 hoặc đọc lỗi")
    snippet_status: str = Field(description="ok / disabled / unavailable / empty")


# ---------------------------------------------------------------- xếp hạng

class RankingItem(_Out):
    rank: int
    symbol: str
    organ_name: str
    short_name: str | None
    total: int
    positive: int | None
    neutral: int | None
    negative: int | None
    unscored: int | None
    rank_score: float | None
    rank_change: int | None = Field(description="hạng kỳ trước - hạng kỳ này (dương = lên hạng); null = mới vào")


class RankingsOut(_Out):
    metric: str
    window: int
    source: str
    as_of: date
    model_version: str | None
    min_articles: int
    items: list[RankingItem]


class HealthOut(_Out):
    status: str
    db: str | None = None
    db_ms: float | None = None
