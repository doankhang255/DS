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
    levels: dict[str, int] | None = Field(
        None, description="số tin theo 5 mức (positive ... negative); null khi chưa có điểm sentiment")
    rank_score: float | None = Field(
        description="điểm xếp hạng (-1..1): trung bình điểm từng tin, kéo về market_avg khi mã ít tin; null nếu metric=mentions")
    rank_change: int | None = Field(description="hạng kỳ trước - hạng kỳ này (dương = lên hạng); null = mới vào")
    # Bổ sung (thêm, không đổi các trường trên). null khi chưa có điểm sentiment hoặc metric=mentions (trường điểm).
    n_scored: int | None = Field(None, description="số tin đã chấm trong cửa sổ (mẫu của rank_score / avg_score)")
    low_n: bool | None = Field(None, description="true khi n_scored < 5: điểm còn nhiễu (vẫn trả, không ẩn)")
    avg_score: float | None = Field(None, description="điểm sentiment trung bình (-1..1) của các tin đã chấm")
    prev_total: int | None = Field(None, description="số tin của kỳ liền trước cùng độ dài (0 = không có tin)")
    prev_rank_score: float | None = Field(None, description="rank_score của kỳ liền trước (cùng công thức)")
    score_delta: float | None = Field(None, description="rank_score - prev_rank_score: dương = sentiment cải thiện so với kỳ trước")


class RankingsOut(_Out):
    metric: str
    window: int
    source: str
    as_of: date
    model_version: str | None
    min_articles: int
    smoothing: int | None = Field(None, description="số tin 'ảo' mang điểm market_avg cộng vào mỗi mã")
    market_avg: float | None = Field(None, description="điểm trung bình của mọi tin đã chấm trong kỳ, cùng nguồn")
    items: list[RankingItem]


class HealthOut(_Out):
    status: str
    db: str | None = None
    db_ms: float | None = None


# ---------------------------------------------------------------- thông tin cho người giao dịch (routers/insights.py)

class WindowStats(_Out):
    """Số liệu tin tức của 1 cửa sổ ngày. Luôn kèm cỡ mẫu (n, n_scored); low_n = true khi n_scored < 5 (điểm còn nhiễu,
    vẫn trả, không ẩn). avg_score: điểm sentiment trung bình -1..1; net_sentiment = (tích cực - tiêu cực) / n_scored."""
    date_from: date = Field(alias="from")
    date_to: date = Field(alias="to")
    n: int = Field(description="số tin (cặp bài - công ty chủ thể)")
    n_scored: int = Field(description="số tin đã chấm sentiment (mẫu của mọi tỷ lệ / điểm bên dưới)")
    unscored: int
    positive: int
    neutral: int
    negative: int
    levels: dict[str, int] = Field(description="số tin theo 5 mức (positive ... negative)")
    level_share: dict[str, float | None] = Field(description="tỷ trọng từng mức trên n_scored (0..1); null khi n_scored = 0")
    avg_score: float | None
    net_sentiment: float | None
    low_n: bool


class SentimentDelta(_Out):
    """Thay đổi của cửa sổ hiện tại so với cửa sổ liền trước cùng độ dài. Dương = sentiment cải thiện / nhiều tin hơn."""
    avg_score: float | None = Field(description="avg_score hiện tại - kỳ trước; null nếu 1 trong 2 kỳ chưa có tin đã chấm")
    net_sentiment: float | None
    n_change: int = Field(description="số tin hiện tại - số tin kỳ trước")
    n_change_pct: float | None = Field(description="n_change / số tin kỳ trước (0.5 = +50%); null khi kỳ trước 0 tin")
    low_n: bool = Field(description="true khi 1 trong 2 kỳ có n_scored < 5: độ chênh chưa đáng tin")


class CoverageWindow(_Out):
    """Mức độ đưa tin của `days` ngày cuối so với trung bình mỗi ngày của `baseline_days` ngày liền trước đó."""
    days: int
    n: int = Field(description="số tin trong `days` ngày cuối")
    daily_avg: float = Field(description="n / days")
    baseline_days: int
    baseline_n: int = Field(description="số tin của `baseline_days` ngày liền trước (không gồm `days` ngày cuối)")
    baseline_daily_avg: float = Field(description="baseline_n / baseline_days")
    ratio: float | None = Field(description="daily_avg / baseline_daily_avg; null khi baseline_n = 0")
    status: str = Field(description="spike (ratio >= 2 và n >= 3) / quiet (ratio <= 0.5) / normal / "
                        "new (có tin nhưng baseline_n = 0) / none (không có tin cả 2 kỳ)")
    low_n: bool = Field(description="true khi baseline_n < 5: mẫu nền quá ít, ratio dễ nhảy")


class SignalArticle(_Out):
    article_id: str
    title: str
    link: str
    source: str
    source_name: str
    publication_date: datetime
    symbol: str = Field(description="mã công ty chủ thể mà điểm này tính cho")
    level: str | None
    score: float = Field(description="điểm sentiment -1..1")
    confidence: float | None = Field(description="xác suất lớn nhất của model (0..1)")


class CompanyInsightsOut(_Out):
    symbol: str
    organ_name: str
    as_of: date = Field(description="ngày cuối có dữ liệu của nguồn đang chọn; các cửa sổ kết thúc ở ngày này")
    window: int
    source: str
    model_version: str | None
    current: WindowStats
    previous: WindowStats = Field(description="cửa sổ liền trước, cùng độ dài")
    delta: SentimentDelta
    coverage: list[CoverageWindow] = Field(description="3 cửa sổ: 1, 3, 7 ngày cuối so với nền 30 ngày liền trước")
    top_positive: list[SignalArticle] = Field(description="tin tích cực nhất trong cửa sổ hiện tại (score > 0, cao trước)")
    top_negative: list[SignalArticle] = Field(description="tin tiêu cực nhất trong cửa sổ hiện tại (score < 0, thấp trước)")


_Date = date    # tên trường `date` che kiểu date bên trong class


class MarketDay(_Out):
    date: _Date
    n: int = Field(description="số tin trong ngày (cặp bài - mã chủ thể: bài gắn nhiều mã tính nhiều lần)")
    n_articles: int = Field(description="số bài trong ngày (mỗi bài 1 lần), loại tin công ty")
    n_scored: int
    avg_score: float | None
    net_sentiment: float | None
    positive: int
    neutral: int
    negative: int
    n_tickers: int = Field(description="số mã có tin đã chấm trong ngày (mẫu của độ rộng)")
    tickers_positive: int = Field(description="số mã có điểm trung bình trong ngày >= +0.15")
    tickers_neutral: int
    tickers_negative: int = Field(description="số mã có điểm trung bình trong ngày <= -0.15")
    share_positive: float | None = Field(description="tickers_positive / n_tickers")
    share_negative: float | None
    low_n: bool = Field(description="true khi n_tickers < 5 (ngày ít tin, VD cuối tuần): độ rộng chưa đáng tin")


class MarketBreadth(_Out):
    min_scored: int = Field(description="số tin đã chấm tối thiểu để 1 mã được tính (giống bảng xếp hạng theo độ dài cửa sổ)")
    lean_threshold: float = Field(description="điểm trung bình >= +ngưỡng = nghiêng tích cực, <= -ngưỡng = nghiêng tiêu cực")
    n_tickers: int
    positive: int
    neutral: int
    negative: int
    share_positive: float | None
    share_negative: float | None
    low_n: bool


class MarketOverviewOut(_Out):
    as_of: date
    window: int
    source: str
    model_version: str | None
    n_tickers_covered: int = Field(description="số mã có ít nhất 1 tin trong cửa sổ")
    n_articles: int = Field(description="số bài (không đếm lặp bài gắn nhiều mã) loại tin công ty trong cửa sổ; "
                            "current.n lớn hơn khoảng 10% vì mỗi cặp bài - mã là 1 tin")
    prev_n_articles: int = Field(description="như n_articles, cho cửa sổ liền trước")
    current: WindowStats
    previous: WindowStats
    delta: SentimentDelta
    breadth: MarketBreadth
    series: list[MarketDay] = Field(description="mỗi ngày trong cửa sổ 1 dòng (ngày không có tin: n = 0), cũ trước")


class MoverItem(_Out):
    symbol: str
    organ_name: str
    short_name: str | None
    n: int
    n_scored: int
    avg_score: float | None
    prev_n: int
    prev_n_scored: int
    prev_avg_score: float | None
    score_delta: float = Field(description="avg_score - prev_avg_score")
    low_n: bool = Field(description="true khi 1 trong 2 kỳ có n_scored < 5")


class SpikeItem(_Out):
    symbol: str
    organ_name: str
    short_name: str | None
    n_recent: int = Field(description="số tin trong `window` ngày cuối")
    daily_avg: float
    baseline_n: int = Field(description="số tin của 30 ngày liền trước")
    baseline_daily_avg: float
    ratio: float = Field(description="daily_avg / (max(baseline_n, 1) / 30): baseline 0 tin tính như 1 tin để ratio hữu hạn")
    new_coverage: bool = Field(description="true khi baseline_n = 0: mã vừa xuất hiện trên báo")
    avg_score: float | None = Field(description="điểm sentiment trung bình của các tin trong cửa sổ")
    low_n: bool = Field(description="true khi baseline_n < 5 hoặc số tin đã chấm của cửa sổ < 5")


class MoversOut(_Out):
    as_of: date
    window: int
    source: str
    model_version: str | None
    min_n: int
    baseline_days: int
    up: list[MoverItem] = Field(description="sentiment cải thiện nhiều nhất so với kỳ liền trước")
    down: list[MoverItem] = Field(description="sentiment xấu đi nhiều nhất so với kỳ liền trước")
    spikes: list[SpikeItem] = Field(description="mã đột biến lượng tin so với nền 30 ngày")


class SignalsOut(_Out):
    as_of: date
    window: int
    source: str
    direction: str
    model_version: str | None
    items: list[SignalArticle]
