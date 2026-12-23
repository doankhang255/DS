"""Quy ước tham số dùng chung: ngày, nguồn, loại bài, nhóm thời gian, phân trang."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .errors import ApiError

VN = ZoneInfo("Asia/Ho_Chi_Minh")
DEFAULT_RANGE_DAYS = 90

# Loại bài của Firm_extractor: khoá trong API <-> giá trị cột articles.article_type.
ARTICLE_TYPES = [
    {"key": "tin_cong_ty", "value": "tin công ty", "name": "Tin công ty", "is_equity": True},
    {"key": "tong_hop_thi_truong", "value": "tin tổng hợp và thị trường", "name": "Tổng hợp và thị trường",
     "is_equity": True},
    {"key": "tin_khac", "value": "tin tức khác", "name": "Tin tức khác", "is_equity": False},
    {"key": "khong_co_cong_ty", "value": "không có công ty niêm yết", "name": "Không có công ty niêm yết",
     "is_equity": False},
    {"key": "quang_cao", "value": "quảng cáo", "name": "Quảng cáo", "is_equity": False},
    {"key": "noi_dung_rong", "value": "nội dung rỗng", "name": "Nội dung rỗng", "is_equity": False},
]
TYPE_BY_KEY = {t["key"]: t for t in ARTICLE_TYPES}
TYPE_KEY_BY_VALUE = {t["value"]: t["key"] for t in ARTICLE_TYPES}

LABELS = ["positive", "neutral", "negative"]
# 5 mức, từ tích cực tới tiêu cực (sql.level_sql): model 5 mức lưu ở sentiment_predictions.level; model 3 lớp
# thì tính từ label + confidence.
LEVELS = ["positive", "positive-neutral", "neutral", "neutral-negative", "negative"]

# baodautu lưu đường dẫn mục thay cho tên mục.
CATEGORY_LABELS = {
    "/dau-tu-tai-chinh-d6": "Đầu tư tài chính",
    "/thong-tin-doanh-nghiep-d36": "Thông tin doanh nghiệp",
    "/suc-khoe-doanh-nghiep-d53": "Sức khỏe doanh nghiệp",
}


def category_label(category: str | None) -> str | None:
    """Đổi mã chuyên mục thành tên hiển thị."""
    if category is None:
        return None
    return CATEGORY_LABELS.get(category, category)


def short_key(domain: str) -> str:
    """Rút gọn tên miền: vietstock.vn → vietstock."""
    return domain.split(".")[0]


@dataclass(frozen=True)
class DateRange:
    d_from: date
    d_to: date

    @property
    def t0(self) -> datetime:
        """Thời điểm bắt đầu khoảng ngày (giờ Việt Nam)."""
        return datetime.combine(self.d_from, time.min, VN)

    @property
    def t1(self) -> datetime:
        """Thời điểm kết thúc: 00:00 ngày hôm sau."""
        return datetime.combine(self.d_to + timedelta(days=1), time.min, VN)

    @property
    def days(self) -> int:
        """Số ngày trong khoảng."""
        return (self.d_to - self.d_from).days + 1


MIN_DATE = date(1990, 1, 1)             # kho bắt đầu từ 2010; ngoài khoảng này là nhập sai (và date + 1 ngày có thể tràn)
MAX_DATE = date(2100, 12, 31)
BUCKET_VI = {"day": "ngày", "week": "tuần", "month": "tháng"}
MAX_BUCKETS = 2000                      # số kỳ tối đa của 1 chuỗi thời gian (giữ payload và truy vấn nhỏ)


def date_range(d_from: date | None, d_to: date | None, end_default: date,
               default_days: int | None = DEFAULT_RANGE_DAYS) -> DateRange | None:
    """Kiểm tra và điền mặc định cho khoảng ngày."""
    if d_from is None and d_to is None and default_days is None:
        return None
    for name, value in (("from", d_from), ("to", d_to)):
        if value is not None and not MIN_DATE <= value <= MAX_DATE:
            raise ApiError(422, "invalid_params", f"{name} phải nằm trong khoảng {MIN_DATE} đến {MAX_DATE}.")
    if d_to is None:
        d_to = max(end_default, d_from) if d_from else end_default
    if d_from is None:
        d_from = d_to - timedelta(days=default_days - 1) if default_days else date(2000, 1, 1)
    if d_from > d_to:
        raise ApiError(422, "invalid_params", "from phải trước hoặc bằng to.")
    return DateRange(d_from, d_to)


def n_buckets(rng: DateRange, bucket: str) -> int:
    """Tính số kỳ khi chia theo ngày, tuần, tháng."""
    if bucket == "day":
        return rng.days
    if bucket == "week":
        return rng.days // 7 + 2
    return (rng.d_to.year - rng.d_from.year) * 12 + rng.d_to.month - rng.d_from.month + 1


def pick_bucket(rng: DateRange, bucket: str) -> str:
    """Tự chọn chia theo ngày, tuần hay tháng tùy độ dài khoảng."""
    if bucket == "auto":
        if rng.days <= 62:
            return "day"
        return "week" if rng.days <= 730 else "month"
    if n_buckets(rng, bucket) > MAX_BUCKETS:
        raise ApiError(422, "invalid_params", f"Khoảng quá dài để chia theo {BUCKET_VI.get(bucket, bucket)} "
                       f"(tối đa {MAX_BUCKETS} kỳ); "
                       "dùng kỳ dài hơn (week, month) hoặc thu hẹp from / to.")
    return bucket


def article_type(key: str | None) -> dict | None:
    """Kiểm tra và đổi khóa loại bài."""
    if key in (None, "", "all"):
        return None
    if key not in TYPE_BY_KEY:
        raise ApiError(422, "invalid_params", f"type không hợp lệ: {key}")
    return TYPE_BY_KEY[key]


def iso(value: datetime | None) -> str | None:
    """Đổi thời gian thành chuỗi chuẩn ISO, giờ Việt Nam."""
    return value.astimezone(VN).isoformat() if value else None
