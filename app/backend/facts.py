"""Số liệu tổng hợp theo (ngày, công ty, nguồn, loại bài, nhãn, mức) của HORIZON_DAYS ngày gần nhất, giữ trong bộ nhớ.

Vì sao: mỗi truy vấn tới Neon mất ~50 ms đi-về cộng thời gian quét article_company / sentiment_predictions (200-400 ms
cho bảng xếp hạng), nhưng sau khi gom nhóm chỉ còn vài MB. Nạp 1 lần (1 vòng đi-về, 1-2 giây), mọi bảng xếp hạng,
tổng hợp theo công ty, chuỗi thời gian, độ rộng thị trường, mã biến động mạnh... tính trong bộ nhớ trong vài ms.
cache.py xoá bản này khi loader nạp dữ liệu mới (app_settings đổi), lần gọi kế tiếp nạp lại.

Bản toàn cục chỉ gồm cặp công ty CHỦ THỂ (is_subject): đúng quy ước mặc định của web (mentions=false). Danh sách bài
(lọc theo tiêu đề / mức / mã) vẫn chạy bằng SQL ở các router.

Mỗi dòng: (ngày, company_id, source_id, article_type, nhãn, mức, số cặp, tổng score, là_chủ_thể). Nhãn / mức là chỉ số
trong LABELS / LEVELS, -1 = chưa chấm. Bài chưa chấm có tổng score = 0 và không tính vào số đã chấm.

Trang công ty (số tin theo nhãn, chuỗi thời gian) dùng company_rows(): cùng dạng dòng nhưng cho TOÀN BỘ lịch sử của 1 mã
(kèm bài chỉ nhắc qua khi mentions=true), nạp theo mã khi có người mở (1 truy vấn, cache), nên mọi khoảng ngày / nguồn
sau đó đều tính trong bộ nhớ.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

from . import db, lookups
from .cache import cached
from .config import get_settings
from .params import LABELS, LEVELS, VN
from .sql import level_sql

HORIZON_DAYS = 1100         # 3 năm: đủ cho cửa sổ 365 ngày và cửa sổ liền trước (730 ngày) kèm dư
LOW_N = 5                   # dưới ngần này tin đã chấm: con số còn nhiễu, API gắn low_n = true thay vì ẩn đi
EQUITY_TYPE = "tin công ty"
LEAN = 0.15                 # điểm trung bình trong khoảng ±LEAN coi là trung lập khi tính độ rộng thị trường

LABEL_IDX = {label: i for i, label in enumerate(LABELS)}
LEVEL_IDX = {level: i for i, level in enumerate(LEVELS)}

# Vị trí trong mảng cộng dồn (acc) của 1 nhóm (công ty hoặc ngày)
N, SCORED, SUM, POS, NEU, NEG, LV0 = 0, 1, 2, 3, 4, 5, 6
ACC_LEN = LV0 + len(LEVELS)


def new_acc() -> list:
    """Tạo bộ đếm rỗng."""
    return [0, 0, 0.0, 0, 0, 0] + [0] * len(LEVELS)


def add_row(acc: list, row: tuple) -> None:
    """Cộng 1 dòng số liệu vào bộ đếm: số tin, tổng điểm, số tin từng mức."""
    n = row[6]
    acc[N] += n
    if row[4] >= 0:
        acc[SCORED] += n
        acc[SUM] += row[7]
        acc[POS + row[4]] += n
    if row[5] >= 0:
        acc[LV0 + row[5]] += n


@dataclass
class Facts:
    model: str | None
    horizon_from: date                                  # ngày đầu có số liệu
    days: list[date]                                    # ngày của rows (đã sắp) để bisect
    rows: list[tuple]
    by_company: dict[int, tuple[list[date], list[tuple]]]
    # đếm bài (mọi loại, không chỉ cặp công ty): để trả nhanh số bài của các tab trang Bài báo
    art_days: list[date] = field(default_factory=list)
    art_rows: list[tuple] = field(default_factory=list)            # (ngày, source_id, article_type, số bài)
    art_before: dict[tuple, int] = field(default_factory=dict)     # (source_id, article_type) -> số bài trước horizon_from

    # ------------------------------------------------------------ cắt theo ngày

    def covers(self, d_from: date) -> bool:
        """Cho biết ngày cần xem có nằm trong dữ liệu đã nạp không."""
        return d_from >= self.horizon_from

    def slice(self, d_from: date, d_to: date, cid: int | None = None) -> Iterable[tuple]:
        """Cắt nhanh các dòng trong khoảng ngày."""
        days, rows = (self.days, self.rows) if cid is None else self.by_company.get(cid, ([], []))
        return rows[bisect_left(days, d_from):bisect_right(days, d_to)]

    def per_company(self, d_from: date, d_to: date, sid: int | None = None) -> dict[int, list]:
        """Tổng hợp theo từng công ty."""
        out: dict[int, list] = {}
        for row in self.slice(d_from, d_to):
            if sid is not None and row[2] != sid:
                continue
            acc = out.get(row[1])
            if acc is None:
                acc = out[row[1]] = new_acc()
            add_row(acc, row)
        return out

    def company_acc(self, cid: int, d_from: date, d_to: date, sid: int | None = None) -> list:
        """Tổng hợp cho 1 công ty."""
        acc = new_acc()
        for row in self.slice(d_from, d_to, cid):
            if sid is None or row[2] == sid:
                add_row(acc, row)
        return acc

    def company_daily(self, cid: int, d_from: date, d_to: date, sid: int | None = None) -> dict[date, int]:
        """Số tin mỗi ngày của 1 công ty."""
        out: dict[date, int] = {}
        for row in self.slice(d_from, d_to, cid):
            if sid is None or row[2] == sid:
                out[row[0]] = out.get(row[0], 0) + row[6]
        return out

    # ------------------------------------------------------------ số bài theo loại (trang Bài báo)

    def equity_articles_by_day(self, d_from: date, d_to: date, sid: int | None) -> dict[date, int]:
        """Số bài tin công ty mỗi ngày, không đếm lặp bài nhiều mã."""
        out: dict[date, int] = {}
        lo, hi = bisect_left(self.art_days, d_from), bisect_right(self.art_days, d_to)
        for day, row_sid, atype, n in self.art_rows[lo:hi]:
            if atype == EQUITY_TYPE and (sid is None or row_sid == sid):
                out[day] = out.get(day, 0) + n
        return out

    def article_counts(self, sid: int | None, d_from: date | None, d_to: date | None) -> dict[str, int] | None:
        """Số bài theo loại trong khoảng ngày."""
        if d_from is not None and d_from < self.horizon_from:
            return None
        out: dict[str, int] = {}
        lo = 0 if d_from is None else bisect_left(self.art_days, d_from)
        hi = len(self.art_days) if d_to is None else bisect_right(self.art_days, d_to)
        for _, row_sid, atype, n in self.art_rows[lo:hi]:
            if sid is None or row_sid == sid:
                out[atype] = out.get(atype, 0) + n
        if d_from is None:
            for (row_sid, atype), n in self.art_before.items():
                if sid is None or row_sid == sid:
                    out[atype] = out.get(atype, 0) + n
        return out


def _load(model: str | None, strong: float) -> Facts:
    """Nạp số liệu tổng hợp từ Neon."""
    as_of = lookups.data_through()
    start = as_of - timedelta(days=HORIZON_DAYS - 1)
    t0 = _midnight(start)
    params = {"model": model, "strong": strong, "t0": t0}
    pairs, arts, before = db.fetch_batch([
        (f"""SELECT a.publication_date::date AS day, ac.company_id AS cid, a.source_id AS sid,
                    a.article_type AS atype, sp.label::text AS label, {level_sql("sp")} AS level,
                    count(*) AS n, coalesce(sum(sp.score), 0)::float8 AS sum_score
             FROM article_company ac
             JOIN articles a ON a.article_id = ac.article_id
             LEFT JOIN sentiment_predictions sp
                    ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
                   AND sp.model_version = %(model)s::varchar
             WHERE ac.is_subject AND a.publication_date >= %(t0)s
             GROUP BY 1, 2, 3, 4, 5, 6
             ORDER BY 1""", params),
        ("""SELECT a.publication_date::date AS day, a.source_id AS sid, a.article_type AS atype, count(*) AS n
            FROM articles a WHERE a.article_type IS NOT NULL AND a.publication_date >= %(t0)s
            GROUP BY 1, 2, 3 ORDER BY 1""", params),
        ("""SELECT source_id AS sid, article_type AS atype, count(*) AS n
            FROM articles WHERE article_type IS NOT NULL AND publication_date < %(t0)s
            GROUP BY 1, 2""", params),
    ])
    rows = [(r["day"], r["cid"], r["sid"], r["atype"], LABEL_IDX.get(r["label"], -1), LEVEL_IDX.get(r["level"], -1),
             r["n"], r["sum_score"], True) for r in pairs]
    by_company: dict[int, tuple[list, list]] = {}
    for row in rows:
        days, items = by_company.setdefault(row[1], ([], []))
        days.append(row[0])
        items.append(row)
    return Facts(model=model, horizon_from=start, days=[r[0] for r in rows], rows=rows, by_company=by_company,
                 art_days=[r["day"] for r in arts], art_rows=[(r["day"], r["sid"], r["atype"], r["n"]) for r in arts],
                 art_before={(r["sid"], r["atype"]): r["n"] for r in before})


def _midnight(d: date):
    """00:00 của 1 ngày, giờ Việt Nam."""
    from datetime import datetime, time

    return datetime.combine(d, time.min, VN)


def get() -> Facts:
    """Trả bản số liệu trong bộ nhớ, hết hạn thì nạp lại."""
    model, strong = lookups.active_model(), get_settings().sentiment_strong_threshold
    return cached(("facts", model, strong), lambda: _load(model, strong), ttl=6 * 3600)


# ---------------------------------------------------------------- chuyển acc -> JSON

def level_dict(acc: list) -> dict[str, int]:
    """Số tin theo từng mức."""
    return {level: acc[LV0 + i] for i, level in enumerate(LEVELS)}


def stats_dict(acc: list) -> dict:
    """Tạo khối thống kê: số tin, tỉ trọng các mức, điểm trung bình; đánh dấu khi mẫu quá ít."""
    scored = acc[SCORED]
    return {
        "n": acc[N], "n_scored": scored, "unscored": acc[N] - scored,
        "positive": acc[POS], "neutral": acc[NEU], "negative": acc[NEG],
        "levels": level_dict(acc),
        "level_share": {level: round(acc[LV0 + i] / scored, 4) if scored else None for i, level in enumerate(LEVELS)},
        "avg_score": round(acc[SUM] / scored, 4) if scored else None,
        "net_sentiment": round((acc[POS] - acc[NEG]) / scored, 4) if scored else None,
        "low_n": scored < LOW_N,
    }


def avg_score(acc: list) -> float | None:
    """Điểm trung bình = tổng điểm / số tin đã chấm."""
    return acc[SUM] / acc[SCORED] if acc[SCORED] else None


# ---------------------------------------------------------------- toàn bộ lịch sử của 1 mã (trang công ty)

def _load_company(cid: int, model: str | None, strong: float, mentions: bool) -> tuple[list[date], list[tuple]]:
    """Nạp toàn bộ lịch sử của 1 công ty."""
    rows = db.fetch_all(f"""
        SELECT a.publication_date::date AS day, a.source_id AS sid, a.article_type AS atype, ac.is_subject AS subj,
               sp.label::text AS label, {level_sql("sp")} AS level, count(*) AS n, coalesce(sum(sp.score), 0)::float8 AS sum_score
        FROM article_company ac
        JOIN articles a ON a.article_id = ac.article_id
        LEFT JOIN sentiment_predictions sp
               ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
              AND sp.model_version = %(model)s::varchar
        WHERE ac.company_id = %(cid)s AND (ac.is_subject OR %(mentions)s)
        GROUP BY 1, 2, 3, 4, 5, 6
        ORDER BY 1""", {"cid": cid, "model": model, "strong": strong, "mentions": mentions})
    items = [(r["day"], cid, r["sid"], r["atype"], LABEL_IDX.get(r["label"], -1), LEVEL_IDX.get(r["level"], -1),
              r["n"], r["sum_score"], r["subj"]) for r in rows]
    return [r[0] for r in items], items


def company_rows(cid: int, d_from: date, d_to: date, sid: int | None, mentions: bool) -> Iterable[tuple]:
    """Lấy các dòng của 1 công ty trong khoảng ngày; chọn được chỉ tin chủ thể hay cả tin nhắc qua."""
    model, strong = lookups.active_model(), get_settings().sentiment_strong_threshold
    days, rows = cached(("company_rows", cid, model, strong, mentions),
                        lambda: _load_company(cid, model, strong, mentions), ttl=3600)
    for row in rows[bisect_left(days, d_from):bisect_right(days, d_to)]:
        if (sid is None or row[2] == sid) and (mentions or row[8]):
            yield row
