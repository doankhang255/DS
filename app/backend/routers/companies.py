"""Tìm công ty và số liệu tin tức của 1 công ty."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

from fastapi import APIRouter, Path, Query

from .. import db, facts, lookups
from ..cache import cached
from ..config import get_settings
from ..params import LABELS, LEVELS, TYPE_KEY_BY_VALUE, DateRange, date_range, pick_bucket
from ..schemas import ArticlePage, CompanyOut, CompanySearchOut, SummaryOut, TimeseriesOut
from ..sql import ARTICLE_SORTS, LABEL_FILTER, LEVEL_FILTER, PAIRS_CTE
from . import enrich

router = APIRouter(prefix="/companies", tags=["công ty"])

SYMBOL = Path(..., min_length=1, max_length=10, description="mã chứng khoán, không phân biệt hoa thường")
FROM = Query(None, alias="from", description="YYYY-MM-DD; thiếu thì lùi 90 ngày từ to")
TO = Query(None, alias="to", description="YYYY-MM-DD; thiếu thì lấy ngày cuối có dữ liệu của nguồn đang chọn")
SOURCE = Query("all", description="all, domain (vietstock.vn) hoặc khoá ngắn (vietstock)")
MENTIONS = Query(False, description="true = tính cả bài chỉ nhắc qua công ty (mặc định chỉ công ty chủ thể)")


def _context(symbol: str, d_from: date | None, d_to: date | None, source: str, mentions: bool):
    """Chuẩn bị công ty, nguồn, khoảng ngày cho các API công ty."""
    company = lookups.resolve_symbol(symbol)
    src = lookups.resolve_source(source)
    rng = date_range(d_from, d_to, lookups.data_through(src))
    params = {"cid": company["company_id"], "sid": src["source_id"] if src else None,
              "model": lookups.active_model(), "mentions": mentions, "t0": rng.t0, "t1": rng.t1,
              "strong": get_settings().sentiment_strong_threshold}
    return company, src, rng, params


def _echo(company: dict, src: dict | None, rng: DateRange) -> dict:
    """Trả lại các tham số đã dùng trong kết quả."""
    return {"symbol": company["symbol"], "from": rng.d_from, "to": rng.d_to, "source": src["key"] if src else "all"}


@router.get("", response_model=CompanySearchOut, summary="Tìm công ty theo mã hoặc tên (bỏ dấu)")
def search(q: str = Query(..., min_length=1, max_length=60), limit: int = Query(8, ge=1, le=30)):
    """API tìm công ty theo mã hoặc tên."""
    return {"items": lookups.search_companies(q, limit)}


@router.get("/{symbol}", response_model=CompanyOut, summary="Thông tin 1 công ty")
def company(symbol: str = SYMBOL):
    """API thông tin công ty: tên, sàn, mã cũ, số bài."""
    comp = lookups.resolve_symbol(symbol)

    def load() -> dict:
        """Đếm bài của công ty và ghép với tên, mã, sàn."""
        stats = db.fetch_one("""SELECT count(*) AS n, min(a.publication_date)::date AS first_date,
                                       max(a.publication_date)::date AS last_date
                                FROM article_company ac JOIN articles a USING (article_id)
                                WHERE ac.company_id = %(cid)s AND ac.is_subject""", {"cid": comp["company_id"]})
        return {
            "symbol": comp["symbol"], "organ_name": comp["organ_name"], "short_name": comp["short_name"],
            "exchange": comp["exchange"], "status": comp["status"],
            "symbols": [{"symbol": s["symbol"], "exchange": s["exchange"], "valid_from": s["valid_from"],
                         "valid_to": s["valid_to"]} for s in comp["symbols"]],
            "names": [{"name": n["name"], "type": n["name_type"], "valid_from": n["valid_from"],
                       "valid_to": n["valid_to"]} for n in comp["names"]],
            "n_articles": stats["n"], "first_date": stats["first_date"], "last_date": stats["last_date"],
        }
    out = dict(cached(("company", comp["company_id"]), load))
    requested = symbol.strip().upper()
    out["requested_symbol"] = requested if requested != comp["symbol"] else None
    return out


@router.get("/{symbol}/summary", response_model=SummaryOut, summary="Số tin theo nhãn, nguồn, loại bài")
def summary(symbol: str = SYMBOL, d_from: date | None = FROM, d_to: date | None = TO,
            source: str = SOURCE, mentions: bool = MENTIONS):
    """API tổng hợp tin của 1 công ty: số tin, sentiment, theo nguồn, theo loại."""
    company, src, rng, params = _context(symbol, d_from, d_to, source, mentions)

    def load() -> dict:
        """Cộng số tin của mã theo mức, theo nguồn, theo loại bài."""
        acc, by_source, by_type = facts.new_acc(), {}, {}
        for row in facts.company_rows(company["company_id"], rng.d_from, rng.d_to,
                                      src["source_id"] if src else None, mentions):
            facts.add_row(acc, row)
            by_source[row[2]] = by_source.get(row[2], 0) + row[6]
            by_type[row[3]] = by_type.get(row[3], 0) + row[6]
        names = {s["source_id"]: s["key"] for s in lookups.sources()}
        sentiment = None
        if params["model"]:
            sentiment = {"positive": acc[facts.POS], "neutral": acc[facts.NEU], "negative": acc[facts.NEG],
                         "unscored": acc[facts.N] - acc[facts.SCORED],
                         "avg_score": round(facts.avg_score(acc), 4) if acc[facts.SCORED] else None,
                         "levels": facts.level_dict(acc)}
        return {**_echo(company, src, rng), "mentions": mentions, "total": acc[facts.N], "n_articles": acc[facts.N],
                "model_version": params["model"], "sentiment": sentiment,
                "by_source": {names[k]: v for k, v in by_source.items()},
                "by_type": {TYPE_KEY_BY_VALUE.get(k, "chua_xu_ly"): v for k, v in by_type.items()}}
    return cached(("summary", tuple(sorted(params.items()))), load)


def _trunc(d: date, bucket: str) -> date:
    """Đưa ngày về đầu tuần hoặc đầu tháng."""
    if bucket == "week":
        return d - timedelta(days=d.weekday())
    if bucket == "month":
        return d.replace(day=1)
    return d


def _next_period(d: date, bucket: str) -> date:
    """Ngày đầu của kỳ kế tiếp."""
    if bucket == "day":
        return d + timedelta(days=1)
    if bucket == "week":
        return d + timedelta(days=7)
    return date(d.year + d.month // 12, d.month % 12 + 1, 1)


def _timeseries_from_facts(company: dict, src: dict | None, rng: DateRange, bucket: str, group_by: str,
                           keys: list[str], name: dict, mentions: bool) -> list[dict]:
    """Tạo chuỗi số liệu theo kỳ, kể cả kỳ 0 bài."""
    items: dict[date, dict] = {}
    p, end = _trunc(rng.d_from, bucket), _trunc(rng.d_to, bucket)
    while p <= end:
        items[p] = {"period": p, "total": 0, "values": {k: 0 for k in keys}}
        p = _next_period(p, bucket)
    for row in facts.company_rows(company["company_id"], rng.d_from, rng.d_to, src["source_id"] if src else None, mentions):
        if group_by == "label":
            key = LABELS[row[4]] if row[4] >= 0 else "unscored"
        elif group_by == "level":
            key = LEVELS[row[5]] if row[5] >= 0 else "unscored"
        else:
            key = name[str(row[2])]
        point = items[_trunc(row[0], bucket)]
        point["values"][key] += row[6]
        point["total"] += row[6]
    return list(items.values())


@router.get("/{symbol}/timeseries", response_model=TimeseriesOut, summary="Số tin theo ngày / tuần / tháng")
def timeseries(symbol: str = SYMBOL, d_from: date | None = FROM, d_to: date | None = TO,
               source: str = SOURCE, mentions: bool = MENTIONS,
               bucket: Literal["auto", "day", "week", "month"] = "auto",
               group_by: Literal["auto", "label", "level", "source"] = Query(
                   "auto", description="auto = label khi có điểm sentiment, không thì source; level = 5 mức")):
    """API chuỗi thời gian để vẽ biểu đồ công ty."""
    company, src, rng, params = _context(symbol, d_from, d_to, source, mentions)
    bucket = pick_bucket(rng, bucket)
    if group_by == "auto":
        group_by = "label" if params["model"] else "source"
    params = {**params, "bucket": bucket}

    def load() -> dict:
        """Chọn cách chia nhóm (nhãn, mức hoặc nguồn) rồi dựng chuỗi theo kỳ."""
        if group_by in ("label", "level"):
            keys = (LABELS if group_by == "label" else LEVELS) + ["unscored"]
            name = {k: k for k in keys}
        else:
            name = {str(s["source_id"]): s["key"] for s in lookups.sources()}
            keys = [s["key"] for s in lookups.sources()]
        points = _timeseries_from_facts(company, src, rng, bucket, group_by, keys, name, mentions)
        return {**_echo(company, src, rng), "bucket": bucket, "group_by": group_by, "keys": keys, "items": points}
    return cached(("timeseries", tuple(sorted(params.items())), group_by), load)


@router.get("/{symbol}/articles", response_model=ArticlePage, summary="Danh sách bài của 1 công ty")
def articles(symbol: str = SYMBOL, d_from: date | None = FROM, d_to: date | None = TO,
             source: str = SOURCE, mentions: bool = MENTIONS,
             label: Literal["positive", "neutral", "negative", "unscored"] | None = None,
             level: Literal["positive", "positive-neutral", "neutral", "neutral-negative", "negative", "unscored"] | None = Query(
                 None, description="lọc theo 5 mức (dùng cùng label được, 2 điều kiện cùng phải đúng)"),
             sort: Literal["date_desc", "date_asc", "score_desc", "score_asc"] = "date_desc",
             page: int = Query(1, ge=1, le=10000), page_size: int = Query(20, ge=1, le=100)):
    """API danh sách bài của 1 công ty, lọc theo nhãn và mức."""
    company, src, rng, params = _context(symbol, d_from, d_to, source, mentions)
    params = {**params, "label": label, "level": level, "limit": page_size, "offset": (page - 1) * page_size}

    def load() -> dict:
        """Lấy tổng số bài và các bài của trang đang xem từ Neon."""
        total_rows, rows = db.fetch_batch([
            (f"WITH {PAIRS_CTE} SELECT count(*) AS n FROM pairs WHERE {LABEL_FILTER} AND {LEVEL_FILTER}", params),
            (f"""WITH {PAIRS_CTE}
                {enrich.with_subjects(f"""SELECT * FROM pairs WHERE {LABEL_FILTER} AND {LEVEL_FILTER}
                ORDER BY {ARTICLE_SORTS[sort]} LIMIT %(limit)s OFFSET %(offset)s""", ARTICLE_SORTS[sort])}""", params)])
        items = enrich.article_items(rows, params["model"] is not None)
        return {"total": total_rows[0]["n"], "page": page, "page_size": page_size, "items": items}
    return cached(("company_articles", tuple(sorted(params.items())), sort), load)
