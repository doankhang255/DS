"""Tìm công ty và số liệu tin tức của 1 công ty."""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Path, Query

from .. import db, lookups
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
    company = lookups.resolve_symbol(symbol)
    src = lookups.resolve_source(source)
    rng = date_range(d_from, d_to, lookups.data_through(src))
    params = {"cid": company["company_id"], "sid": src["source_id"] if src else None,
              "model": lookups.active_model(), "mentions": mentions, "t0": rng.t0, "t1": rng.t1,
              "strong": get_settings().sentiment_strong_threshold}
    return company, src, rng, params


def _echo(company: dict, src: dict | None, rng: DateRange) -> dict:
    return {"symbol": company["symbol"], "from": rng.d_from, "to": rng.d_to, "source": src["key"] if src else "all"}


@router.get("", response_model=CompanySearchOut, summary="Tìm công ty theo mã hoặc tên (bỏ dấu)")
def search(q: str = Query(..., min_length=1, max_length=60), limit: int = Query(8, ge=1, le=30)):
    """Gõ "hoa phat", "HPG" hay "Hòa Phát" đều ra HPG. Tìm cả tên cũ, thương hiệu, mã cũ."""
    return {"items": lookups.search_companies(q, limit)}


@router.get("/{symbol}", response_model=CompanyOut, summary="Thông tin 1 công ty")
def company(symbol: str = SYMBOL):
    comp = lookups.resolve_symbol(symbol)

    def load() -> dict:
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
    company, src, rng, params = _context(symbol, d_from, d_to, source, mentions)

    def load() -> dict:
        with db.connection() as conn:
            row = conn.execute(f"""WITH {PAIRS_CTE}
                SELECT count(*) AS n_articles, count(*) AS total,
                       count(*) FILTER (WHERE label = 'positive') AS positive,
                       count(*) FILTER (WHERE label = 'neutral') AS neutral,
                       count(*) FILTER (WHERE label = 'negative') AS negative,
                       count(*) FILTER (WHERE label IS NULL) AS unscored,
                       count(*) FILTER (WHERE level = 'positive') AS lv_positive,
                       count(*) FILTER (WHERE level = 'positive-neutral') AS lv_positive_neutral,
                       count(*) FILTER (WHERE level = 'neutral') AS lv_neutral,
                       count(*) FILTER (WHERE level = 'neutral-negative') AS lv_neutral_negative,
                       count(*) FILTER (WHERE level = 'negative') AS lv_negative,
                       avg(score) AS avg_score
                FROM pairs""", params).fetchone()
            by_source = conn.execute(f"""WITH {PAIRS_CTE}
                SELECT source_id, count(*) AS n FROM pairs GROUP BY source_id""", params).fetchall()
            by_type = conn.execute(f"""WITH {PAIRS_CTE}
                SELECT article_type, count(*) AS n FROM pairs GROUP BY article_type""", params).fetchall()
        names = {s["source_id"]: s["key"] for s in lookups.sources()}
        sentiment = None
        if params["model"]:
            sentiment = {k: row[k] for k in ("positive", "neutral", "negative", "unscored")}
            sentiment["avg_score"] = round(row["avg_score"], 4) if row["avg_score"] is not None else None
            sentiment["levels"] = {lv: row["lv_" + lv.replace("-", "_")] for lv in LEVELS}
        return {**_echo(company, src, rng), "mentions": mentions, "total": row["total"],
                "n_articles": row["n_articles"], "model_version": params["model"], "sentiment": sentiment,
                "by_source": {names[r["source_id"]]: r["n"] for r in by_source},
                "by_type": {TYPE_KEY_BY_VALUE.get(r["article_type"], "chua_xu_ly"): r["n"] for r in by_type}}
    return cached(("summary", tuple(sorted(params.items()))), load)


@router.get("/{symbol}/timeseries", response_model=TimeseriesOut, summary="Số tin theo ngày / tuần / tháng")
def timeseries(symbol: str = SYMBOL, d_from: date | None = FROM, d_to: date | None = TO,
               source: str = SOURCE, mentions: bool = MENTIONS,
               bucket: Literal["auto", "day", "week", "month"] = "auto",
               group_by: Literal["auto", "label", "level", "source"] = Query(
                   "auto", description="auto = label khi có điểm sentiment, không thì source; level = 5 mức")):
    """Mọi kỳ trong khoảng đều có mặt, kể cả kỳ 0 bài. Tuần bắt đầu thứ Hai."""
    company, src, rng, params = _context(symbol, d_from, d_to, source, mentions)
    bucket = pick_bucket(rng, bucket)
    if group_by == "auto":
        group_by = "label" if params["model"] else "source"
    key_sql = {"label": "coalesce(label, 'unscored')", "level": "coalesce(level, 'unscored')"}.get(group_by, "source_id::text")
    params = {**params, "bucket": bucket, "step": f"1 {bucket}"}

    def load() -> dict:
        rows = db.fetch_all(f"""WITH {PAIRS_CTE},
            agg AS (SELECT date_trunc(%(bucket)s, publication_date) AS period, {key_sql} AS k, count(*) AS n
                    FROM pairs GROUP BY 1, 2)
            SELECT gs.period::date AS period, agg.k, agg.n
            FROM generate_series(date_trunc(%(bucket)s, %(t0)s::timestamptz),
                                 date_trunc(%(bucket)s, %(t1)s::timestamptz - interval '1 microsecond'),
                                 %(step)s::interval) AS gs(period)
            LEFT JOIN agg ON agg.period = gs.period
            ORDER BY gs.period""", params)
        if group_by in ("label", "level"):
            keys = (LABELS if group_by == "label" else LEVELS) + ["unscored"]
            name = {k: k for k in keys}
        else:
            name = {str(s["source_id"]): s["key"] for s in lookups.sources()}
            keys = [s["key"] for s in lookups.sources()]
        items: dict = {}
        for r in rows:
            point = items.setdefault(r["period"], {"period": r["period"], "total": 0,
                                                   "values": {k: 0 for k in keys}})
            if r["k"] is not None:
                point["values"][name[r["k"]]] += r["n"]
                point["total"] += r["n"]
        return {**_echo(company, src, rng), "bucket": bucket, "group_by": group_by, "keys": keys,
                "items": list(items.values())}
    return cached(("timeseries", tuple(sorted(params.items())), group_by), load)


@router.get("/{symbol}/articles", response_model=ArticlePage, summary="Danh sách bài của 1 công ty")
def articles(symbol: str = SYMBOL, d_from: date | None = FROM, d_to: date | None = TO,
             source: str = SOURCE, mentions: bool = MENTIONS,
             label: Literal["positive", "neutral", "negative", "unscored"] | None = None,
             level: Literal["positive", "positive-neutral", "neutral", "neutral-negative", "negative", "unscored"] | None = Query(
                 None, description="lọc theo 5 mức (dùng cùng label được, 2 điều kiện cùng phải đúng)"),
             sort: Literal["date_desc", "date_asc", "score_desc", "score_asc"] = "date_desc",
             page: int = Query(1, ge=1, le=10000), page_size: int = Query(20, ge=1, le=100)):
    company, src, rng, params = _context(symbol, d_from, d_to, source, mentions)
    params = {**params, "label": label, "level": level, "limit": page_size, "offset": (page - 1) * page_size}

    def load() -> dict:
        with db.connection() as conn:
            total = conn.execute(f"WITH {PAIRS_CTE} SELECT count(*) AS n FROM pairs WHERE {LABEL_FILTER} AND {LEVEL_FILTER}",
                                 params).fetchone()["n"]
            rows = conn.execute(f"""WITH {PAIRS_CTE}
                SELECT * FROM pairs WHERE {LABEL_FILTER} AND {LEVEL_FILTER}
                ORDER BY {ARTICLE_SORTS[sort]} LIMIT %(limit)s OFFSET %(offset)s""", params).fetchall()
            items = enrich.article_items(conn, rows)
        return {"total": total, "page": page, "page_size": page_size, "items": items}
    return cached(("company_articles", tuple(sorted(params.items())), sort), load)
