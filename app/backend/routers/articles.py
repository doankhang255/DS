"""Trang bài báo: duyệt bài theo loại, nguồn, ngày, tiêu đề, mã; chi tiết 1 bài."""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Path, Query

from .. import db, lookups, r2
from ..cache import cached
from ..config import get_settings
from ..errors import ApiError
from ..params import TYPE_KEY_BY_VALUE, article_type, date_range
from ..schemas import ArticleCountsOut, ArticleDetail, ArticlePage
from ..sql import level_sql, like_pattern
from ..textnorm import fold
from . import enrich

router = APIRouter(prefix="/articles", tags=["bài báo"])

FROM = Query(None, alias="from", description="YYYY-MM-DD; bỏ trống = không lọc")
TO = Query(None, alias="to", description="YYYY-MM-DD; bỏ trống = không lọc")
SOURCE = Query("all", description="all, domain hoặc khoá ngắn")
Q = Query(None, max_length=100, description="tìm trong tiêu đề, không phân biệt hoa thường, có dấu hay không")
SYMBOL = Query(None, max_length=10, description="chỉ bài có công ty này là chủ thể")
LEVEL = Query(None, description="chỉ bài có ít nhất 1 mã chủ thể ở mức này (5 mức); kèm symbol thì xét mức của mã đó")
LevelKey = Literal["positive", "positive-neutral", "neutral", "neutral-negative", "negative"]

FILTERS = """
  (%(sid)s::smallint IS NULL OR a.source_id = %(sid)s)
  AND (%(t0)s::timestamptz IS NULL OR a.publication_date >= %(t0)s)
  AND (%(t1)s::timestamptz IS NULL OR a.publication_date < %(t1)s)
  AND (%(pat)s::text IS NULL OR unaccent(lower(a.title)) LIKE %(pat)s)
  AND (%(cid)s::int IS NULL OR EXISTS (SELECT 1 FROM article_company ac
                                       WHERE ac.article_id = a.article_id AND ac.company_id = %(cid)s
                                         AND ac.is_subject))
  AND (%(level)s::text IS NULL OR EXISTS (
        SELECT 1 FROM article_company acl
        JOIN sentiment_predictions sp
          ON sp.article_id = acl.article_id AND sp.company_id = acl.company_id
         AND sp.model_version = %(model)s::varchar
        WHERE acl.article_id = a.article_id AND acl.is_subject
          AND (%(cid)s::int IS NULL OR acl.company_id = %(cid)s)
          AND {LEVEL} = %(level)s))""".replace("{LEVEL}", level_sql("sp"))


def _filters(source: str, d_from: date | None, d_to: date | None, q: str | None, symbol: str | None,
             level: str | None = None) -> dict:
    src = lookups.resolve_source(source)
    rng = date_range(d_from, d_to, lookups.data_through(src), default_days=None) if (d_from or d_to) else None
    folded = fold(q or "")
    if q is not None and 0 < len(folded) < 2:
        raise ApiError(422, "invalid_params", "q cần ít nhất 2 ký tự.")
    cid = lookups.resolve_symbol(symbol)["company_id"] if symbol else None
    return {"sid": src["source_id"] if src else None, "t0": rng.t0 if rng else None, "t1": rng.t1 if rng else None,
            "pat": like_pattern(folded) if folded else None, "cid": cid,
            "level": level, "model": lookups.active_model(), "strong": get_settings().sentiment_strong_threshold}


@router.get("", response_model=ArticlePage, summary="Danh sách bài theo loại")
def list_articles(type: str = Query("tin_cong_ty", description="khoá loại bài trong /api/meta, hoặc all"),
                  source: str = SOURCE, d_from: date | None = FROM, d_to: date | None = TO,
                  q: str | None = Q, symbol: str | None = SYMBOL, level: LevelKey | None = LEVEL,
                  sort: Literal["date_desc", "date_asc"] = "date_desc",
                  page: int = Query(1, ge=1, le=10000), page_size: int = Query(20, ge=1, le=100)):
    t = article_type(type)
    params = {**_filters(source, d_from, d_to, q, symbol, level), "type": t["value"] if t else None,
              "limit": page_size, "offset": (page - 1) * page_size}
    where = f"a.article_type IS NOT NULL AND (%(type)s::text IS NULL OR a.article_type = %(type)s) AND {FILTERS}"
    order = "a.publication_date DESC, a.article_id" if sort == "date_desc" else "a.publication_date, a.article_id"

    def load() -> dict:
        with db.connection() as conn:
            total = conn.execute(f"SELECT count(*) AS n FROM articles a WHERE {where}", params).fetchone()["n"]
            rows = conn.execute(f"""SELECT a.article_id, a.title, a.link, a.source_id, a.category, a.article_type,
                                           a.publication_date
                                    FROM articles a WHERE {where}
                                    ORDER BY {order} LIMIT %(limit)s OFFSET %(offset)s""", params).fetchall()
            items = enrich.article_items(conn, rows)
        return {"total": total, "page": page, "page_size": page_size, "items": items}
    return cached(("articles", tuple(sorted(params.items())), sort), load)


@router.get("/counts", response_model=ArticleCountsOut, summary="Số bài của từng loại (cho các tab)")
def counts(source: str = SOURCE, d_from: date | None = FROM, d_to: date | None = TO,
           q: str | None = Q, symbol: str | None = SYMBOL, level: LevelKey | None = LEVEL):
    params = _filters(source, d_from, d_to, q, symbol, level)

    def load() -> dict:
        rows = db.fetch_all(f"""SELECT a.article_type, count(*) AS n FROM articles a
                                WHERE a.article_type IS NOT NULL AND {FILTERS}
                                GROUP BY a.article_type""", params)
        out = {TYPE_KEY_BY_VALUE[r["article_type"]]: r["n"] for r in rows if r["article_type"] in TYPE_KEY_BY_VALUE}
        return {"total": sum(out.values()), "counts": out}
    return cached(("article_counts", tuple(sorted(params.items()))), load)


@router.get("/{article_id}", response_model=ArticleDetail, summary="Chi tiết 1 bài: các công ty, nhãn, sapo")
def article(article_id: str = Path(..., pattern="^[0-9a-f]{16}$")):
    model = lookups.active_model()
    strong = get_settings().sentiment_strong_threshold

    def load() -> dict:
        with db.connection() as conn:
            row = conn.execute("""SELECT article_id, title, link, source_id, category, article_type,
                                         publication_date
                                  FROM articles WHERE article_id = %(id)s""", {"id": article_id}).fetchone()
            if row is None:
                raise ApiError(404, "article_not_found", "Không có bài này.")
            item = enrich.article_items(conn, [row])[0]
            item["companies"] = conn.execute("""
                SELECT c.symbol, c.organ_name, ac.is_subject, ac.matched_by, ac.position, ac.mention_count,
                       sp.label::text AS label, round(sp.score::numeric, 4)::float AS score,
                       {LEVEL} AS level
                FROM article_company ac JOIN companies c USING (company_id)
                LEFT JOIN sentiment_predictions sp
                       ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
                      AND sp.model_version = %(model)s::varchar
                WHERE ac.article_id = %(id)s
                ORDER BY ac.is_subject DESC, ac.mention_count DESC, c.symbol""".replace("{LEVEL}", level_sql("sp")),
                {"id": article_id, "model": model, "strong": strong}).fetchall()
        return item
    item = dict(cached(("article", article_id, model, strong), load))
    item["snippet"], item["snippet_status"] = r2.snippet(article_id, item["source"], item["publication_date"])
    return item
