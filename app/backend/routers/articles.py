"""Trang bài báo: duyệt bài theo loại, nguồn, ngày, tiêu đề, mã; chi tiết 1 bài."""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Path, Query

from .. import db, facts, lookups, r2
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

def filters_sql(native_level: bool) -> str:
    """Điều kiện lọc dùng chung. native_level: model ghi sẵn cột level thì so thẳng sp.level (không tính CASE)."""
    level_expr = "sp.level::text" if native_level else level_sql("sp")
    return f"""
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
          AND {level_expr} = %(level)s))"""


def _filters(source: str, d_from: date | None, d_to: date | None, q: str | None, symbol: str | None,
             level: str | None = None) -> dict:
    src = lookups.resolve_source(source)
    rng = date_range(d_from, d_to, lookups.data_through(src), default_days=None) if (d_from or d_to) else None
    folded = fold(q or "")
    if q is not None and 0 < len(folded) < 2:
        raise ApiError(422, "invalid_params", "q cần ít nhất 2 ký tự.")
    cid = lookups.resolve_symbol(symbol)["company_id"] if symbol else None
    model = lookups.active_model()
    return {"sid": src["source_id"] if src else None, "t0": rng.t0 if rng else None, "t1": rng.t1 if rng else None,
            "pat": like_pattern(folded) if folded else None, "cid": cid,
            "level": level, "model": model, "strong": get_settings().sentiment_strong_threshold,
            "_range": rng}


def _fast_counts(params: dict) -> dict[str, int] | None:
    """Số bài theo loại từ facts khi chỉ lọc theo nguồn / ngày (không tiêu đề, mã, mức); None = phải hỏi SQL."""
    if params["pat"] or params["cid"] or params["level"]:
        return None
    rng = params["_range"]
    return facts.get().article_counts(params["sid"], rng.d_from if rng else None, rng.d_to if rng else None)


def _sql_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if not k.startswith("_")}


@router.get("", response_model=ArticlePage, summary="Danh sách bài theo loại")
def list_articles(type: str = Query("tin_cong_ty", description="khoá loại bài trong /api/meta, hoặc all"),
                  source: str = SOURCE, d_from: date | None = FROM, d_to: date | None = TO,
                  q: str | None = Q, symbol: str | None = SYMBOL, level: LevelKey | None = LEVEL,
                  sort: Literal["date_desc", "date_asc"] = "date_desc",
                  page: int = Query(1, ge=1, le=10000), page_size: int = Query(20, ge=1, le=100)):
    t = article_type(type)
    raw = _filters(source, d_from, d_to, q, symbol, level)
    params = {**_sql_params(raw), "type": t["value"] if t else None,
              "limit": page_size, "offset": (page - 1) * page_size}
    where = (f"a.article_type IS NOT NULL AND (%(type)s::text IS NULL OR a.article_type = %(type)s) AND "
             f"{filters_sql(lookups.model_has_levels(params['model']))}")
    order = "a.publication_date DESC, a.article_id" if sort == "date_desc" else "a.publication_date, a.article_id"
    outer = "publication_date DESC, article_id" if sort == "date_desc" else "publication_date, article_id"
    cols = "a.article_id, a.title, a.link, a.source_id, a.category, a.article_type, a.publication_date"

    def load() -> dict:
        fast = _fast_counts(raw)
        total = None
        if fast is not None:                                     # đường nhanh: tổng lấy từ facts, chỉ hỏi SQL trang bài
            total = sum(fast.values()) if t is None else fast.get(t["value"], 0)
            if total == 0:
                return {"total": 0, "page": page, "page_size": page_size, "items": []}
            rows = db.fetch_all(enrich.with_subjects(
                f"SELECT {cols} FROM articles a WHERE {where} ORDER BY {order} LIMIT %(limit)s OFFSET %(offset)s",
                outer), params)
        elif params["pat"] and not params["level"]:
            # Tìm theo tiêu đề quét cả bảng: đếm ngay trong lượt quét của trang (count(*) OVER) thay vì quét 2 lần
            # (1,65 giây -> 0,7 giây). Không dùng cho lọc theo mức: planner chọn quét ngược theo ngày, chậm hơn.
            rows = db.fetch_all(enrich.with_subjects(
                f"""SELECT {cols}, count(*) OVER () AS total_n FROM articles a WHERE {where}
                    ORDER BY {order} LIMIT %(limit)s OFFSET %(offset)s""", outer), params)
            total = rows[0]["total_n"] if rows else None
        else:
            count_rows, rows = db.fetch_batch([
                (f"SELECT count(*) AS n FROM articles a WHERE {where}", params),
                (enrich.with_subjects(
                    f"SELECT {cols} FROM articles a WHERE {where} ORDER BY {order} LIMIT %(limit)s OFFSET %(offset)s",
                    outer), params)])
            total = count_rows[0]["n"]
        if total is None:                                        # trang quá cuối (không còn dòng nào): đếm riêng
            total = db.fetch_one(f"SELECT count(*) AS n FROM articles a WHERE {where}", params)["n"]
        return {"total": total, "page": page, "page_size": page_size,
                "items": enrich.article_items(rows, params["model"] is not None)}
    return cached(("articles", tuple(sorted(params.items())), sort), load)


@router.get("/counts", response_model=ArticleCountsOut, summary="Số bài của từng loại (cho các tab)")
def counts(source: str = SOURCE, d_from: date | None = FROM, d_to: date | None = TO,
           q: str | None = Q, symbol: str | None = SYMBOL, level: LevelKey | None = LEVEL):
    raw = _filters(source, d_from, d_to, q, symbol, level)
    params = _sql_params(raw)
    where = filters_sql(lookups.model_has_levels(params["model"]))

    def load() -> dict:
        by_value = _fast_counts(raw)
        if by_value is None:
            rows = db.fetch_all(f"""SELECT a.article_type, count(*) AS n FROM articles a
                                    WHERE a.article_type IS NOT NULL AND {where}
                                    GROUP BY a.article_type""", params)
            by_value = {r["article_type"]: r["n"] for r in rows}
        out = {TYPE_KEY_BY_VALUE[v]: n for v, n in by_value.items() if v in TYPE_KEY_BY_VALUE and n}
        return {"total": sum(out.values()), "counts": out}
    return cached(("article_counts", tuple(sorted(params.items()))), load)


@router.get("/{article_id}", response_model=ArticleDetail, summary="Chi tiết 1 bài: các công ty, nhãn, sapo")
def article(article_id: str = Path(..., pattern="^[0-9a-f]{16}$")):
    """Sapo đọc từ R2 (không lưu trong database). R2 lỗi hay quá hạn: trả bài kèm `snippet = null`,
    `snippet_status = "unavailable"` (không lỗi 500); 30 giây sau mới thử lại R2."""
    model = lookups.active_model()
    strong = get_settings().sentiment_strong_threshold
    params = {"id": article_id, "model": model, "strong": strong}

    def load() -> dict:
        rows, companies = db.fetch_batch([
            (enrich.with_subjects("""SELECT article_id, title, link, source_id, category, article_type, publication_date
                                     FROM articles WHERE article_id = %(id)s""", "article_id"), params),
            (f"""SELECT c.symbol, c.organ_name, ac.is_subject, ac.matched_by, ac.position, ac.mention_count,
                        sp.label::text AS label, round(sp.score::numeric, 4)::float AS score,
                        {level_sql("sp")} AS level
                 FROM article_company ac JOIN companies c USING (company_id)
                 LEFT JOIN sentiment_predictions sp
                        ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
                       AND sp.model_version = %(model)s::varchar
                 WHERE ac.article_id = %(id)s
                 ORDER BY ac.is_subject DESC, ac.mention_count DESC, c.symbol""", params)])
        if not rows:
            raise ApiError(404, "article_not_found", "Không có bài này.")
        item = enrich.article_items(rows, model is not None)[0]
        item["companies"] = companies
        return item
    item = dict(cached(("article", article_id, model, strong), load))
    item["snippet"], item["snippet_status"] = r2.snippet(article_id, item["source"], item["publication_date"])
    return item
