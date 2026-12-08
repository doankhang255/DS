"""Bảng xếp hạng mã cho trang chủ, tính trực tiếp từ article_company (cache 10 phút).

- metric=mentions: mã có nhiều tin nhất (dùng được cả khi chưa có điểm sentiment).
- metric=positive / negative: rank_score = (tích cực - tiêu cực) / (số tin đã chấm + 5); chỉ xếp mã có
  đủ số tin đã chấm tối thiểu (min_scored, giảm theo độ dài cửa sổ vì cả kho chỉ ~70 tin gắn mã mỗi ngày),
  và điểm đúng chiều (positive: > 0, negative: < 0) để bảng "tin tiêu cực" không hiện mã toàn tin tốt khi ít mã
  đủ điều kiện.
Cửa sổ 1–365 ngày (người xem tự chọn) tính tới ngày cuối có dữ liệu (không tính tới hôm nay, vì dữ liệu có thể trễ).
rank_change = hạng ở cửa sổ liền trước cùng độ dài - hạng hiện tại.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Literal

from fastapi import APIRouter, Query

from .. import db, lookups
from ..cache import cached
from ..errors import ApiError
from ..params import DateRange
from ..schemas import RankingsOut

router = APIRouter(tags=["xếp hạng"])

SMOOTHING = 5
MAX_WINDOW = 365
# (số ngày tối đa, số tin đã chấm tối thiểu): 1–2 ngày: 1 tin; 3–6: 2; 7–13: 3; từ 14 ngày: 5
MIN_SCORED_STEPS = ((2, 1), (6, 2), (13, 3))
MIN_SCORED = 5


def min_scored(window: int) -> int:
    """Số tin đã chấm tối thiểu để một mã vào bảng tích cực / tiêu cực, theo độ dài cửa sổ."""
    for max_days, need in MIN_SCORED_STEPS:
        if window <= max_days:
            return need
    return MIN_SCORED


@router.get("/rankings", response_model=RankingsOut, summary="Top mã theo tin tức")
def rankings(window: int = Query(30, description="Số ngày, 1–365"), source: str = "all",
             metric: Literal["mentions", "positive", "negative"] = "positive",
             limit: int = Query(10, ge=1, le=50)):
    if not 1 <= window <= MAX_WINDOW:
        raise ApiError(422, "invalid_params", f"window phải từ 1 đến {MAX_WINDOW}.")
    need = min_scored(window)
    src = lookups.resolve_source(source)
    model = lookups.active_model()
    if metric != "mentions" and model is None:
        raise ApiError(409, "no_sentiment", "Chưa có điểm sentiment; dùng metric=mentions.")
    as_of = lookups.data_through(src)
    current = DateRange(as_of - timedelta(days=window - 1), as_of)
    previous = DateRange(current.d_from - timedelta(days=window), current.d_from - timedelta(days=1))
    params = {"sid": src["source_id"] if src else None, "model": model, "prev0": previous.t0,
              "cur0": current.t0, "cur1": current.t1}

    def load() -> dict:
        rows = db.fetch_all("""
            WITH base AS (
              SELECT ac.company_id, a.publication_date >= %(cur0)s AS cur, sp.label::text AS label
              FROM article_company ac
              JOIN articles a ON a.article_id = ac.article_id
              LEFT JOIN sentiment_predictions sp
                     ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
                    AND sp.model_version = %(model)s::varchar
              WHERE ac.is_subject
                AND a.publication_date >= %(prev0)s AND a.publication_date < %(cur1)s
                AND (%(sid)s::smallint IS NULL OR a.source_id = %(sid)s)
            )
            SELECT company_id, cur, count(*) AS total,
                   count(*) FILTER (WHERE label = 'positive') AS positive,
                   count(*) FILTER (WHERE label = 'neutral') AS neutral,
                   count(*) FILTER (WHERE label = 'negative') AS negative,
                   count(*) FILTER (WHERE label IS NULL) AS unscored
            FROM base GROUP BY company_id, cur""", params)
        windows = {True: {}, False: {}}
        for r in rows:
            windows[r["cur"]][r["company_id"]] = r

        def ranked(stats: dict) -> list[tuple[int, dict, float | None]]:
            if metric == "mentions":
                scored = [(cid, r, None) for cid, r in stats.items()]
                scored.sort(key=lambda x: (-x[1]["total"], x[0]))
                return scored
            out = []
            for cid, r in stats.items():
                n_scored = r["total"] - r["unscored"]
                score = (r["positive"] - r["negative"]) / (n_scored + SMOOTHING) if n_scored else 0.0
                if n_scored >= need and (score > 0 if metric == "positive" else score < 0):
                    out.append((cid, r, score))
            sign = -1 if metric == "positive" else 1
            out.sort(key=lambda x: (sign * x[2], -x[1]["total"], x[0]))
            return out

        now_ranked, prev_ranked = ranked(windows[True]), ranked(windows[False])
        prev_rank = {cid: i + 1 for i, (cid, _, _) in enumerate(prev_ranked)}
        by_id = lookups.company_index()["by_id"]
        items = []
        sentiment = model is not None
        for i, (cid, r, score) in enumerate(now_ranked[:limit]):
            comp = by_id[cid]
            items.append({
                "rank": i + 1, "symbol": comp["symbol"], "organ_name": comp["organ_name"],
                "short_name": comp["short_name"], "total": r["total"],
                "positive": r["positive"] if sentiment else None, "neutral": r["neutral"] if sentiment else None,
                "negative": r["negative"] if sentiment else None, "unscored": r["unscored"] if sentiment else None,
                "rank_score": round(score, 4) if score is not None else None,
                "rank_change": prev_rank[cid] - (i + 1) if cid in prev_rank else None,
            })
        return {"metric": metric, "window": window, "source": src["key"] if src else "all", "as_of": as_of,
                "model_version": model, "min_articles": need if metric != "mentions" else 1, "items": items}
    return cached(("rankings", tuple(sorted(params.items())), metric, window, limit), load)
