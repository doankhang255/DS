"""Bảng xếp hạng mã cho trang chủ, tính trong bộ nhớ từ facts.py (số liệu tổng hợp theo ngày / công ty, nạp 1 lần từ
article_company; cache.py nạp lại khi có dữ liệu mới).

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

from .. import facts, lookups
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
    """Xếp hạng mã theo cửa sổ `window` ngày kết thúc ở ngày cuối có dữ liệu (`as_of`).

    Mỗi dòng luôn kèm số mẫu (`total`, `n_scored`) và `low_n` (true khi < 5 tin đã chấm: điểm còn nhiễu, không bị ẩn).
    Kỳ liền trước cùng độ dài cho `prev_total`, `prev_rank_score`, `score_delta` (= rank_score - prev_rank_score) và
    `rank_change`. `avg_score` là điểm sentiment trung bình (-1..1) của các tin đã chấm."""
    if not 1 <= window <= MAX_WINDOW:
        raise ApiError(422, "invalid_params", f"window phải từ 1 đến {MAX_WINDOW}.")
    need = min_scored(window)
    src = lookups.resolve_source(source)
    model = lookups.active_model()
    if metric != "mentions" and model is None:
        raise ApiError(409, "no_sentiment", "Chưa có điểm sentiment; dùng metric=mentions.")
    as_of = lookups.data_through(src)
    sid = src["source_id"] if src else None
    key = ("rankings", sid, model, metric, window, limit, as_of)

    def load() -> dict:
        data = facts.get()
        current = DateRange(as_of - timedelta(days=window - 1), as_of)
        previous = DateRange(current.d_from - timedelta(days=window), current.d_from - timedelta(days=1))
        now_stats = data.per_company(current.d_from, current.d_to, sid)
        prev_stats = data.per_company(previous.d_from, previous.d_to, sid)

        def score_of(acc: list) -> float:
            n_scored = acc[facts.SCORED]
            return (acc[facts.POS] - acc[facts.NEG]) / (n_scored + SMOOTHING) if n_scored else 0.0

        def ranked(stats: dict) -> list[tuple[int, list, float | None]]:
            if metric == "mentions":
                out = [(cid, acc, None) for cid, acc in stats.items()]
                out.sort(key=lambda x: (-x[1][facts.N], x[0]))
                return out
            out = []
            for cid, acc in stats.items():
                score = score_of(acc)
                if acc[facts.SCORED] >= need and (score > 0 if metric == "positive" else score < 0):
                    out.append((cid, acc, score))
            sign = -1 if metric == "positive" else 1
            out.sort(key=lambda x: (sign * x[2], -x[1][facts.N], x[0]))
            return out

        now_ranked = ranked(now_stats)
        prev_rank = {cid: i + 1 for i, (cid, _, _) in enumerate(ranked(prev_stats))}
        by_id = lookups.company_index()["by_id"]
        sentiment = model is not None
        items = []
        for i, (cid, acc, score) in enumerate(now_ranked[:limit]):
            comp = by_id[cid]
            prev = prev_stats.get(cid)
            prev_score = score_of(prev) if prev and metric != "mentions" else None
            items.append({
                "rank": i + 1, "symbol": comp["symbol"], "organ_name": comp["organ_name"],
                "short_name": comp["short_name"], "total": acc[facts.N],
                "positive": acc[facts.POS] if sentiment else None, "neutral": acc[facts.NEU] if sentiment else None,
                "negative": acc[facts.NEG] if sentiment else None,
                "unscored": acc[facts.N] - acc[facts.SCORED] if sentiment else None,
                "levels": facts.level_dict(acc) if sentiment else None,
                "rank_score": round(score, 4) if score is not None else None,
                "rank_change": prev_rank[cid] - (i + 1) if cid in prev_rank else None,
                "n_scored": acc[facts.SCORED] if sentiment else None,
                "low_n": acc[facts.SCORED] < facts.LOW_N if sentiment else None,
                "avg_score": round(facts.avg_score(acc), 4) if sentiment and acc[facts.SCORED] else None,
                "prev_total": prev[facts.N] if prev else 0,
                "prev_rank_score": round(prev_score, 4) if prev_score is not None else None,
                "score_delta": round(score - prev_score, 4) if score is not None and prev_score is not None else None,
            })
        return {"metric": metric, "window": window, "source": src["key"] if src else "all", "as_of": as_of,
                "model_version": model, "min_articles": need if metric != "mentions" else 1, "items": items}
    return cached(key, load)
