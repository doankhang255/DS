"""Bảng xếp hạng mã cho trang chủ, tính trong bộ nhớ từ facts.py (số liệu tổng hợp theo ngày / công ty, nạp 1 lần từ
article_company; cache.py nạp lại khi có dữ liệu mới).

- metric=mentions: mã có nhiều tin nhất (dùng được cả khi chưa có điểm sentiment).
- metric=positive / negative: rank_score = (tổng điểm các tin + 2 × TB thị trường) / (số tin đã chấm + 2), tức trung
  bình Bayes: mã ít tin bị kéo về điểm trung bình của mọi tin đã chấm trong cùng kỳ và nguồn. Hằng số 2 ước lượng từ
  tin 2021-2023 (sai số khi dự đoán điểm kỳ sau nhỏ nhất ở 2-3 cho cửa sổ 7 / 30 / 90 ngày), kiểm tra trên 2024-2025:
  tương quan hạng với kỳ sau của cửa sổ 30 ngày 0,690, so với 0,655 của công thức cũ (tích cực - tiêu cực) / (n + 5).
  Chỉ xếp mã có đủ số tin đã chấm tối thiểu (min_scored, giảm theo độ dài cửa sổ vì cả kho chỉ ~70 tin gắn mã mỗi
  ngày), và cả điểm trung bình của mã lẫn rank_score đúng chiều (positive: > 0, negative: < 0): bảng positive không
  hiện mã có tin xấu trội hơn chỉ vì được kéo lên theo thị trường.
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

SMOOTHING = 2  # số tin "ảo" mang điểm trung bình thị trường, cộng vào mỗi mã
MAX_WINDOW = 365
# (số ngày tối đa, số tin đã chấm tối thiểu): 1–2 ngày: 1 tin; 3–6: 2; 7–13: 3; từ 14 ngày: 5
MIN_SCORED_STEPS = ((2, 1), (6, 2), (13, 3))
MIN_SCORED = 5


def market_avg(stats: dict[int, list]) -> float:
    """Điểm trung bình của mọi tin đã chấm trong kỳ (mọi mã); 0 khi chưa có tin nào được chấm."""
    scored = sum(acc[facts.SCORED] for acc in stats.values())
    return sum(acc[facts.SUM] for acc in stats.values()) / scored if scored else 0.0


def score_of(acc: list, market: float) -> float | None:
    """Điểm xếp hạng = (tổng điểm + SMOOTHING × TB thị trường) / (số tin đã chấm + SMOOTHING); None khi chưa chấm."""
    n_scored = acc[facts.SCORED]
    return (acc[facts.SUM] + SMOOTHING * market) / (n_scored + SMOOTHING) if n_scored else None


def min_scored(window: int) -> int:
    """Số tin tối thiểu để 1 mã được xếp hạng, tùy độ dài cửa sổ."""
    for max_days, need in MIN_SCORED_STEPS:
        if window <= max_days:
            return need
    return MIN_SCORED


@router.get("/rankings", response_model=RankingsOut, summary="Top mã theo tin tức")
def rankings(window: int = Query(30, description="Số ngày, 1–365"), source: str = "all",
             metric: Literal["mentions", "positive", "negative"] = "positive",
             limit: int = Query(10, ge=1, le=50)):
    """API xếp hạng mã theo lượng tin hoặc sentiment: trung bình Bayes của điểm từng tin (kéo về TB thị trường);
    kèm thay đổi hạng so với kỳ trước."""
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
        """Xếp hạng kỳ này và kỳ trước, tính thay đổi hạng của từng mã."""
        data = facts.get()
        current = DateRange(as_of - timedelta(days=window - 1), as_of)
        previous = DateRange(current.d_from - timedelta(days=window), current.d_from - timedelta(days=1))
        now_stats = data.per_company(current.d_from, current.d_to, sid)
        prev_stats = data.per_company(previous.d_from, previous.d_to, sid)

        now_market, prev_market = market_avg(now_stats), market_avg(prev_stats)
        sign = -1 if metric == "negative" else 1

        def ranked(stats: dict, market: float) -> list[tuple[int, list, float | None]]:
            """Sắp xếp các mã theo tiêu chí đang chọn, bỏ mã có quá ít tin."""
            if metric == "mentions":
                out = [(cid, acc, None) for cid, acc in stats.items()]
                out.sort(key=lambda x: (-x[1][facts.N], x[0]))
                return out
            out = []
            for cid, acc in stats.items():
                if acc[facts.SCORED] < need:
                    continue
                score = score_of(acc, market)
                if sign * score > 0 and sign * facts.avg_score(acc) > 0:
                    out.append((cid, acc, score))
            out.sort(key=lambda x: (-sign * x[2], -x[1][facts.N], x[0]))
            return out

        now_ranked = ranked(now_stats, now_market)
        prev_rank = {cid: i + 1 for i, (cid, _, _) in enumerate(ranked(prev_stats, prev_market))}
        by_id = lookups.company_index()["by_id"]
        sentiment = model is not None
        items = []
        for i, (cid, acc, score) in enumerate(now_ranked[:limit]):
            comp = by_id[cid]
            prev = prev_stats.get(cid)
            prev_score = score_of(prev, prev_market) if prev and metric != "mentions" else None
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
                "model_version": model, "min_articles": need if metric != "mentions" else 1,
                "smoothing": SMOOTHING if metric != "mentions" else None,
                "market_avg": round(now_market, 4) if metric != "mentions" else None, "items": items}
    return cached(key, load)
