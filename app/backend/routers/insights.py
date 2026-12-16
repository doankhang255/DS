"""Thông tin cho người giao dịch / người theo dõi tin: so với kỳ trước, đột biến lượng tin, độ rộng thị trường, mã biến động,
tin tích cực / tiêu cực nổi bật.

Nguyên tắc: mọi chỉ số đơn giản, giải thích được, luôn kèm cỡ mẫu (n, n_scored); mẫu nhỏ (< 5 tin đã chấm) gắn low_n thay vì
ẩn đi. Cửa sổ luôn kết thúc ở ngày cuối có dữ liệu (as_of). Phần lớn tính trong bộ nhớ từ facts.py (không chạm database);
chỉ danh sách bài nổi bật cần 1 lần hỏi database (1 vòng đi-về). Chỉ tính cặp công ty chủ thể (is_subject).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

from fastapi import APIRouter, Path, Query

from .. import db, facts, lookups
from ..cache import cached
from ..config import get_settings
from ..errors import ApiError
from ..params import DateRange
from ..schemas import CompanyInsightsOut, MarketOverviewOut, MoversOut, SignalsOut
from ..sql import level_sql
from .rankings import MAX_WINDOW, min_scored

router = APIRouter(tags=["thông tin giao dịch"])

BASELINE_DAYS = 30
COVERAGE_DAYS = (1, 3, 7)
SPIKE_RATIO = 2.0
SPIKE_MIN_N = 3
QUIET_RATIO = 0.5
SOURCE = Query("all", description="all, domain (vietstock.vn) hoặc khoá ngắn (vietstock)")
WINDOW = Query(7, ge=1, le=MAX_WINDOW, description="Số ngày của cửa sổ, 1–365; cửa sổ kết thúc ở ngày cuối có dữ liệu")


def _need_sentiment() -> str:
    model = lookups.active_model()
    if model is None:
        raise ApiError(409, "no_sentiment", "Chưa có điểm sentiment nên chưa có chỉ số này.")
    return model


def _range(as_of: date, window: int, back: int = 0) -> DateRange:
    """Cửa sổ `window` ngày, lùi `back` kỳ so với kỳ hiện tại (back=1: kỳ liền trước)."""
    end = as_of - timedelta(days=window * back)
    return DateRange(end - timedelta(days=window - 1), end)


def _window(acc: list, rng: DateRange) -> dict:
    return {"from": rng.d_from, "to": rng.d_to, **facts.stats_dict(acc)}


def _delta(cur: list, prev: list) -> dict:
    a, b = facts.avg_score(cur), facts.avg_score(prev)
    net = lambda acc: (acc[facts.POS] - acc[facts.NEG]) / acc[facts.SCORED] if acc[facts.SCORED] else None  # noqa: E731
    na, nb = net(cur), net(prev)
    return {"avg_score": round(a - b, 4) if a is not None and b is not None else None,
            "net_sentiment": round(na - nb, 4) if na is not None and nb is not None else None,
            "n_change": cur[facts.N] - prev[facts.N],
            "n_change_pct": round((cur[facts.N] - prev[facts.N]) / prev[facts.N], 4) if prev[facts.N] else None,
            "low_n": cur[facts.SCORED] < facts.LOW_N or prev[facts.SCORED] < facts.LOW_N}


def _coverage(days: int, n: int, baseline_n: int) -> dict:
    daily, base_daily = n / days, baseline_n / BASELINE_DAYS
    ratio = daily / base_daily if baseline_n else None
    if baseline_n == 0:
        status = "new" if n else "none"
    elif ratio >= SPIKE_RATIO and n >= SPIKE_MIN_N:
        status = "spike"
    elif ratio <= QUIET_RATIO:
        status = "quiet"
    else:
        status = "normal"
    return {"days": days, "n": n, "daily_avg": round(daily, 3), "baseline_days": BASELINE_DAYS, "baseline_n": baseline_n,
            "baseline_daily_avg": round(base_daily, 3), "ratio": round(ratio, 2) if ratio is not None else None,
            "status": status, "low_n": baseline_n < facts.LOW_N}


def _article_rows(rows: list[dict]) -> list[dict]:
    sources = {s["source_id"]: s for s in lookups.sources()}
    out = []
    for r in rows:
        src = sources[r["source_id"]]
        out.append({"article_id": r["article_id"], "title": r["title"], "link": r["link"], "source": src["key"],
                    "source_name": src["display_name"], "publication_date": r["publication_date"],
                    "symbol": r["symbol"], "level": r["level"], "score": round(r["score"], 4),
                    "confidence": round(r["confidence"], 4) if r["confidence"] is not None else None})
    return out


# ---------------------------------------------------------------- 1 mã

@router.get("/companies/{symbol}/insights", response_model=CompanyInsightsOut,
            summary="Thông tin giao dịch của 1 mã: so với kỳ trước, đột biến tin, tin nổi bật")
def company_insights(symbol: str = Path(..., min_length=1, max_length=10, description="mã chứng khoán"),
                     window: int = WINDOW, source: str = SOURCE,
                     top: int = Query(3, ge=0, le=10, description="số tin tích cực / tiêu cực nổi bật mỗi bên; 0 = không lấy")):
    """Cho 1 mã (chỉ tin có mã này là chủ thể), cửa sổ `window` ngày kết thúc ở ngày cuối có dữ liệu:

    - `current` / `previous`: số tin, 5 mức, tỷ trọng từng mức, điểm trung bình của cửa sổ hiện tại và cửa sổ liền trước
      cùng độ dài; `delta` = hiện tại - kỳ trước (điểm, net sentiment, số tin).
    - `coverage`: 1 / 3 / 7 ngày cuối so với trung bình mỗi ngày của 30 ngày liền trước đó (tỷ lệ `ratio` + `status`).
      Ngày cuối có thể chưa đủ ngày nên 1 ngày dễ bị đánh giá thấp.
    - `top_positive` / `top_negative`: tối đa `top` tin có điểm cao nhất / thấp nhất trong cửa sổ hiện tại.

    Mọi nhóm kèm cỡ mẫu; `low_n` = true khi mẫu nhỏ (không ẩn số liệu)."""
    model = _need_sentiment()
    company = lookups.resolve_symbol(symbol)
    src = lookups.resolve_source(source)
    as_of = lookups.data_through(src)
    sid = src["source_id"] if src else None
    strong = get_settings().sentiment_strong_threshold

    def load() -> dict:
        data = facts.get()
        cid = company["company_id"]
        cur_rng, prev_rng = _range(as_of, window), _range(as_of, window, 1)
        cur = data.company_acc(cid, cur_rng.d_from, cur_rng.d_to, sid)
        prev = data.company_acc(cid, prev_rng.d_from, prev_rng.d_to, sid)
        coverage = []
        for days in COVERAGE_DAYS:
            recent_from = as_of - timedelta(days=days - 1)
            base_to = recent_from - timedelta(days=1)
            n = data.company_acc(cid, recent_from, as_of, sid)[facts.N]
            base = data.company_acc(cid, base_to - timedelta(days=BASELINE_DAYS - 1), base_to, sid)[facts.N]
            coverage.append(_coverage(days, n, base))
        top_positive, top_negative = [], []
        if top:
            params = {"cid": cid, "sid": sid, "model": model, "strong": strong, "t0": cur_rng.t0, "t1": cur_rng.t1,
                      "top": top}
            sql = f"""SELECT a.article_id, a.title, a.link, a.source_id, a.publication_date, %(sym)s::text AS symbol,
                             {level_sql("sp")} AS level, sp.score, sp.confidence
                      FROM article_company ac
                      JOIN articles a ON a.article_id = ac.article_id
                      JOIN sentiment_predictions sp
                        ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
                       AND sp.model_version = %(model)s::varchar
                      WHERE ac.company_id = %(cid)s AND ac.is_subject
                        AND a.publication_date >= %(t0)s AND a.publication_date < %(t1)s
                        AND (%(sid)s::smallint IS NULL OR a.source_id = %(sid)s)
                        AND sp.score {{cmp}} 0
                      ORDER BY sp.score {{order}}, a.publication_date DESC LIMIT %(top)s"""
            params["sym"] = company["symbol"]
            pos, neg = db.fetch_batch([(sql.format(cmp=">", order="DESC"), params),
                                       (sql.format(cmp="<", order="ASC"), params)])
            top_positive, top_negative = _article_rows(pos), _article_rows(neg)
        return {"symbol": company["symbol"], "organ_name": company["organ_name"], "as_of": as_of, "window": window,
                "source": src["key"] if src else "all", "model_version": model,
                "current": _window(cur, cur_rng), "previous": _window(prev, prev_rng), "delta": _delta(cur, prev),
                "coverage": coverage, "top_positive": top_positive, "top_negative": top_negative}
    return cached(("company_insights", company["company_id"], sid, model, window, as_of, top), load)


# ---------------------------------------------------------------- cả thị trường

def _lean(avg: float) -> int:
    return 1 if avg >= facts.LEAN else -1 if avg <= -facts.LEAN else 0


@router.get("/market/overview", response_model=MarketOverviewOut,
            summary="Tổng quan thị trường: sentiment so với kỳ trước, độ rộng, chuỗi theo ngày")
def market_overview(window: int = Query(30, ge=1, le=MAX_WINDOW, description="Số ngày, 1–365"), source: str = SOURCE):
    """Toàn bộ tin có mã chủ thể trong `window` ngày kết thúc ở ngày cuối có dữ liệu.

    - `current` / `previous` / `delta`: như /companies/{symbol}/insights nhưng cho cả thị trường.
    - `breadth`: tỷ lệ mã nghiêng tích cực / tiêu cực (điểm trung bình của mã trong cửa sổ >= +0.15 / <= -0.15), chỉ tính mã
      có đủ `min_scored` tin đã chấm (cùng quy tắc bảng xếp hạng).
    - `series`: mỗi ngày 1 dòng: số tin, điểm trung bình, độ rộng trong ngày (số mã nghiêng tích cực / tiêu cực trên số mã có
      tin đã chấm hôm đó). Ngày ít mã (`low_n`) thì độ rộng nhiễu."""
    model = _need_sentiment()
    src = lookups.resolve_source(source)
    as_of = lookups.data_through(src)
    sid = src["source_id"] if src else None

    def load() -> dict:
        data = facts.get()
        cur_rng, prev_rng = _range(as_of, window), _range(as_of, window, 1)
        cur, prev = facts.new_acc(), facts.new_acc()
        per_day: dict[date, tuple[list, dict[int, list]]] = {}
        per_ticker: dict[int, list] = {}
        for row in data.slice(prev_rng.d_from, cur_rng.d_to):
            if sid is not None and row[2] != sid:
                continue
            if row[0] < cur_rng.d_from:
                facts.add_row(prev, row)
                continue
            facts.add_row(cur, row)
            acc, tickers = per_day.setdefault(row[0], (facts.new_acc(), {}))
            facts.add_row(acc, row)
            t = per_ticker.setdefault(row[1], facts.new_acc())
            facts.add_row(t, row)
            if row[4] >= 0:
                s = tickers.setdefault(row[1], [0, 0.0])
                s[0] += row[6]
                s[1] += row[7]
        art_cur = data.equity_articles_by_day(cur_rng.d_from, cur_rng.d_to, sid)
        art_prev = data.equity_articles_by_day(prev_rng.d_from, prev_rng.d_to, sid)
        series = []
        day = cur_rng.d_from
        while day <= cur_rng.d_to:
            acc, tickers = per_day.get(day, (facts.new_acc(), {}))
            leans = [_lean(s[1] / s[0]) for s in tickers.values()]
            n_t = len(leans)
            pos_t, neg_t = leans.count(1), leans.count(-1)
            series.append({
                "date": day, "n": acc[facts.N], "n_articles": art_cur.get(day, 0), "n_scored": acc[facts.SCORED],
                "avg_score": round(facts.avg_score(acc), 4) if acc[facts.SCORED] else None,
                "net_sentiment": round((acc[facts.POS] - acc[facts.NEG]) / acc[facts.SCORED], 4) if acc[facts.SCORED] else None,
                "positive": acc[facts.POS], "neutral": acc[facts.NEU], "negative": acc[facts.NEG],
                "n_tickers": n_t, "tickers_positive": pos_t, "tickers_neutral": n_t - pos_t - neg_t, "tickers_negative": neg_t,
                "share_positive": round(pos_t / n_t, 4) if n_t else None,
                "share_negative": round(neg_t / n_t, 4) if n_t else None, "low_n": n_t < facts.LOW_N})
            day += timedelta(days=1)
        need = min_scored(window)
        eligible = [facts.avg_score(acc) for acc in per_ticker.values() if acc[facts.SCORED] >= need]
        leans = [_lean(a) for a in eligible]
        pos_t, neg_t = leans.count(1), leans.count(-1)
        breadth = {"min_scored": need, "lean_threshold": facts.LEAN, "n_tickers": len(leans), "positive": pos_t,
                   "neutral": len(leans) - pos_t - neg_t, "negative": neg_t,
                   "share_positive": round(pos_t / len(leans), 4) if leans else None,
                   "share_negative": round(neg_t / len(leans), 4) if leans else None, "low_n": len(leans) < facts.LOW_N}
        return {"as_of": as_of, "window": window, "source": src["key"] if src else "all", "model_version": model,
                "n_tickers_covered": len(per_ticker), "n_articles": sum(art_cur.values()),
                "prev_n_articles": sum(art_prev.values()), "current": _window(cur, cur_rng), "previous": _window(prev, prev_rng),
                "delta": _delta(cur, prev), "breadth": breadth, "series": series}
    return cached(("market_overview", sid, model, window, as_of), load)


@router.get("/market/movers", response_model=MoversOut, summary="Mã biến động: sentiment đổi mạnh, đột biến lượng tin")
def market_movers(window: int = Query(7, ge=1, le=90, description="Số ngày của cửa sổ, 1–90"), source: str = SOURCE,
                  limit: int = Query(10, ge=1, le=30), min_n: int = Query(
                      3, ge=1, le=50, description="số tin đã chấm tối thiểu (cả 2 kỳ) để vào up / down; số tin tối thiểu để vào spikes")):
    """Với cửa sổ `window` ngày kết thúc ở ngày cuối có dữ liệu:

    - `up` / `down`: mã có điểm trung bình đổi nhiều nhất so với kỳ liền trước cùng độ dài (cần >= `min_n` tin đã chấm ở cả
      2 kỳ). `low_n` = true khi 1 trong 2 kỳ < 5 tin đã chấm.
    - `spikes`: mã có số tin mỗi ngày (trong `window` ngày cuối) gấp nhiều lần trung bình 30 ngày liền trước đó
      (cần >= `min_n` tin trong cửa sổ). `ratio` = tin/ngày của cửa sổ / tin/ngày của nền."""
    model = _need_sentiment()
    src = lookups.resolve_source(source)
    as_of = lookups.data_through(src)
    sid = src["source_id"] if src else None

    def load() -> dict:
        data = facts.get()
        by_id = lookups.company_index()["by_id"]
        cur_rng, prev_rng = _range(as_of, window), _range(as_of, window, 1)
        base_to = cur_rng.d_from - timedelta(days=1)
        cur = data.per_company(cur_rng.d_from, cur_rng.d_to, sid)
        prev = data.per_company(prev_rng.d_from, prev_rng.d_to, sid)
        base = data.per_company(base_to - timedelta(days=BASELINE_DAYS - 1), base_to, sid)

        movers = []
        for cid, a in cur.items():
            b = prev.get(cid)
            if not b or a[facts.SCORED] < min_n or b[facts.SCORED] < min_n:
                continue
            comp = by_id[cid]
            sa, sb = facts.avg_score(a), facts.avg_score(b)
            movers.append({"symbol": comp["symbol"], "organ_name": comp["organ_name"], "short_name": comp["short_name"],
                           "n": a[facts.N], "n_scored": a[facts.SCORED], "avg_score": round(sa, 4),
                           "prev_n": b[facts.N], "prev_n_scored": b[facts.SCORED], "prev_avg_score": round(sb, 4),
                           "score_delta": round(sa - sb, 4),
                           "low_n": a[facts.SCORED] < facts.LOW_N or b[facts.SCORED] < facts.LOW_N})
        up = sorted((m for m in movers if m["score_delta"] > 0), key=lambda m: (-m["score_delta"], -m["n_scored"], m["symbol"]))
        down = sorted((m for m in movers if m["score_delta"] < 0), key=lambda m: (m["score_delta"], -m["n_scored"], m["symbol"]))

        spikes = []
        for cid, a in cur.items():
            if a[facts.N] < min_n:
                continue
            n_base = base[cid][facts.N] if cid in base else 0
            daily, base_daily = a[facts.N] / window, n_base / BASELINE_DAYS
            ratio = daily / (max(n_base, 1) / BASELINE_DAYS)
            if ratio < SPIKE_RATIO:
                continue
            comp = by_id[cid]
            spikes.append({"symbol": comp["symbol"], "organ_name": comp["organ_name"], "short_name": comp["short_name"],
                           "n_recent": a[facts.N], "daily_avg": round(daily, 3), "baseline_n": n_base,
                           "baseline_daily_avg": round(base_daily, 3), "ratio": round(ratio, 2),
                           "new_coverage": n_base == 0,
                           "avg_score": round(facts.avg_score(a), 4) if a[facts.SCORED] else None,
                           "low_n": n_base < facts.LOW_N or a[facts.SCORED] < facts.LOW_N})
        spikes.sort(key=lambda s: (-s["ratio"], -s["n_recent"], s["symbol"]))
        return {"as_of": as_of, "window": window, "source": src["key"] if src else "all", "model_version": model,
                "min_n": min_n, "baseline_days": BASELINE_DAYS,
                "up": up[:limit], "down": down[:limit], "spikes": spikes[:limit]}
    return cached(("market_movers", sid, model, window, limit, min_n, as_of), load)


@router.get("/market/signals", response_model=SignalsOut, summary="Tin tích cực / tiêu cực nổi bật nhất thị trường")
def market_signals(direction: Literal["positive", "negative"] = "negative",
                   window: int = Query(3, ge=1, le=30, description="Số ngày gần nhất, 1–30"), source: str = SOURCE,
                   limit: int = Query(10, ge=1, le=50),
                   min_confidence: float = Query(0.0, ge=0, le=1, description="chỉ lấy tin model chắc >= ngưỡng này (0..1)")):
    """Tin có điểm sentiment mạnh nhất trong `window` ngày gần nhất (positive: điểm cao nhất; negative: thấp nhất).
    Mỗi bài chỉ 1 dòng (mã chủ thể có điểm mạnh nhất theo chiều đã chọn). Chỉ tin có mã chủ thể và đã chấm điểm."""
    model = _need_sentiment()
    src = lookups.resolve_source(source)
    as_of = lookups.data_through(src)
    sid = src["source_id"] if src else None
    strong = get_settings().sentiment_strong_threshold
    rng = _range(as_of, window)
    cmp, order = (">", "DESC") if direction == "positive" else ("<", "ASC")
    params = {"sid": sid, "model": model, "strong": strong, "t0": rng.t0, "t1": rng.t1, "limit": limit,
              "conf": min_confidence}

    def load() -> dict:
        rows = db.fetch_all(f"""
            SELECT * FROM (
              SELECT DISTINCT ON (a.article_id) a.article_id, a.title, a.link, a.source_id, a.publication_date,
                     c.symbol, {level_sql("sp")} AS level, sp.score, sp.confidence
              FROM articles a
              JOIN article_company ac ON ac.article_id = a.article_id AND ac.is_subject
              JOIN sentiment_predictions sp
                ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
               AND sp.model_version = %(model)s::varchar
              JOIN companies c ON c.company_id = ac.company_id
              WHERE a.publication_date >= %(t0)s AND a.publication_date < %(t1)s
                AND (%(sid)s::smallint IS NULL OR a.source_id = %(sid)s)
                AND sp.score {cmp} 0 AND sp.confidence >= %(conf)s
              ORDER BY a.article_id, sp.score {order}) best
            ORDER BY score {order}, publication_date DESC LIMIT %(limit)s""", params)
        return {"as_of": as_of, "window": window, "source": src["key"] if src else "all", "direction": direction,
                "model_version": model, "items": _article_rows(rows)}
    return cached(("market_signals", tuple(sorted(params.items())), direction), load)
