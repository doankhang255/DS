"""Dữ liệu tra cứu nhỏ, giữ trong bộ nhớ (cache 10 phút): nguồn, công ty, model đang hiển thị, ngày cuối có dữ liệu.

Mã -> công ty theo thứ tự: (1) mã chính companies.symbol; (2) mã trong company_symbols còn hiệu lực;
(3) khoảng hiệu lực mới nhất trong company_symbols. VD SIC -> ANI; MSC từng thuộc 2 công ty -> công ty sau.
"""

from __future__ import annotations

from datetime import date

from . import db
from .cache import cached
from .config import get_settings
from .errors import ApiError
from .params import short_key
from .textnorm import fold


# ---------------------------------------------------------------- bảng tra cứu nhỏ (1 vòng đi-về tới Neon cho cả 4)

def _core() -> dict:
    def load() -> dict:
        sources_rows, stats_rows, settings_rows, model_rows = db.fetch_batch([
            ("SELECT source_id, domain, display_name FROM sources ORDER BY source_id", None),
            ("""SELECT source_id, count(*) AS n_articles,
                       min(publication_date)::date AS min_date, max(publication_date)::date AS max_date
                FROM articles GROUP BY source_id""", None),
            ("SELECT key, value FROM app_settings", None),
            ("""SELECT model_version, count(*) AS n_pairs, max(scored_at) AS scored_at, count(level) AS n_levels
                FROM sentiment_predictions GROUP BY model_version ORDER BY max(scored_at) DESC""", None),
        ])
        return {"sources": [{**r, "key": r["domain"], "short_key": short_key(r["domain"])} for r in sources_rows],
                "source_stats": {r["source_id"]: r for r in stats_rows},
                "settings": {r["key"]: r["value"] for r in settings_rows}, "models": model_rows}
    return cached("lookups_core", load)


def sources() -> list[dict]:
    return _core()["sources"]


def source_stats() -> dict[int, dict]:
    """Số bài, ngày đầu, ngày cuối của từng nguồn (quét bảng articles: cache)."""
    return _core()["source_stats"]


def resolve_source(value: str | None) -> dict | None:
    """'all' / None -> None. Nhận domain (vietstock.vn) hoặc khoá ngắn (vietstock)."""
    if value in (None, "", "all"):
        return None
    for src in sources():
        if value in (src["domain"], src["short_key"]):
            return src
    raise ApiError(422, "invalid_params", f"Nguồn không có trong database: {value}")


def settings_table() -> dict[str, str]:
    return _core()["settings"]


def data_through(source: dict | None = None) -> date:
    """Ngày cuối có dữ liệu: của nguồn đang chọn, hoặc của cả kho."""
    if source is not None:
        stats = source_stats().get(source["source_id"])
        if stats and stats["max_date"]:
            return stats["max_date"]
    value = settings_table().get("data_through")
    if value:
        return date.fromisoformat(value)
    maxes = [s["max_date"] for s in source_stats().values() if s["max_date"]]
    return max(maxes) if maxes else date.today()


# ---------------------------------------------------------------- model sentiment

def models() -> list[dict]:
    return _core()["models"]


def active_model() -> str | None:
    """ACTIVE_MODEL_VERSION (biến môi trường) > app_settings.active_model_version > model chấm gần nhất."""
    forced = get_settings().active_model_version
    if forced:
        return None if forced.lower() == "none" else forced
    available = {m["model_version"] for m in models()}
    configured = settings_table().get("active_model_version")
    if configured and configured in available:
        return configured
    return models()[0]["model_version"] if models() else None


def model_has_levels(model: str | None) -> bool:
    """Model ghi sẵn cột level cho mọi cặp (model 5 mức): lọc thẳng sp.level, khỏi tính CASE từ label + confidence."""
    return any(m["model_version"] == model and m["n_pairs"] > 0 and m["n_levels"] == m["n_pairs"] for m in models())


# ---------------------------------------------------------------- công ty

def company_index() -> dict:
    def load() -> dict:
        companies, symbols, names = db.fetch_batch([(
            """SELECT c.company_id, c.symbol, c.organ_name, c.short_name, c.status, c.search_text,
                      coalesce(n.n_subject, 0) AS n_subject
               FROM companies c
               LEFT JOIN (SELECT company_id, count(*) AS n_subject FROM article_company
                          WHERE is_subject GROUP BY company_id) n USING (company_id)""", None),
            # valid_from = '-infinity' (không rõ ngày bắt đầu) -> None: Python date không biểu diễn được.
            ("""SELECT company_id, symbol, exchange, nullif(valid_from, '-infinity'::date) AS valid_from, valid_to
                FROM company_symbols ORDER BY company_id, valid_from""", None),
            ("""SELECT company_id, name, name_type, valid_from, valid_to
                FROM company_names ORDER BY company_id, name_type, name""", None)])
        by_id = {c["company_id"]: {**c, "symbols": [], "names": [], "exchange": None} for c in companies}
        for s in symbols:
            comp = by_id.get(s["company_id"])
            if comp is None:
                continue
            comp["symbols"].append(s)
            if s["symbol"] == comp["symbol"] and s["valid_to"] is None:
                comp["exchange"] = s["exchange"]
        for n in names:
            if n["company_id"] in by_id:
                by_id[n["company_id"]]["names"].append({**n, "folded": fold(n["name"])})
        return {"by_id": by_id, "by_symbol": {c["symbol"]: c for c in by_id.values()}, "symbols": symbols}
    return cached("company_index", load)


def resolve_symbol(symbol: str) -> dict:
    sym = symbol.strip().upper()
    index = company_index()
    if sym in index["by_symbol"]:
        return index["by_symbol"][sym]
    rows = [s for s in index["symbols"] if s["symbol"] == sym]
    if not rows:
        raise ApiError(404, "symbol_not_found", f"Không có mã {sym}.")
    current = [s for s in rows if s["valid_to"] is None]
    chosen = current[0] if current else max(rows, key=lambda s: (s["valid_to"], s["valid_from"] or date.min))
    return index["by_id"][chosen["company_id"]]


def search_companies(q: str, limit: int) -> list[dict]:
    """Mã khớp đúng trước, rồi mã bắt đầu bằng chuỗi gõ, rồi tên (bỏ dấu); trong cùng bậc: đang niêm yết,
    nhiều bài hơn đứng trước."""
    q_upper, q_fold = q.strip().upper(), fold(q)
    if not q_fold:
        return []
    results = []
    for comp in company_index()["by_id"].values():
        aliases = {s["symbol"] for s in comp["symbols"]} - {comp["symbol"]}
        matched_name = None
        if comp["symbol"] == q_upper:
            tier = 0
        elif q_upper in aliases:
            tier, matched_name = 1, f"mã cũ {q_upper}"
        elif comp["symbol"].startswith(q_upper) and len(q_upper) <= 3:
            tier = 2
        elif f" {q_fold}" in f" {comp['search_text']}":
            tier = 3
        elif q_fold in comp["search_text"]:
            tier = 4
        else:
            continue
        if tier >= 3:
            hit = next((n for n in comp["names"] if q_fold in n["folded"]), None)
            if hit and fold(hit["name"]) not in (fold(comp["organ_name"]), fold(comp["short_name"] or "")):
                matched_name = hit["name"]
        results.append((tier, comp["status"] != "listed", -comp["n_subject"], comp["symbol"], comp, matched_name))
    results.sort(key=lambda r: r[:4])
    return [{"symbol": c["symbol"], "organ_name": c["organ_name"], "short_name": c["short_name"],
             "exchange": c["exchange"], "status": c["status"], "n_articles": c["n_subject"],
             "matched_name": matched}
            for *_, c, matched in results[:limit]]
