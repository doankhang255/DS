"""Bổ sung cho mỗi bài trong danh sách: mã chủ thể, tên nguồn, tên mục."""

from __future__ import annotations

import psycopg

from .. import lookups
from ..config import get_settings
from ..params import TYPE_KEY_BY_VALUE, category_label
from ..sql import level_sql


def article_items(conn: psycopg.Connection, rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    ids = [r["article_id"] for r in rows]
    subjects: dict[str, list[str]] = {}
    levels: dict[str, dict[str, str | None]] = {}
    model = lookups.active_model()
    for r in conn.execute(f"""SELECT ac.article_id, c.symbol, {level_sql("sp")} AS level
                              FROM article_company ac JOIN companies c USING (company_id)
                              LEFT JOIN sentiment_predictions sp
                                     ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
                                    AND sp.model_version = %(model)s::varchar
                              WHERE ac.article_id = ANY(%(ids)s) AND ac.is_subject ORDER BY c.symbol""",
                          {"ids": ids, "model": model,
                           "strong": get_settings().sentiment_strong_threshold}).fetchall():
        subjects.setdefault(r["article_id"], []).append(r["symbol"])
        levels.setdefault(r["article_id"], {})[r["symbol"]] = r["level"]

    sources = {s["source_id"]: s for s in lookups.sources()}
    items = []
    for r in rows:
        src = sources[r["source_id"]]
        items.append({
            "article_id": r["article_id"], "title": r["title"], "link": r["link"],
            "source": src["key"], "source_name": src["display_name"],
            "category": r["category"], "category_label": category_label(r["category"]),
            "publication_date": r["publication_date"],
            "article_type": TYPE_KEY_BY_VALUE.get(r["article_type"]),
            "is_subject": r.get("is_subject"),
            "label": r.get("label"),
            "level": r.get("level"),
            "score": round(r["score"], 4) if r.get("score") is not None else None,
            "subjects": subjects.get(r["article_id"], []),
            "subject_levels": levels.get(r["article_id"], {}) if model else {},
        })
    return items
