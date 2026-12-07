"""Bổ sung cho mỗi bài trong danh sách: mã chủ thể, tên nguồn, tên mục."""

from __future__ import annotations

import psycopg

from .. import lookups
from ..params import TYPE_KEY_BY_VALUE, category_label


def article_items(conn: psycopg.Connection, rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    ids = [r["article_id"] for r in rows]
    subjects: dict[str, list[str]] = {}
    for r in conn.execute("""SELECT ac.article_id, c.symbol FROM article_company ac JOIN companies c USING (company_id)
                             WHERE ac.article_id = ANY(%(ids)s) AND ac.is_subject ORDER BY c.symbol""",
                          {"ids": ids}).fetchall():
        subjects.setdefault(r["article_id"], []).append(r["symbol"])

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
            "score": round(r["score"], 4) if r.get("score") is not None else None,
            "subjects": subjects.get(r["article_id"], []),
        })
    return items
