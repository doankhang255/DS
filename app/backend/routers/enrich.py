"""Bổ sung cho mỗi bài trong danh sách: mã chủ thể + mức của từng mã (lấy ngay trong câu truy vấn trang, không tốn thêm
vòng đi-về tới database), tên nguồn, tên mục."""

from __future__ import annotations

from .. import lookups
from ..params import TYPE_KEY_BY_VALUE, category_label
from ..sql import level_sql


def with_subjects(page_sql: str, order_by: str) -> str:
    """Bọc câu truy vấn 1 trang bài (cột article_id, ...) để mỗi dòng kèm `subj` = [[mã, mức], ...] của các công ty chủ thể.
    order_by: sắp xếp lại ở ngoài (bọc làm mất thứ tự), chỉ dùng tên cột của trang. Cần tham số %(model)s, %(strong)s."""
    return f"""SELECT p.*, s.subj FROM ({page_sql}) p
    LEFT JOIN LATERAL (
      SELECT json_agg(json_build_array(c.symbol, {level_sql("sp")}) ORDER BY c.symbol) AS subj
      FROM article_company ac JOIN companies c ON c.company_id = ac.company_id
      LEFT JOIN sentiment_predictions sp
             ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
            AND sp.model_version = %(model)s::varchar
      WHERE ac.article_id = p.article_id AND ac.is_subject) s ON true
    ORDER BY {order_by}"""


def article_items(rows: list[dict], has_model: bool | None = None) -> list[dict]:
    """rows: kết quả with_subjects(...). has_model: có model sentiment đang hiển thị (không: subject_levels rỗng)."""
    if not rows:
        return []
    if has_model is None:
        has_model = lookups.active_model() is not None
    sources = {s["source_id"]: s for s in lookups.sources()}
    items = []
    for r in rows:
        src = sources[r["source_id"]]
        subj = r.get("subj") or []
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
            "subjects": [symbol for symbol, _ in subj],
            "subject_levels": {symbol: level for symbol, level in subj} if has_model else {},
        })
    return items
