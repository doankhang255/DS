"""Đoạn SQL dùng chung.

PAIRS_CTE: các bài của 1 công ty trong khoảng ngày, kèm nhãn của model đang hiển thị (CTE tên "pairs").
- Mặc định chỉ lấy cặp công ty chủ thể (is_subject); mentions=true thì lấy cả bài chỉ nhắc qua.
- Mỗi bài tính 1 lần (khoá chính article_company là (article_id, company_id)); không gom tin trùng giữa các báo.
- Model NULL (chưa có điểm) thì label/score NULL: mọi cặp tính là chưa chấm.
- level: 5 mức. Model 5 mức: lấy cột level trên Neon; model 3 lớp: tính từ label + confidence với ngưỡng
  %(strong)s (config.sentiment_strong_threshold).
"""


def level_sql(alias: str = "sp") -> str:
    """Biểu thức 5 mức của sentiment_predictions (alias). Model 5 mức: cột level do model chọn. Model 3 lớp (level
    NULL): tính từ label / confidence với ngưỡng %(strong)s. Cần tham số %(strong)s."""
    return f"""CASE
    WHEN {alias}.label IS NULL THEN NULL
    WHEN {alias}.level IS NOT NULL THEN {alias}.level::text
    WHEN {alias}.label = 'neutral' THEN 'neutral'
    WHEN {alias}.label = 'positive' AND {alias}.confidence >= %(strong)s THEN 'positive'
    WHEN {alias}.label = 'positive' THEN 'positive-neutral'
    WHEN {alias}.confidence >= %(strong)s THEN 'negative'
    ELSE 'neutral-negative'
  END"""


PAIRS_CTE = """
pairs AS (
  SELECT a.article_id, a.title, a.link, a.source_id, a.category, a.article_type, a.publication_date,
         ac.is_subject, sp.label::text AS label, sp.score, sp.confidence,
         {level} AS level
  FROM article_company ac
  JOIN articles a ON a.article_id = ac.article_id
  LEFT JOIN sentiment_predictions sp
         ON sp.article_id = ac.article_id AND sp.company_id = ac.company_id
        AND sp.model_version = %(model)s::varchar
  WHERE ac.company_id = %(cid)s
    AND (ac.is_subject OR %(mentions)s)
    AND a.publication_date >= %(t0)s AND a.publication_date < %(t1)s
    AND (%(sid)s::smallint IS NULL OR a.source_id = %(sid)s)
)""".replace("{level}", level_sql("sp"))

LABEL_FILTER = "(%(label)s::text IS NULL OR coalesce(label, 'unscored') = %(label)s)"
LEVEL_FILTER = "(%(level)s::text IS NULL OR coalesce(level, 'unscored') = %(level)s)"

ARTICLE_SORTS = {
    "date_desc": "publication_date DESC, article_id",
    "date_asc": "publication_date ASC, article_id",
    "score_desc": "score DESC NULLS LAST, publication_date DESC, article_id",
    "score_asc": "score ASC NULLS LAST, publication_date DESC, article_id",
}


def like_pattern(folded: str) -> str:
    escaped = folded.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"
