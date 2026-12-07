"""Đọc sapo của 1 bài từ Cloudflare R2 bằng DuckDB (chỉ /api/articles/{id} dùng).

File trên R2 (docs/ke_hoach_luu_tru_neon_r2.pdf, cách B): <R2_PREFIX>/<trang>/<YYYY-MM>.parquet, cột article_id,
link, content_hash, description, content; tháng theo publication_date giờ Việt Nam. File sắp theo article_id,
nên DuckDB chỉ đọc 1 nhóm dòng nhỏ chứ không tải cả file. Token R2 chỉ cần quyền Object Read.

Web không hiện toàn văn bài (bản quyền): hàm này chỉ trả description (sapo).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from datetime import datetime

from .config import get_settings
from .params import VN, short_key

_lock = threading.Lock()
_conn = None
_memo: OrderedDict[str, str | None] = OrderedDict()
_MEMO_MAX = 5000


def enabled() -> bool:
    return get_settings().r2_enabled


def _connection():
    global _conn
    if _conn is None:
        import duckdb

        s = get_settings()
        conn = duckdb.connect(config={"threads": 1, "memory_limit": "128MB"})
        conn.execute("INSTALL httpfs; LOAD httpfs;")
        conn.execute(f"SET http_timeout = {int(s.r2_timeout_ms)}")
        conn.execute("CREATE OR REPLACE SECRET r2 (TYPE r2, KEY_ID ?, SECRET ?, ACCOUNT_ID ?)",
                     [s.r2_access_key_id, s.r2_secret_access_key, s.r2_account_id])
        _conn = conn
    return _conn


def object_path(domain: str, published: datetime) -> str:
    s = get_settings()
    month = published.astimezone(VN).strftime("%Y-%m")
    return f"r2://{s.r2_bucket}/{s.r2_prefix.strip('/')}/{short_key(domain)}/{month}.parquet"


def snippet(article_id: str, domain: str, published: datetime) -> tuple[str | None, str]:
    """(sapo, trạng thái): ok / empty / disabled / unavailable. Lỗi R2 không làm hỏng cả response."""
    if not enabled():
        return None, "disabled"
    with _lock:
        if article_id in _memo:
            text = _memo[article_id]
            return text, "ok" if text else "empty"
        try:
            row = _connection().execute("SELECT description FROM read_parquet(?) WHERE article_id = ?",
                                        [object_path(domain, published), article_id]).fetchone()
        except Exception:
            return None, "unavailable"
        text = (row[0] or "").strip() if row else ""
        _memo[article_id] = text or None
        while len(_memo) > _MEMO_MAX:
            _memo.popitem(last=False)
    return (text, "ok") if text else (None, "empty")
