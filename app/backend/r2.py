"""Đọc sapo của 1 bài từ Cloudflare R2 bằng DuckDB (chỉ /api/articles/{id} dùng).

File trên R2 (docs/ke_hoach_luu_tru_neon_r2.pdf, cách B): <R2_PREFIX>/<trang>/<YYYY-MM>.parquet, cột article_id,
link, content_hash, description, content; tháng theo publication_date giờ Việt Nam. File sắp theo article_id,
nên DuckDB chỉ đọc 1 nhóm dòng nhỏ chứ không tải cả file. Token R2 chỉ cần quyền Object Read.

Web không hiện toàn văn bài (bản quyền): hàm này chỉ trả description (sapo).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime

from .config import get_settings
from .params import VN, short_key

log = logging.getLogger("finnews.r2")
_lock = threading.Lock()                # chỉ giữ khi đụng tới _memo / _conn, không giữ khi chờ mạng
_conn = None
_memo: OrderedDict[str, str | None] = OrderedDict()
_MEMO_MAX = 5000
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="r2")
_down_until = 0.0                       # R2 vừa lỗi / quá hạn: tới mốc này không gọi nữa, trả "unavailable" ngay
_DOWN_FOR_S = 30.0


def enabled() -> bool:
    return get_settings().r2_enabled


def _connection():
    global _conn
    with _lock:
        if _conn is None:
            import duckdb

            s = get_settings()
            conn = duckdb.connect(config={"threads": 1, "memory_limit": "128MB"})
            conn.execute("INSTALL httpfs; LOAD httpfs;")
            # http_timeout của DuckDB tính bằng GIÂY (r2_timeout_ms trước đây bị truyền thẳng: 8000 ms thành 8000 giây).
            conn.execute(f"SET http_timeout = {max(1, math.ceil(s.r2_timeout_ms / 1000))}")
            conn.execute("SET http_retries = 1")
            conn.execute("CREATE OR REPLACE SECRET r2 (TYPE r2, KEY_ID ?, SECRET ?, ACCOUNT_ID ?)",
                         [s.r2_access_key_id, s.r2_secret_access_key, s.r2_account_id])
            _conn = conn
        return _conn


def object_path(domain: str, published: datetime) -> str:
    s = get_settings()
    month = published.astimezone(VN).strftime("%Y-%m")
    return f"r2://{s.r2_bucket}/{s.r2_prefix.strip('/')}/{short_key(domain)}/{month}.parquet"


def _read(article_id: str, path: str) -> str:
    """Chạy trong luồng riêng; mỗi lần 1 cursor (kết nối DuckDB dùng chung không an toàn khi nhiều luồng)."""
    cursor = _connection().cursor()
    try:
        row = cursor.execute("SELECT description FROM read_parquet(?) WHERE article_id = ?",
                             [path, article_id]).fetchone()
        return (row[0] or "").strip() if row else ""
    finally:
        cursor.close()


def snippet(article_id: str, domain: str, published: datetime) -> tuple[str | None, str]:
    """(sapo, trạng thái): ok / empty / disabled / unavailable. Lỗi R2 không làm hỏng cả response: quá hạn hoặc lỗi
    thì trả unavailable ngay, 30 giây sau mới thử lại (không để mỗi lần mở bài lại chờ hết hạn mạng)."""
    global _down_until
    if not enabled():
        return None, "disabled"
    with _lock:
        if article_id in _memo:
            text = _memo[article_id]
            return text, "ok" if text else "empty"
    if time.monotonic() < _down_until:
        return None, "unavailable"
    path = object_path(domain, published)
    future = _pool.submit(_read, article_id, path)
    try:
        text = future.result(timeout=get_settings().r2_timeout_ms / 1000 + 2)
    except FutureTimeout:
        _down_until = time.monotonic() + _DOWN_FOR_S
        log.warning("R2 quá hạn khi đọc sapo (%s)", path.rsplit("/", 1)[-1])
        return None, "unavailable"
    except Exception as exc:                # tệp tháng chưa có trên R2, mất mạng, sai khoá: không lộ chi tiết ra ngoài
        if "No files found" not in str(exc) and "404" not in str(exc):
            _down_until = time.monotonic() + _DOWN_FOR_S
        log.warning("R2 lỗi khi đọc sapo: %s", type(exc).__name__)
        return None, "unavailable"
    with _lock:
        _memo[article_id] = text or None
        while len(_memo) > _MEMO_MAX:
            _memo.popitem(last=False)
    return (text, "ok") if text else (None, "empty")
