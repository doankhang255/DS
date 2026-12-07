"""Kết nối PostgreSQL (Neon) qua psycopg 3 + pool. Backend chỉ đọc.

Chuỗi pooled của Neon đi qua PgBouncer chế độ transaction, nên:
- tắt prepared statement (prepare_threshold=None);
- mọi cài đặt phiên đặt bằng set_config(..., true), chỉ sống trong giao dịch hiện tại.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from .config import get_settings
from .errors import ApiError

_pool: ConnectionPool | None = None


def open_pool() -> None:
    global _pool
    settings = get_settings()
    _pool = ConnectionPool(
        settings.database_url,
        min_size=settings.db_pool_min,
        max_size=settings.db_pool_max,
        open=False,
        max_idle=240,                      # Neon tự ngủ sau 5 phút; đóng kết nối rảnh trước đó
        check=ConnectionPool.check_connection,
        # Mặc định 300 giây: sau sự cố dài, lần thử lại có thể cách nhau cả phút nên DB bật lại rồi web vẫn lỗi.
        reconnect_timeout=settings.reconnect_timeout_s,
        kwargs={"connect_timeout": settings.connect_timeout_s, "prepare_threshold": None,
                "application_name": "finnews-web", "row_factory": dict_row},
    )
    _pool.open(wait=False)


def close_pool() -> None:
    if _pool is not None:
        _pool.close()


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    if _pool is None:
        raise RuntimeError("Pool chưa mở")
    settings = get_settings()
    try:
        with _pool.connection(timeout=settings.pool_timeout_s) as conn:
            conn.execute("SELECT set_config('statement_timeout', %s, true), set_config('TimeZone', %s, true)",
                         (f"{settings.statement_timeout_ms}ms", "Asia/Ho_Chi_Minh"))
            yield conn
    except PoolTimeout as exc:
        raise ApiError(503, "db_unavailable", "Database đang khởi động hoặc quá tải, thử lại sau ít giây.",
                       retry_after=5) from exc
    except psycopg.errors.UndefinedTable as exc:
        raise ApiError(503, "db_empty", "Database chưa có lược đồ hoặc chưa nạp dữ liệu.") from exc
    except psycopg.errors.QueryCanceled as exc:
        raise ApiError(503, "db_timeout", "Truy vấn quá lâu, hãy thu hẹp khoảng ngày hoặc thử lại.",
                       retry_after=5) from exc
    except psycopg.OperationalError as exc:
        raise ApiError(503, "db_unavailable", "Không kết nối được database, thử lại sau ít giây.",
                       retry_after=5) from exc


def fetch_all(sql: str, params: dict[str, Any] | None = None) -> list[dict]:
    with connection() as conn:
        return conn.execute(sql, params or {}).fetchall()


def fetch_one(sql: str, params: dict[str, Any] | None = None) -> dict | None:
    with connection() as conn:
        return conn.execute(sql, params or {}).fetchone()


def ping() -> float:
    """Thời gian (ms) chạy SELECT 1, cho /api/health?db=1."""
    import time

    started = time.perf_counter()
    fetch_one("SELECT 1 AS ok")
    return round((time.perf_counter() - started) * 1000, 1)
