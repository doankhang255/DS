"""Kết nối PostgreSQL (Neon) qua psycopg 3 + pool. Backend chỉ đọc.

Chuỗi pooled của Neon đi qua PgBouncer chế độ transaction, nên:
- tắt prepared statement (prepare_threshold=None);
- không đặt được cài đặt phiên (cả tham số `options` lúc kết nối cũng bị từ chối): statement_timeout / TimeZone đặt bằng
  set_config(..., true), chỉ sống trong giao dịch ngầm hiện tại.

Mỗi vòng đi-về tới Neon mất ~50 ms, nên kết nối chạy autocommit và mỗi lệnh (hoặc cả nhóm lệnh của batch) gửi trong 1
pipeline: set_config + câu truy vấn đi cùng 1 gói, 1 lần Sync = 1 giao dịch ngầm = 1 vòng đi-về. (Cách cũ: kiểm tra
kết nối + set_config + truy vấn + COMMIT = 4-5 vòng, ~280 ms cho cả câu `SELECT 1`.)
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from .config import get_settings
from .errors import ApiError

log = logging.getLogger("finnews.db")

_pool: ConnectionPool | None = None
_FRESH_S = 20.0     # kết nối vừa dùng trong 20 giây coi là còn sống, khỏi kiểm tra lại (kiểm tra = thêm 1 vòng đi-về)


def _check(conn: psycopg.Connection) -> None:
    """Kiểm tra kết nối đã nằm rảnh lâu còn dùng được không."""
    if time.monotonic() - getattr(conn, "finnews_last_used", 0.0) >= _FRESH_S:
        ConnectionPool.check_connection(conn)


def open_pool() -> None:
    """Mở nhóm kết nối tới Neon."""
    global _pool
    settings = get_settings()
    _pool = ConnectionPool(
        settings.database_url,
        min_size=settings.db_pool_min,
        max_size=settings.db_pool_max,
        open=False,
        max_idle=240,
        check=_check,
        reconnect_timeout=settings.reconnect_timeout_s,
        kwargs={"connect_timeout": settings.connect_timeout_s, "prepare_threshold": None,
                "application_name": "finnews-web", "row_factory": dict_row, "autocommit": True},
    )
    _pool.open(wait=False)


def close_pool() -> None:
    """Đóng nhóm kết nối."""
    if _pool is not None:
        _pool.close()


_SET = "SELECT set_config('statement_timeout', %s, true), set_config('TimeZone', 'Asia/Ho_Chi_Minh', true)"


class Session:
    """1 kết nối đã lấy từ pool. execute() = 1 lệnh; batch() = nhiều lệnh độc lập trong 1 vòng đi-về."""

    def __init__(self, conn: psycopg.Connection, timeout_ms: int):
        """Giữ 1 kết nối và giới hạn thời gian truy vấn."""
        self._conn = conn
        self._timeout = f"{timeout_ms}ms"

    def batch(self, queries: Sequence[tuple[str, dict[str, Any] | None]]) -> list[list[dict]]:
        """Gửi nhiều câu SQL trong 1 lượt đi-về, để nhanh hơn."""
        conn = self._conn
        with conn.pipeline():
            conn.execute(_SET, (self._timeout,))
            cursors = [conn.execute(sql, params or {}) for sql, params in queries]
        return [cur.fetchall() for cur in cursors]

    def all(self, sql: str, params: dict[str, Any] | None = None) -> list[dict]:
        """Chạy 1 câu SQL, trả mọi dòng."""
        return self.batch([(sql, params)])[0]

    def one(self, sql: str, params: dict[str, Any] | None = None) -> dict | None:
        """Chạy 1 câu SQL, trả dòng đầu."""
        rows = self.all(sql, params)
        return rows[0] if rows else None


@contextmanager
def connection() -> Iterator[Session]:
    """Mượn kết nối; đổi lỗi database thành lỗi 503 dễ hiểu."""
    if _pool is None:
        raise RuntimeError("Pool chưa mở")
    settings = get_settings()
    try:
        with _pool.connection(timeout=settings.pool_timeout_s) as conn:
            try:
                yield Session(conn, settings.statement_timeout_ms)
            finally:
                conn.finnews_last_used = time.monotonic()
    except PoolTimeout as exc:
        raise ApiError(503, "db_unavailable", "Database đang khởi động hoặc quá tải, thử lại sau ít giây.",
                       retry_after=5) from exc
    except psycopg.errors.UndefinedTable as exc:
        raise ApiError(503, "db_empty", "Database chưa có lược đồ hoặc chưa nạp dữ liệu.") from exc
    except psycopg.errors.QueryCanceled as exc:
        raise ApiError(503, "db_timeout", "Truy vấn quá lâu, hãy thu hẹp khoảng ngày hoặc thử lại.",
                       retry_after=5) from exc
    except psycopg.OperationalError as exc:
        log.warning("Mất kết nối database: %s", type(exc).__name__)
        raise ApiError(503, "db_unavailable", "Không kết nối được database, thử lại sau ít giây.",
                       retry_after=5) from exc


def fetch_all(sql: str, params: dict[str, Any] | None = None) -> list[dict]:
    """Lấy mọi dòng của 1 truy vấn."""
    with connection() as session:
        return session.all(sql, params)


def fetch_one(sql: str, params: dict[str, Any] | None = None) -> dict | None:
    """Lấy 1 dòng của truy vấn."""
    with connection() as session:
        return session.one(sql, params)


def fetch_batch(queries: Sequence[tuple[str, dict[str, Any] | None]]) -> list[list[dict]]:
    """Chạy nhiều truy vấn trong 1 lượt."""
    with connection() as session:
        return session.batch(queries)


def ping() -> float:
    """Đo thời gian phản hồi của database."""
    started = time.perf_counter()
    fetch_one("SELECT 1 AS ok")
    return round((time.perf_counter() - started) * 1000, 1)
