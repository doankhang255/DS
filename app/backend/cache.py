"""Cache trong bộ nhớ có hạn dùng (TTL), tự xoá khi database có dữ liệu mới.

- Phiên bản dữ liệu = nội dung bảng app_settings (last_load_run, data_through, active_model_version, ...), hỏi lại tối
  đa 30 giây một lần. Loader / nút Cập nhật nạp xong thì last_load_run đổi: toàn bộ cache bị xoá, không phải đợi TTL.
- Cùng 1 khoá đang tính thì các request khác chờ kết quả (không tính trùng khi nhiều người mở web cùng lúc).
- Database lỗi tạm thời (503): trả bản cũ đã hết hạn nếu còn, thay vì lỗi.

Mỗi tiến trình một cache riêng; host miễn phí chỉ chạy 1 tiến trình nên không cần Redis.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

from .config import get_settings
from .errors import ApiError

log = logging.getLogger("finnews.cache")

_MAX_ENTRIES = 2000
_VERSION_EVERY_S = 30.0
_WAIT_S = 30.0

_store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()     # khoá -> (hạn dùng, giá trị); hết hạn vẫn giữ làm bản dự phòng
_inflight: dict[Any, threading.Event] = {}
_lock = threading.Lock()

_on_change: list[Callable[[], None]] = []       # chạy (trong luồng nền) sau khi cache bị xoá vì có dữ liệu mới
_version: tuple | None = None
_version_checked = 0.0
_version_lock = threading.Lock()


def data_version() -> tuple | None:
    return _version


def on_data_change(callback: Callable[[], None]) -> None:
    """Đăng ký hàm nạp sẵn: chạy nền ngay khi phát hiện dữ liệu mới, để người dùng đầu tiên không phải chờ."""
    _on_change.append(callback)


def _refresh_version() -> None:
    global _version, _version_checked
    now = time.monotonic()
    if now - _version_checked < _VERSION_EVERY_S or not _version_lock.acquire(blocking=False):
        return
    try:
        _version_checked = now          # lỗi thì cũng chờ tới kỳ sau, không hỏi dồn
        from . import db                # nhập muộn: db không phụ thuộc cache

        try:
            rows = db.fetch_all("SELECT key, value, updated_at FROM app_settings ORDER BY key")
        except Exception as exc:        # DB đang ngủ / lỗi: giữ cache hiện có
            log.warning("Không đọc được app_settings để kiểm tra phiên bản dữ liệu: %s", type(exc).__name__)
            return
        token = tuple((r["key"], r["value"], r["updated_at"]) for r in rows)
        if _version is not None and token != _version:
            log.info("Dữ liệu mới trên database: xoá cache")
            clear()
            for callback in _on_change:
                threading.Thread(target=callback, name="cache-warm", daemon=True).start()
        _version = token
    finally:
        _version_lock.release()


def cached(key: Any, compute: Callable[[], Any], ttl: int | None = None) -> Any:
    _refresh_version()
    ttl = get_settings().cache_ttl_seconds if ttl is None else ttl
    stale = None
    while True:
        now = time.monotonic()
        with _lock:
            hit = _store.get(key)
            if hit and hit[0] > now:
                _store.move_to_end(key)
                return hit[1]
            stale = hit
            waiting = _inflight.get(key)
            if waiting is None:
                _inflight[key] = threading.Event()
        if waiting is None:
            break                       # request này tự tính
        waiting.wait(_WAIT_S)           # request khác đang tính cùng khoá: chờ rồi đọc lại cache
        with _lock:
            if _inflight.get(key) is waiting:   # quá hạn chờ mà vẫn chưa xong: tính luôn, không treo mãi
                _inflight.pop(key, None)
                break
    try:
        value = compute()
        with _lock:
            _store[key] = (time.monotonic() + ttl, value)
            _store.move_to_end(key)
            while len(_store) > _MAX_ENTRIES:
                _store.popitem(last=False)
        return value
    except ApiError as exc:
        if exc.status == 503 and stale is not None:
            log.warning("Database lỗi (%s): trả bản cũ của %s", exc.code, key[0] if isinstance(key, tuple) else key)
            return stale[1]
        raise
    finally:                            # lưu xong mới đánh thức người chờ
        with _lock:
            event = _inflight.pop(key, None)
        if event is not None:
            event.set()


def clear() -> None:
    with _lock:
        _store.clear()
