"""Cache trong bộ nhớ có hạn dùng (TTL). Dữ liệu chỉ đổi khi loader chạy, nên 10 phút là đủ an toàn.

Mỗi tiến trình một cache riêng; host miễn phí chỉ chạy 1 tiến trình nên không cần Redis.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Callable

from .config import get_settings

_MAX_ENTRIES = 2000
_store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
_lock = threading.Lock()


def cached(key: Any, compute: Callable[[], Any], ttl: int | None = None) -> Any:
    ttl = get_settings().cache_ttl_seconds if ttl is None else ttl
    now = time.monotonic()
    with _lock:
        hit = _store.get(key)
        if hit and hit[0] > now:
            _store.move_to_end(key)
            return hit[1]
    value = compute()
    with _lock:
        _store[key] = (now + ttl, value)
        _store.move_to_end(key)
        while len(_store) > _MAX_ENTRIES:
            _store.popitem(last=False)
    return value


def clear() -> None:
    with _lock:
        _store.clear()
