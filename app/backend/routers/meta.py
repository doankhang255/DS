"""/api/health và /api/meta."""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import APIRouter, Query, Request

from .. import db, lookups, r2
from ..cache import cached
from ..config import get_settings
from ..params import ARTICLE_TYPES, LABELS, LEVELS, TYPE_KEY_BY_VALUE
from ..schemas import HealthOut, MetaOut

router = APIRouter(tags=["chung"])

LOOPBACK_IPS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local_request(request: Request) -> bool:
    """Mở web ngay trên máy chạy backend, bằng địa chỉ localhost.

    - IP người gửi là loopback;
    - Host là localhost / 127.0.0.1 / ::1: chặn DNS rebinding (tên miền lạ trỏ về 127.0.0.1);
    - có Origin thì phải cùng Host.
    """
    if not request.client or request.client.host not in LOOPBACK_IPS:
        return False
    host = request.headers.get("host", "")
    try:
        if urlsplit(f"//{host}").hostname not in LOCAL_HOSTS:
            return False
    except ValueError:
        return False
    origin = request.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == host


@router.get("/health", response_model=HealthOut, summary="Kiểm tra server sống")
def health(check_db: bool = Query(False, alias="db", description="1 = chạy SELECT 1 (đánh thức Neon)")):
    """Không có ?db=1 thì không chạm database, để host gọi định kỳ mà Neon vẫn ngủ được."""
    if not check_db:
        return {"status": "ok"}
    return {"status": "ok", "db": "ok", "db_ms": db.ping()}


@router.get("/meta", response_model=MetaOut, summary="Thông tin chung cho mọi trang")
def meta(request: Request):
    """Ngày cuối có dữ liệu, các nguồn, loại bài, model đang hiển thị và các tính năng đang bật."""
    def load() -> dict:
        stats = lookups.source_stats()
        sources = [{"key": s["domain"], "short_key": s["short_key"], "name": s["display_name"],
                    "n_articles": stats.get(s["source_id"], {}).get("n_articles", 0),
                    "min_date": stats.get(s["source_id"], {}).get("min_date"),
                    "max_date": stats.get(s["source_id"], {}).get("max_date")}
                   for s in lookups.sources()]
        sources.sort(key=lambda s: -s["n_articles"])
        type_rows, last_loads = db.fetch_batch([
            ("SELECT article_type, count(*) AS n FROM articles GROUP BY article_type", None),
            ("""SELECT run_id, finished_at, n_new_articles, n_updated, n_deleted, n_scored
                FROM pipeline_runs WHERE kind = 'load' AND status = 'success'
                ORDER BY run_id DESC LIMIT 1""", None)])
        by_type = {TYPE_KEY_BY_VALUE.get(r["article_type"]): r["n"] for r in type_rows}
        last_load = last_loads[0] if last_loads else None
        model_version = lookups.active_model()
        model = next(({"version": m["model_version"], "n_pairs": m["n_pairs"], "scored_at": m["scored_at"]}
                      for m in lookups.models() if m["model_version"] == model_version), None)
        return {
            "data_through": lookups.data_through(),
            "last_load": last_load,
            "n_articles": sum(s["n_articles"] for s in sources),
            "n_unprocessed": by_type.get(None, 0),
            "model": model,
            "features": {"sentiment": model is not None, "snippet": r2.enabled()},
            "sources": sources,
            "article_types": [{"key": t["key"], "name": t["name"], "is_equity": t["is_equity"],
                               "n_articles": by_type.get(t["key"], 0)} for t in ARTICLE_TYPES],
            "labels": LABELS,
            "levels": LEVELS,
        }
    # local_view không nằm trong cache: tuỳ máy gọi (mở web ngay trên máy chạy backend thì hiện thêm 2 loại tin kỹ thuật).
    # update_mode "github": update_public = ai cũng thấy nút; không thì web hỏi /api/update/session bằng token admin.
    settings = get_settings()
    update_mode = settings.update_mode
    return {**cached("meta", load), "strong_threshold": settings.sentiment_strong_threshold, "local_view": is_local_request(request), "update_mode": update_mode,
            "update_public": update_mode == "github" and settings.update_public}
