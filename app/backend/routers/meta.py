"""/api/health và /api/meta."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from .. import db, lookups, r2
from ..cache import cached
from ..config import get_settings
from ..params import ARTICLE_TYPES, LABELS, TYPE_KEY_BY_VALUE
from ..schemas import HealthOut, MetaOut
from .admin import is_local_request

router = APIRouter(tags=["chung"])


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
        type_rows = db.fetch_all("SELECT article_type, count(*) AS n FROM articles GROUP BY article_type")
        by_type = {TYPE_KEY_BY_VALUE.get(r["article_type"]): r["n"] for r in type_rows}
        last_load = db.fetch_one("""SELECT run_id, finished_at, n_new_articles, n_updated, n_deleted, n_scored
                                    FROM pipeline_runs WHERE kind = 'load' AND status = 'success'
                                    ORDER BY run_id DESC LIMIT 1""")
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
        }
    # can_update không nằm trong cache: tuỳ máy gọi (nút Cập nhật chỉ hiện khi mở web ngay trên máy chạy backend).
    settings = get_settings()
    can_update = settings.update_mode == "local" and is_local_request(request)
    # "github": update_public = ai cũng thấy nút; không thì web hỏi /api/admin/session bằng token admin rồi mới hiện.
    update_mode = "local" if can_update else ("github" if settings.update_mode == "github" else None)
    update_public = update_mode == "github" and settings.update_public
    return {**cached("meta", load), "can_update": can_update, "update_mode": update_mode, "update_public": update_public}
