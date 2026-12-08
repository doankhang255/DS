"""FinNews Tracker: API chỉ đọc + trả web tĩnh trong app/web/.

    uvicorn app.backend.main:app --reload          # chạy ở máy, mở http://localhost:8000
"""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .config import WEB_DIR, get_settings
from .errors import ApiError, api_error_handler, validation_error_handler
from .routers import admin, articles, companies, meta, online_update, rankings


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.open_pool()
    yield
    db.close_pool()


app = FastAPI(title="FinNews Tracker API", version="1.0",
              description="API chỉ đọc cho web FinNews: công ty, số tin theo nhãn, bài báo, xếp hạng mã.",
              lifespan=lifespan)
app.add_exception_handler(ApiError, api_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)
app.add_middleware(GZipMiddleware, minimum_size=1000)

settings = get_settings()
if settings.cors_list:
    # Chế độ github: web (có thể khác địa chỉ API) gửi POST + header Authorization / X-Update-Key.
    methods = ["GET", "POST"] if settings.update_mode == "github" else ["GET"]
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=methods, allow_headers=["*"])

_hits: dict[str, list[float]] = {}
_hits_lock = threading.Lock()
_last_sweep = 0.0


def _client_ip(request: Request) -> str:
    # Không đọc X-Forwarded-For trực tiếp (client tự đặt được để lách giới hạn). Sau proxy của host,
    # chạy uvicorn với FORWARDED_ALLOW_IPS=<ip proxy> (hoặc "*" nếu proxy là đường vào duy nhất):
    # uvicorn sẽ tự đặt request.client = IP thật của người dùng.
    return request.client.host if request.client else "?"


@app.middleware("http")
async def limit_and_cache_headers(request: Request, call_next):
    global _last_sweep
    path = request.url.path
    # /api/admin ở chế độ Mac chỉ nhận request từ chính máy này: không tính giới hạn. Chế độ github ai cũng gọi được
    # nên vẫn tính (khung tiến độ hỏi 3 giây/lần = 20 lần/phút, dưới mức 120).
    local_admin = path.startswith("/api/admin/") and settings.update_mode == "local"
    if path.startswith("/api/") and not local_admin and settings.rate_limit_per_minute > 0:
        ip = _client_ip(request)
        now = time.monotonic()
        with _hits_lock:
            if now - _last_sweep > 60:          # dọn IP đã im lặng > 1 phút để bảng không phình mãi
                for key in [k for k, v in _hits.items() if now - v[-1] >= 60]:
                    del _hits[key]
                _last_sweep = now
            recent = [t for t in _hits.get(ip, ()) if now - t < 60]
            too_many = len(recent) >= settings.rate_limit_per_minute
            if not too_many:                    # request bị chặn không ghi lại: danh sách tối đa = giới hạn
                recent.append(now)
            _hits[ip] = recent
        if too_many:
            return JSONResponse({"detail": {"code": "rate_limited", "message": "Quá nhiều yêu cầu, thử lại sau."}},
                                status_code=429, headers={"Retry-After": "30", "Cache-Control": "no-store"})
    response = await call_next(request)
    if path.startswith("/api/"):
        cacheable = (request.method == "GET" and response.status_code == 200 and path != "/api/health"
                     and not path.startswith("/api/admin/"))
        response.headers.setdefault("Cache-Control", "public, max-age=60" if cacheable else "no-store")
    else:
        # Web tĩnh: không có header này trình duyệt tự giữ file JS cũ, sửa code xong người xem vẫn chạy bản cũ.
        # no-cache = luôn hỏi lại server (file không đổi thì server trả 304, rất nhẹ).
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


for module in (meta, companies, rankings, articles):
    app.include_router(module.router, prefix="/api")
if settings.update_mode == "local":     # nút Cập nhật chạy pipeline trên máy có repo + dữ liệu (ENABLE_UPDATE=1)
    app.include_router(admin.router, prefix="/api")
elif settings.update_mode == "github":  # nút Cập nhật gọi GitHub Actions (ai cũng bấm được, trừ khi UPDATE_PUBLIC=0)
    app.include_router(online_update.router, prefix="/api")
else:
    @app.api_route("/api/admin/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
    def update_disabled(rest: str):
        raise ApiError(404, "update_disabled", "Nút Cập nhật chưa bật: chạy backend trên máy có dữ liệu với ENABLE_UPDATE=1, "
                       "hoặc đặt UPDATE_GH_TOKEN + UPDATE_GH_REPO để chạy trên GitHub Actions.")


@app.get("/api/{rest:path}", include_in_schema=False)
def api_not_found(rest: str):
    raise ApiError(404, "not_found", f"Không có endpoint /api/{rest}")


# Mount sau cùng để không che các đường /api.
if settings.serve_web and WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
