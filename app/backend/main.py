"""FinNews Tracker: API chỉ đọc + trả web tĩnh trong app/web/.

    uvicorn app.backend.main:app --reload          # chạy ở máy, mở http://localhost:8000
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import cache, db, facts, lookups
from .config import WEB_DIR, get_settings
from .errors import ApiError, api_error_handler, validation_error_handler
from .routers import articles, companies, insights, meta, online_update, rankings


log = logging.getLogger("finnews")
if not log.handlers:                    # uvicorn chỉ cấu hình log của nó: gắn handler cho log của app (stderr)
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _warm_up() -> None:
    """Nạp sẵn bảng tra cứu + facts để người mở web đầu tiên không phải chờ (Neon vừa thức dậy thì mất 3-5 giây).
    Lỗi thì bỏ qua: request đầu tiên sẽ tự nạp và trả lỗi 503 gọn nếu database vẫn chưa sẵn sàng."""
    try:
        started = time.perf_counter()
        lookups.company_index()
        lookups.active_model()
        facts.get()
        log.info("Nạp sẵn xong sau %.1f giây", time.perf_counter() - started)
    except Exception as exc:
        log.warning("Nạp sẵn không xong (%s): sẽ nạp ở request đầu tiên", type(exc).__name__)


cache.on_data_change(_warm_up)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.open_pool()
    threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    yield
    db.close_pool()


app = FastAPI(title="FinNews Tracker API", version="1.0",
              description=("API chỉ đọc cho web FinNews: công ty, số tin theo nhãn, bài báo, xếp hạng mã, và nhóm "
                            "\"thông tin giao dịch\" (so với kỳ trước, đột biến lượng tin, độ rộng thị trường, mã biến động, "
                            "tin nổi bật). Mọi số liệu sentiment luôn kèm cỡ mẫu; mẫu nhỏ gắn `low_n` thay vì bị ẩn. "
                            "Ngày tính theo giờ Việt Nam (Asia/Ho_Chi_Minh); cửa sổ kết thúc ở ngày cuối có dữ liệu "
                            "(`as_of`)."),
              lifespan=lifespan)
app.add_exception_handler(ApiError, api_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    # Lỗi không lường trước: ghi log (chỉ loại lỗi + đường dẫn, không in tham số / chuỗi kết nối) và trả JSON cùng dạng
    # với các lỗi khác để web hiện thông báo thay vì "Internal Server Error".
    log.error("Lỗi không xử lý %s %s: %s", request.method, request.url.path, type(exc).__name__, exc_info=exc)
    return JSONResponse({"detail": {"code": "internal_error", "message": "Lỗi máy chủ, thử lại sau ít phút."}},
                        status_code=500, headers={"Cache-Control": "no-store"})

app.add_middleware(GZipMiddleware, minimum_size=1000)

settings = get_settings()
if settings.cors_list:
    # Chế độ github: web (có thể khác địa chỉ API) gửi POST + header Authorization / X-Update-Key.
    methods = ["GET", "POST"] if settings.update_mode == "github" else ["GET"]
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=methods, allow_headers=["*"],
                       max_age=3600)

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
    # /api/update cũng tính (khung tiến độ nút Cập nhật hỏi 3 giây/lần = 20 lần/phút, dưới mức 120).
    if path.startswith("/api/") and settings.rate_limit_per_minute > 0:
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
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if path.startswith("/api/"):
        cacheable = (request.method == "GET" and response.status_code == 200 and path != "/api/health"
                     and not path.startswith("/api/update"))
        response.headers.setdefault("Cache-Control", "public, max-age=60" if cacheable else "no-store")
    else:
        # Web tĩnh: không có header này trình duyệt tự giữ file JS cũ, sửa code xong người xem vẫn chạy bản cũ.
        # no-cache = luôn hỏi lại server (file không đổi thì server trả 304, rất nhẹ).
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


for module in (meta, companies, rankings, insights, articles):
    app.include_router(module.router, prefix="/api")
if settings.update_mode == "github":    # nút Cập nhật gọi GitHub Actions (ai cũng bấm được, trừ khi UPDATE_PUBLIC=0)
    app.include_router(online_update.router, prefix="/api")
else:
    @app.api_route("/api/update", methods=["GET", "POST"], include_in_schema=False)
    @app.api_route("/api/update/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
    def update_disabled(rest: str = ""):
        raise ApiError(404, "update_disabled", "Nút Cập nhật chưa bật: đặt UPDATE_GH_TOKEN + UPDATE_GH_REPO "
                       "để chạy trên GitHub Actions.")


@app.get("/api/{rest:path}", include_in_schema=False)
def api_not_found(rest: str):
    raise ApiError(404, "not_found", f"Không có endpoint /api/{rest}")


# Mount sau cùng để không che các đường /api.
if settings.serve_web and WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
