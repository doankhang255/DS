"""Cấu hình backend, đọc từ biến môi trường (và file .env ở gốc repo nếu có).

Biến môi trường luôn thắng giá trị trong .env, nên khi chạy thử ở máy có thể đặt
DATABASE_URL=postgresql:///finnews_dev mà không phải sửa .env.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "app" / "web"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # Chuỗi pooled của Neon (có -pooler), nên dùng role chỉ đọc web_reader.
    database_url: str
    db_pool_min: int = 1
    db_pool_max: int = 5
    statement_timeout_ms: int = 8000
    connect_timeout_s: int = 10
    pool_timeout_s: int = 10                # chờ tối đa để lấy kết nối; quá thì trả 503 (Neon thức dậy ~1-5 giây)
    reconnect_timeout_s: int = 30           # DB mất: pool thử lại giãn dần 1, 2, 4... giây, tối đa trong 30 giây

    # Model sentiment đang hiển thị. Bỏ trống: đọc app_settings.active_model_version, rồi model chấm gần nhất.
    # "none": tắt sentiment trên web (để thử giao diện khi chưa có điểm).
    active_model_version: str | None = None
    # 5 mức sentiment (docs/ke_hoach_sentiment_5_muc.pdf): model chọn positive / negative với xác suất >= ngưỡng này là
    # mức rõ (Tích cực / Tiêu cực), dưới ngưỡng là mức "hơi". Chỉ ảnh hưởng hiển thị: không chấm lại, không đổi Neon.
    sentiment_strong_threshold: float = 0.8

    cache_ttl_seconds: int = 600
    rate_limit_per_minute: int = 120        # 0 = tắt
    cors_origins: str = ""                  # VD "http://localhost:5500,https://finnews.pages.dev"
    serve_web: bool = True                  # FastAPI trả luôn app/web/ ở "/"

    # Cloudflare R2 (chỉ đọc sapo cho /api/articles/{id}). Thiếu một biến thì tắt phần này.
    r2_account_id: str | None = None
    r2_access_key_id: str | None = None
    r2_secret_access_key: str | None = None
    r2_bucket: str | None = None
    r2_prefix: str = "content/v1"
    r2_timeout_ms: int = 8000

    # Nút "Cập nhật" (crawl -> làm sạch -> gắn mã -> chấm -> R2 -> Neon) chạy trên GitHub Actions
    # (routers/online_update.py): ai mở web cũng bấm được. Bật khi có UPDATE_GH_TOKEN + UPDATE_GH_REPO.
    update_gh_token: str | None = None      # token fine-grained: chỉ repo này, quyền Actions = Read and write
    update_gh_repo: str | None = None       # "owner/tên-repo"
    # Khách bấm được (mặc định): chạy cả 4 trang, chạy thật; mỗi lần cách nhau ít nhất update_cooldown_minutes; chỉ người
    # bấm (trên trình duyệt đó) hoặc admin mới huỷ được. UPDATE_PUBLIC=0: chỉ admin đã đăng nhập mới thấy nút.
    update_public: bool = True
    update_cooldown_minutes: int = 30       # tính từ lúc lần chạy thật gần nhất kết thúc (xong, lỗi hay huỷ); admin không bị chặn
    # Admin (đăng nhập ở quan-tri.html): chọn từng trang, chạy thử, huỷ mọi lần chạy, không phải chờ.
    admin_password_hash: str | None = None  # tạo bằng: python -m app.backend.auth (không lưu mật khẩu gốc)
    update_gh_workflow: str = "update.yml"
    update_gh_ref: str = "main"
    update_gh_api: str = "https://api.github.com"
    admin_token_hours: int = 168            # đăng nhập 1 lần dùng 7 ngày; đổi mật khẩu thì mọi phiên cũ hết hạn
    run_stale_minutes: int = 5              # running mà không có nhịp tim chừng này phút = máy chạy đã chết
    run_queue_minutes: int = 10             # bấm nút xong mà chừng này phút chưa thấy lần chạy trên Neon = báo lỗi

    @property
    def r2_enabled(self) -> bool:
        """Cho biết đã cấu hình đủ R2 chưa."""
        return all([self.r2_account_id, self.r2_access_key_id, self.r2_secret_access_key, self.r2_bucket])

    @property
    def update_mode(self) -> str | None:
        """Cho biết nút Cập nhật có được bật không."""
        if self.update_gh_token and self.update_gh_repo and (self.update_public or self.admin_password_hash):
            return "github"
        return None

    @property
    def cors_list(self) -> list[str]:
        """Danh sách địa chỉ web được phép gọi API."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Đọc cấu hình từ biến môi trường."""
    return Settings()
