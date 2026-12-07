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

    # Nút "Cập nhật" (crawl -> làm sạch -> gắn mã -> R2 -> Neon). Chỉ bật khi backend chạy trên máy có repo + dữ liệu,
    # không bật trên host web. Bật thì có /api/admin/update, chỉ nhận request từ chính máy đó (localhost).
    enable_update: bool = False

    @property
    def r2_enabled(self) -> bool:
        return all([self.r2_account_id, self.r2_access_key_id, self.r2_secret_access_key, self.r2_bucket])

    @property
    def cors_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
