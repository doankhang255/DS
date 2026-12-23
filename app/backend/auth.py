"""Đăng nhập admin cho nút Cập nhật chạy trên GitHub (chế độ "github", xem config.update_mode).

- Server chỉ giữ bản băm scrypt của mật khẩu (ADMIN_PASSWORD_HASH), không giữ mật khẩu gốc. Ngăn cách bằng ":"
  (không dùng "$" để shell / file .env không hiểu nhầm là biến).
- Đăng nhập đúng thì trả token "v1.<hết hạn>.<chữ ký HMAC>"; web giữ trong localStorage, gửi qua header
  Authorization: Bearer. Không dùng cookie nên web và API ở hai địa chỉ khác nhau vẫn chạy, và không lo CSRF.
- Khoá ký suy ra từ bản băm: đổi mật khẩu thì mọi token cũ hết hiệu lực.
- Sai mật khẩu 5 lần trong 15 phút từ một IP (hoặc 30 lần từ mọi IP) thì tạm khoá đăng nhập.

Tạo bản băm (chạy ở máy mình, gõ mật khẩu vào terminal, không gửi đi đâu):
    .venv/bin/python -m app.backend.auth
rồi đặt dòng in ra làm biến môi trường ADMIN_PASSWORD_HASH của backend.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time

from fastapi import Request

from .config import get_settings
from .errors import ApiError

SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2**14, 8, 1, 32
FAIL_WINDOW_S = 15 * 60
FAIL_PER_IP = 5
FAIL_TOTAL = 30

_fails: dict[str, list[float]] = {}
_fails_lock = threading.Lock()


def _b64(data: bytes) -> str:
    """Mã hóa base64."""
    return base64.b64encode(data).decode()


def hash_password(password: str) -> str:
    """Băm mật khẩu bằng scrypt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN)
    return f"scrypt:{SCRYPT_N}:{SCRYPT_R}:{SCRYPT_P}:{_b64(salt)}:{_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """So mật khẩu nhập vào với bản băm."""
    try:
        algo, n, r, p, salt, digest = stored.strip().split(":")
        if algo != "scrypt":
            return False
        want = base64.b64decode(digest)
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(want))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, want)


def _key() -> bytes:
    """Tạo khóa ký từ bản băm; đổi mật khẩu thì token cũ mất hiệu lực."""
    stored = get_settings().admin_password_hash or ""
    return hashlib.sha256(b"finnews-admin-token-v1|" + stored.strip().encode()).digest()


def _sign(payload: str) -> str:
    """Ký một chuỗi bằng HMAC."""
    return hmac.new(_key(), payload.encode(), hashlib.sha256).hexdigest()


def make_token() -> tuple[str, int]:
    """Tạo token đăng nhập có hạn dùng."""
    exp = int(time.time()) + get_settings().admin_token_hours * 3600
    payload = f"v1.{exp}"
    return f"{payload}.{_sign(payload)}", exp


def token_expiry(token: str) -> int | None:
    """Kiểm tra token, trả thời điểm hết hạn nếu hợp lệ."""
    if not get_settings().admin_password_hash:
        return None
    try:
        version, exp, sig = token.split(".")
        exp_i = int(exp)
    except ValueError:
        return None
    if version != "v1" or not hmac.compare_digest(sig, _sign(f"{version}.{exp}")):
        return None
    return exp_i if exp_i > time.time() else None


def bearer(request: Request) -> str | None:
    """Lấy token từ header của request."""
    value = request.headers.get("authorization", "")
    scheme, _, token = value.partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


def require_admin(request: Request) -> int:
    """Chặn request không có token admin hợp lệ."""
    token = bearer(request)
    exp = token_expiry(token) if token else None
    if exp is None:
        raise ApiError(401, "unauthorized", "Cần đăng nhập quản trị (hoặc phiên đăng nhập đã hết hạn).")
    return exp


def check_login(ip: str, password: str) -> None:
    """Kiểm tra mật khẩu; sai quá nhiều lần thì tạm khóa đăng nhập."""
    now = time.monotonic()
    with _fails_lock:
        for key in list(_fails):
            _fails[key] = [t for t in _fails[key] if now - t < FAIL_WINDOW_S]
            if not _fails[key]:
                del _fails[key]
        total = sum(len(v) for v in _fails.values())
        if len(_fails.get(ip, ())) >= FAIL_PER_IP or total >= FAIL_TOTAL:
            raise ApiError(429, "login_locked", "Sai mật khẩu quá nhiều lần, thử lại sau 15 phút.", retry_after=FAIL_WINDOW_S)
    stored = get_settings().admin_password_hash
    if stored and password and verify_password(password, stored):
        with _fails_lock:
            _fails.pop(ip, None)
        return
    with _fails_lock:
        _fails.setdefault(ip, []).append(now)
    raise ApiError(401, "bad_password", "Mật khẩu không đúng.")


if __name__ == "__main__":
    import getpass

    first = getpass.getpass("Mật khẩu admin mới: ")
    if len(first) < 10:
        raise SystemExit("Mật khẩu cần ít nhất 10 ký tự.")
    if getpass.getpass("Nhập lại: ") != first:
        raise SystemExit("Hai lần nhập không khớp.")
    print("Đặt dòng sau làm biến môi trường của backend (không commit vào git):")
    print(f"ADMIN_PASSWORD_HASH={hash_password(first)}")
