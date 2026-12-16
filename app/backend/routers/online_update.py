"""Nút "Cập nhật" chạy trên GitHub Actions: ai mở web cũng bấm được.

Đường dẫn (bật khi có UPDATE_GH_TOKEN + UPDATE_GH_REPO, xem main.py):
    POST /api/admin/login             {password} -> {token, expires_at}
    GET  /api/admin/session           {mode, admin, public, login, expires_at}
    POST /api/admin/update            gọi workflow_dispatch của workflow update.yml -> {state: queued, cancel_key}
    GET  /api/admin/update/status     tiến độ, đọc từ Neon pipeline_runs (kind = 'update')
    POST /api/admin/update/cancel     huỷ lần chạy trên GitHub

Ai được làm gì (UPDATE_PUBLIC=1, mặc định):
- Khách: bấm cập nhật cả 4 trang, chạy thật (không chọn trang, không chạy thử). Mỗi lúc chỉ 1 lần chạy; lần chạy thật
  gần nhất kết thúc (xong / lỗi / huỷ) chưa đủ update_cooldown_minutes thì từ chối (429), status trả next_at.
- Người bấm: nhận cancel_key, gửi lại qua header X-Update-Key để huỷ lần mình bấm. Khoá chỉ nhớ trong tiến trình
  này: server khởi động lại thì chỉ admin huỷ được.
- Admin (token Bearer từ /login): chọn trang, chạy thử, huỷ mọi lần chạy, không bị chặn thời gian chờ.
UPDATE_PUBLIC=0: mọi endpoint cập nhật cần token admin (như trước).

Hợp đồng với phiên database (ghi chú chung online_update_contract.md):
- pipeline/online.py ghi mỗi lần chạy 1 dòng pipeline_runs: run_key, trigger, dry_run, sites, steps, current_step,
  new_articles, warnings, log_tail, run_url, updated_at (nhịp tim ≥ 30 s/lần) + status, error, started_at, finished_at.
- GitHub trả 204 không kèm id; dòng mới hiện sau 20–90 s. Trong lúc đó trạng thái là "queued" (nhớ trong tiến
  trình này: host web chỉ chạy 1 tiến trình). Dòng nào có started_at sau lúc bấm là của lần bấm đó.
- Huỷ: lấy id từ run_url; còn đang xếp hàng (chưa có dòng) thì tìm lần chạy workflow_dispatch vừa tạo.
Backend chỉ đọc Neon, không ghi.
"""

from __future__ import annotations

import hmac
import json
import ssl
import math
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Literal

import psycopg
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from .. import auth, cache, db
from ..config import get_settings
from ..errors import ApiError

router = APIRouter(prefix="/admin", tags=["cập nhật"])

SITES = ("vietstock", "stockbiz", "baodautu", "dantri")

RUN_URL_RE = re.compile(r"/actions/runs/(\d+)")
MATCH_SKEW = timedelta(seconds=5)       # lệch đồng hồ giữa server web và Neon / máy GitHub
STATE = {"running": "running", "success": "done", "failed": "failed"}
ACTIVE_GH = {"queued", "in_progress", "waiting", "requested", "pending"}
KEY_HEADER = "x-update-key"
STATUS_MEMO_S = 2.0                     # mọi người xem cùng hỏi tiến độ 3 giây/lần: dùng chung 1 lần đọc Neon trong 2 giây
MAX_KEYS = 20

_lock = threading.Lock()
_pending: dict | None = None             # lần bấm gần nhất chưa thấy dòng trên Neon: {at, sites, dry_run, cancelled, key}
_keys: dict[str, str] = {}               # run_key -> khoá huỷ của người bấm
_cleared: set[str] = set()               # run_key đã xoá cache
_memo: tuple[float, dict | None] | None = None


# ---------------------------------------------------------------- GitHub

def _ssl_context() -> ssl.SSLContext:
    """Python bản python.org trên macOS không có kho chứng chỉ gốc (lỗi CERTIFICATE_VERIFY_FAILED): dùng certifi
    (đi kèm requests) khi có, không thì kho mặc định của hệ thống."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _gh(method: str, path: str, body: dict | None = None) -> tuple[int, dict | None]:
    settings = get_settings()
    request = urllib.request.Request(
        f"{settings.update_gh_api.rstrip('/')}{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {settings.update_gh_token}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "finnews-tracker-backend",
                 **({"Content-Type": "application/json"} if body is not None else {})})
    try:
        with urllib.request.urlopen(request, timeout=15, context=_ssl_context()) as response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        try:
            data = json.loads(exc.read() or b"null")
        except ValueError:
            data = None
        return exc.code, data
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ApiError(502, "github_unreachable", f"Không gọi được GitHub: {exc}") from exc


def _gh_error(status: int, data: dict | None) -> ApiError:
    settings = get_settings()
    msg = (data or {}).get("message") if isinstance(data, dict) else None
    text = {
        401: "Token GitHub sai hoặc đã hết hạn (UPDATE_GH_TOKEN).",
        403: "Token GitHub không có quyền chạy Actions của repo này (cần Actions: Read and write).",
        404: f"Không thấy repo {settings.update_gh_repo} hoặc workflow {settings.update_gh_workflow} "
             "(kiểm tra UPDATE_GH_REPO, file workflow đã lên nhánh chính chưa, token có quyền repo này không).",
    }.get(status, f"GitHub trả lỗi {status}{f': {msg}' if msg else ''}.")
    return ApiError(502, "github_error", text)


def _repo_path() -> str:
    return f"/repos/{get_settings().update_gh_repo}"


# ---------------------------------------------------------------- Neon

COLUMNS = """run_key, trigger, dry_run, sites, steps, current_step, new_articles, warnings, log_tail, run_url,
             updated_at, status::text AS status, error, started_at, finished_at"""


def _fetch_one(sql: str, params: dict | None = None) -> dict | None:
    try:
        return db.fetch_one(sql, params)
    except psycopg.errors.UndefinedColumn as exc:
        raise ApiError(503, "db_schema_old", "Neon chưa có các cột trạng thái chạy mới của pipeline_runs "
                       "(chạy db/load_data.py --apply-schema).") from exc


def _latest_row(run_key: str | None = None) -> dict | None:
    where = "kind = 'update'" + (" AND run_key = %(k)s" if run_key else "")
    return _fetch_one(f"SELECT {COLUMNS} FROM pipeline_runs WHERE {where} ORDER BY started_at DESC LIMIT 1",
                      {"k": run_key})


def _status_row() -> dict | None:
    """Dòng mới nhất cho khung tiến độ, dùng lại trong STATUS_MEMO_S giây. Bấm / huỷ thì đọc lại ngay."""
    global _memo
    now = time.monotonic()
    memo = _memo
    if memo and now - memo[0] < STATUS_MEMO_S:
        return memo[1]
    row = _latest_row()
    _memo = (now, row)
    return row


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _is_live(row: dict | None) -> bool:
    if not row or row["status"] != "running":
        return False
    beat = row["updated_at"] or row["started_at"]
    return _now() - beat <= timedelta(minutes=get_settings().run_stale_minutes)


def _row_out(row: dict) -> dict:
    state = STATE.get(row["status"], "failed")
    steps = row["steps"] if isinstance(row["steps"], list) else []
    error = row["error"]
    if state == "running" and not _is_live(row):
        state = "failed"
        error = error or (f"Máy GitHub không báo tiến độ hơn {get_settings().run_stale_minutes} phút: "
                          "lần chạy đã dừng bất thường. Xem nhật ký trên GitHub.")
        steps = [{**s, "state": "failed"} if isinstance(s, dict) and s.get("state") == "running" else s for s in steps]
    return {
        "run_id": row["run_key"], "state": state, "alive": state == "running", "mode": "github",
        "trigger": row["trigger"], "dry_run": bool(row["dry_run"]), "sites": row["sites"] or [],
        "started_at": row["started_at"], "finished_at": row["finished_at"], "updated_at": row["updated_at"],
        "step": row["current_step"], "steps": steps,
        "new_articles": row["new_articles"] if isinstance(row["new_articles"], dict) else {},
        "warnings": row["warnings"] if isinstance(row["warnings"], list) else [],
        "error": error, "run_url": row["run_url"],
        "log_tail": [line for line in (row["log_tail"] or "").splitlines()][-40:],
    }


def _remember_key(run_key: str | None, key: str | None) -> None:
    if run_key and key:
        _keys[run_key] = key
        while len(_keys) > MAX_KEYS:
            _keys.pop(next(iter(_keys)))


def _pending_view(row: dict | None) -> dict | None:
    """Lần bấm chưa có dòng trên Neon: trạng thái "queued" (hoặc lỗi nếu chờ quá lâu / đã huỷ). None nếu đã có dòng."""
    global _pending
    if _pending is None:
        return None
    if row is not None and row["started_at"] >= _pending["at"] - MATCH_SKEW:
        _remember_key(row["run_key"], _pending.get("key"))
        _pending = None                  # máy GitHub đã ghi dòng của lần bấm này
        return None
    base = {"run_id": None, "mode": "github", "dry_run": _pending["dry_run"], "sites": _pending["sites"],
            "requested_at": _pending["at"], "started_at": _pending["at"], "steps": [], "log_tail": [],
            "warnings": [], "new_articles": {}, "alive": False}
    if _pending.get("cancelled"):
        return {**base, "state": "failed", "finished_at": _pending["cancelled"],
                "error": "Đã huỷ lần cập nhật trước khi máy GitHub bắt đầu chạy."}
    waited = _now() - _pending["at"]
    limit = timedelta(minutes=get_settings().run_queue_minutes)
    if waited > limit:
        return {**base, "state": "failed", "finished_at": _pending["at"] + limit,
                "error": f"Đã gửi lệnh lên GitHub {get_settings().run_queue_minutes} phút mà chưa thấy lần chạy nào "
                         "bắt đầu. Xem tab Actions của repo (workflow có thể bị tắt hoặc đang xếp hàng)."}
    return {**base, "state": "queued", "alive": True}


def _cooldown_until(waiting: dict | None) -> datetime | None:
    """Khách bấm lại được từ lúc nào: lần chạy thật gần nhất kết thúc + update_cooldown_minutes. None = bấm được ngay.

    Tính cả lần bấm chưa kịp có dòng mà đã huỷ / chờ quá lâu (waiting), để không bấm rồi huỷ liên tục được."""
    minutes = get_settings().update_cooldown_minutes
    if minutes <= 0:
        return None
    ends = []
    if waiting and not waiting["dry_run"] and waiting.get("finished_at"):
        ends.append(waiting["finished_at"])
    last = _fetch_one("""SELECT coalesce(finished_at, updated_at, started_at) AS ended FROM pipeline_runs
                         WHERE kind = 'update' AND dry_run IS NOT TRUE ORDER BY started_at DESC LIMIT 1""")
    if last and last["ended"]:
        ends.append(last["ended"])
    if not ends:
        return None
    until = max(ends) + timedelta(minutes=minutes)
    return until if until > _now() else None


# ---------------------------------------------------------------- ai đang gọi

def _is_admin(request: Request) -> bool:
    token = auth.bearer(request)
    return bool(token and auth.token_expiry(token))


def viewer(request: Request) -> bool:
    """Dependency: True nếu là admin. UPDATE_PUBLIC=0 thì khách bị 401."""
    if _is_admin(request):
        return True
    if not get_settings().update_public:
        auth.require_admin(request)
    return False


def _owns(request: Request, run_key: str | None) -> bool:
    """Request mang khoá huỷ của lần chạy này (run_key None = lần bấm đang chờ máy GitHub)."""
    key = request.headers.get(KEY_HEADER, "")
    want = (_pending or {}).get("key") if run_key is None else _keys.get(run_key)
    return bool(key and want) and hmac.compare_digest(key, want)


# ---------------------------------------------------------------- đăng nhập

class LoginIn(BaseModel):
    password: str = Field(min_length=1, max_length=200)


@router.post("/login", summary="Đăng nhập quản trị")
def login(body: LoginIn, request: Request):
    if not get_settings().admin_password_hash:
        raise ApiError(404, "login_disabled", "Server chưa đặt mật khẩu quản trị (ADMIN_PASSWORD_HASH).")
    auth.check_login(request.client.host if request.client else "?", body.password)
    token, exp = auth.make_token()
    return {"token": token, "expires_at": datetime.fromtimestamp(exp, timezone.utc)}


@router.get("/session", summary="Token hiện tại còn hiệu lực không")
def session(request: Request):
    settings = get_settings()
    token = auth.bearer(request)
    exp = auth.token_expiry(token) if token else None
    return {"mode": "github", "admin": exp is not None, "public": settings.update_public,
            "login": bool(settings.admin_password_hash),
            "expires_at": datetime.fromtimestamp(exp, timezone.utc) if exp else None}


# ---------------------------------------------------------------- cập nhật

class UpdateIn(BaseModel):
    sites: list[Literal["vietstock", "stockbiz", "baodautu", "dantri"]] = Field(
        default_factory=lambda: list(SITES), min_length=1, description="trang cần crawl, bỏ trống = cả 4 (chỉ admin chọn)")
    dry_run: bool = Field(False, description="chạy thử: không ghi dữ liệu (chỉ admin)")


@router.post("/update", status_code=202, summary="Gọi GitHub Actions chạy cập nhật")
def start_update(body: UpdateIn, admin: bool = Depends(viewer)):
    global _pending, _memo
    sites = list(dict.fromkeys(body.sites))
    if not admin and (body.dry_run or set(sites) != set(SITES)):
        raise ApiError(403, "admin_only", "Chỉ quản trị mới chọn từng trang hoặc chạy thử.")
    with _lock:
        row = _latest_row()
        waiting = _pending_view(row)
        if waiting and waiting["state"] == "queued":
            raise ApiError(409, "update_running", "Vừa có người bấm cập nhật, đang chờ máy GitHub khởi động.")
        if _is_live(row):
            raise ApiError(409, "update_running",
                           f"Đang có lần cập nhật chạy trên GitHub (run {row['run_key'] or '?'}). Chờ xong rồi bấm lại.")
        if not admin:
            until = _cooldown_until(waiting)
            if until:
                wait_s = (until - _now()).total_seconds()
                raise ApiError(429, "update_cooldown",
                               f"Dữ liệu vừa được cập nhật. Mỗi lần cách nhau ít nhất "
                               f"{get_settings().update_cooldown_minutes} phút, thử lại sau {math.ceil(wait_s / 60)} phút.",
                               retry_after=math.ceil(wait_s))
        settings = get_settings()
        at = _now()
        status, data = _gh("POST", f"{_repo_path()}/actions/workflows/{settings.update_gh_workflow}/dispatches", {
            "ref": settings.update_gh_ref,
            "inputs": {"sites": " ".join(sites), "dry_run": "true" if body.dry_run else "false", "trigger": "web"},
        })
        if status not in (200, 204):
            raise _gh_error(status, data)
        key = secrets.token_urlsafe(18)
        _pending = {"at": at, "sites": sites, "dry_run": body.dry_run, "cancelled": None, "key": key}
        _memo = None
    return {"run_id": None, "state": "queued", "requested_at": at, "cancel_key": key}


class CancelIn(BaseModel):
    run_id: str | None = Field(None, pattern=r"^\d{8}-\d{6}$")


NOT_OWNER = "Chỉ người bấm lần cập nhật này (trên trình duyệt đó) hoặc quản trị mới huỷ được."


@router.post("/update/cancel", status_code=202, summary="Huỷ lần cập nhật trên GitHub")
def cancel_update(request: Request, body: CancelIn | None = None, admin: bool = Depends(viewer)):
    global _memo
    with _lock:
        _memo = None
        row = _latest_row()
        waiting = _pending_view(row)
        if waiting and waiting["state"] == "queued":
            if not (admin or _owns(request, None)):
                raise ApiError(403, "not_owner", NOT_OWNER)
            # Chưa có dòng trên Neon: tìm lần chạy workflow_dispatch vừa tạo (đang xếp hàng / vừa chạy) để huỷ.
            settings = get_settings()
            status, data = _gh("GET", f"{_repo_path()}/actions/workflows/{settings.update_gh_workflow}/runs"
                                      "?event=workflow_dispatch&per_page=10")
            if status != 200:
                raise _gh_error(status, data)
            since = _pending["at"] - timedelta(minutes=1)
            runs = [r for r in (data or {}).get("workflow_runs", [])
                    if r.get("status") in ACTIVE_GH and _parse_time(r.get("created_at")) >= since]
            for run in runs:
                code, info = _gh("POST", f"{_repo_path()}/actions/runs/{run['id']}/cancel")
                if code not in (202, 409):
                    raise _gh_error(code, info)
            _pending["cancelled"] = _now()
            return {"run_id": None, "cancelled": [r["id"] for r in runs]}
        if not _is_live(row):
            raise ApiError(409, "not_running", "Không có lần cập nhật nào đang chạy.")
        if body and body.run_id and row["run_key"] != body.run_id:
            raise ApiError(409, "not_running", f"Lần chạy {body.run_id} đã kết thúc (đang chạy lần khác: {row['run_key']}).")
        if not (admin or _owns(request, row["run_key"])):
            raise ApiError(403, "not_owner", NOT_OWNER)
        match = RUN_URL_RE.search(row["run_url"] or "")
        if not match:
            raise ApiError(409, "no_run_url", "Lần chạy này chưa ghi link GitHub (run_url), chưa huỷ được. Thử lại sau ít giây.")
        code, info = _gh("POST", f"{_repo_path()}/actions/runs/{match.group(1)}/cancel")
        if code == 409:
            raise ApiError(409, "not_running", "GitHub báo lần chạy đã kết thúc.")
        if code != 202:
            raise _gh_error(code, info)
    return {"run_id": row["run_key"], "gh_run_id": int(match.group(1))}


def _parse_time(value: str | None) -> datetime:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


@router.get("/update/status", summary="Tiến độ lần cập nhật mới nhất (hoặc theo run_id)")
def update_status(request: Request, admin: bool = Depends(viewer),
                  run_id: str | None = Query(None, pattern=r"^\d{8}-\d{6}$")):
    """Đọc từ Neon. Chưa có lần chạy nào: state "idle". Lần chạy thật xong lần đầu thấy thì xoá cache API.

    Thêm: admin (người gọi là admin), can_cancel (người gọi huỷ được lần đang chạy), next_at (khách bấm lại được từ
    lúc này; null = bấm được ngay)."""
    row = _latest_row(run_id) if run_id else _status_row()
    out = None
    if run_id is None:
        with _lock:
            out = _pending_view(row)
    waiting = out
    if out is None:
        if row is None:
            if run_id:
                raise ApiError(404, "not_found", f"Không có lần chạy {run_id}")
            out = {"state": "idle", "mode": "github"}
        else:
            out = _row_out(row)
            if out["state"] == "done" and not out["dry_run"] and out["run_id"] not in _cleared:
                _cleared.add(out["run_id"])
                cache.clear()
    active = out["state"] in ("queued", "running")
    out["admin"] = admin
    out["can_cancel"] = active and (admin or _owns(request, out.get("run_id")))
    out["next_at"] = None if (admin or active or run_id) else _cooldown_until(waiting)
    return out
