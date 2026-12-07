"""Nút "Cập nhật": chạy `python -m pipeline.update` trên máy, đọc tiến độ từ data_news/pipeline_runs/.

Chỉ include khi ENABLE_UPDATE=1 (xem main.py) và chỉ nhận request từ chính máy chạy backend.
File trạng thái do pipeline/update.py (phiên database) ghi; ở đây chỉ đọc:
    update.lock              {"pid", "run_id"} trong lúc chạy
    latest.json              {"run_id"} lần chạy mới nhất
    <run_id>/status.json     state, steps, new_articles, error, pid ...
    <run_id>/update.log      log chữ, trả 40 dòng cuối
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from .. import cache
from ..config import ROOT
from ..errors import ApiError

RUNS_DIR = ROOT / "data_news" / "pipeline_runs"
SITES = ("vietstock", "stockbiz", "baodautu", "dantri")
RUN_ID_RE = re.compile(r"\d{8}-\d{6}")
LOG_TAIL_LINES = 40
VN = ZoneInfo("Asia/Ho_Chi_Minh")
LOOPBACK_IPS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
PIPELINE_CMD = [sys.executable, "-m", "pipeline.update"]   # chạy từ gốc repo; sys.executable = python của .venv
SPAWN_ERR = "backend_spawn.err"          # stderr của lần sinh tiến trình gần nhất (lỗi trước khi pipeline kịp ghi log)

_spawn_lock = threading.Lock()           # 2 lần bấm sát nhau: lần sau chờ lần trước sinh xong tiến trình
_child: subprocess.Popen | None = None
_child_run_id: str | None = None
_cleared: set[str] = set()               # run_id đã xoá cache (mỗi lần chạy thật chỉ xoá 1 lần)


def is_local_request(request: Request) -> bool:
    """Request từ chính máy này, mở bằng địa chỉ localhost.

    - IP người gửi là loopback;
    - Host là localhost / 127.0.0.1 / ::1: chặn DNS rebinding (tên miền lạ trỏ về 127.0.0.1);
    - có Origin thì phải cùng Host: chặn trang web khác đang mở trong trình duyệt gửi POST tới localhost.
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


def require_local(request: Request) -> None:
    if not is_local_request(request):
        raise ApiError(403, "forbidden", "Chỉ chạy cập nhật được trên chính máy chạy backend (mở http://localhost:…).")


router = APIRouter(prefix="/admin", tags=["cập nhật"], dependencies=[Depends(require_local)])


# ---------------------------------------------------------------- tiện ích

def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if _child is not None and _child.pid == pid:
        return _child.poll() is None      # poll() cũng thu dọn tiến trình con đã xong (không để lại zombie)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _running() -> dict | None:
    """Lần chạy còn sống (theo update.lock, hoặc tiến trình backend vừa sinh chưa kịp ghi lock)."""
    lock = _read_json(RUNS_DIR / "update.lock")
    if lock and _alive(lock.get("pid")):
        return lock
    if _child is not None and _child.poll() is None:
        # Đã ghi xong trạng thái cuối và bỏ lock, chỉ còn đang thoát: không chặn lần bấm tiếp theo.
        last = _read_json(RUNS_DIR / _child_run_id / "status.json") or {}
        if last.get("state") not in ("done", "failed"):
            return {"pid": _child.pid, "run_id": _child_run_id}
    return None


def _is_pipeline(pid: int) -> bool:
    """pid đúng là lệnh cập nhật (lock cũ có thể trỏ tới pid đã bị tiến trình khác dùng lại: không được kill nhầm)."""
    if _child is not None and _child.pid == pid:
        return True
    try:
        cmdline = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return PIPELINE_CMD[-1] in cmdline


def _tail(path: Path, n: int = LOG_TAIL_LINES, max_bytes: int = 64_000) -> list[str]:
    """n dòng cuối, chỉ đọc 64 KB cuối file (log crawl có thể rất dài)."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if size > max_bytes:
        lines = lines[1:]                 # dòng đầu có thể bị cắt giữa chừng
    return [line[:500] for line in lines if line.strip()][-n:]


def _spawn_error() -> str:
    lines = _tail(RUNS_DIR / SPAWN_ERR, n=3)
    return " | ".join(lines) if lines else "không có thông báo lỗi"


def _new_run_id() -> str:
    rid = datetime.now(VN).strftime("%Y%m%d-%H%M%S")
    if (RUNS_DIR / rid).exists():         # lần trước (chạy thử rất nhanh) cùng giây: lùi sang giây sau
        time.sleep(1.05)
        rid = datetime.now(VN).strftime("%Y%m%d-%H%M%S")
    return rid


# ---------------------------------------------------------------- endpoint

class UpdateIn(BaseModel):
    sites: list[Literal["vietstock", "stockbiz", "baodautu", "dantri"]] = Field(
        default_factory=lambda: list(SITES), min_length=1, description="trang cần crawl, bỏ trống = cả 4")
    dry_run: bool = Field(False, description="chạy thử: không crawl, không ghi dữ liệu")


class UpdateStarted(BaseModel):
    run_id: str


@router.post("/update", status_code=202, response_model=UpdateStarted, summary="Bắt đầu cập nhật dữ liệu")
def start_update(body: UpdateIn):
    global _child, _child_run_id
    sites = list(dict.fromkeys(body.sites))
    with _spawn_lock:
        running = _running()
        if running:
            raise ApiError(409, "update_running",
                           f"Đang có lần cập nhật chạy (run {running.get('run_id') or '?'}). Chờ xong rồi bấm lại.")
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        rid = _new_run_id()
        cmd = [*PIPELINE_CMD, "--run-id", rid, "--sites", *sites]
        if body.dry_run:
            cmd.append("--dry-run")
        with open(RUNS_DIR / SPAWN_ERR, "wb") as err:
            # start_new_session: tắt/khởi động lại backend (kể cả --reload) không giết lần cập nhật đang chạy.
            child = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
        _child, _child_run_id = child, rid

        # Chờ tối đa 2 giây cho status.json để lần hỏi tiến độ đầu tiên không trống.
        status_path = RUNS_DIR / rid / "status.json"
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not status_path.exists() and child.poll() is None:
            time.sleep(0.1)
        code = child.poll()
        if code == 2 and not status_path.exists():
            raise ApiError(409, "update_running", "Đang có lần cập nhật khác chạy (pipeline báo khoá). Chờ xong rồi bấm lại.")
        if code not in (None, 0) and not status_path.exists():
            raise ApiError(500, "update_failed", f"Lệnh cập nhật dừng ngay (mã thoát {code}): {_spawn_error()}")
    return {"run_id": rid}


class CancelIn(BaseModel):
    run_id: str | None = Field(None, pattern=r"^\d{8}-\d{6}$",
                               description="lần chạy đang xem trên web; khác lần đang chạy thì không huỷ")


@router.post("/update/cancel", status_code=202, summary="Huỷ lần cập nhật đang chạy")
def cancel_update(body: CancelIn | None = None):
    """Gửi SIGTERM vào pid trong update.lock; pipeline tự ghi status failed / "đã huỷ" rồi thoát."""
    running = _running()
    pid = running.get("pid") if running else None
    if not isinstance(pid, int) or not _is_pipeline(pid):
        raise ApiError(409, "not_running", "Không có lần cập nhật nào đang chạy.")
    if body and body.run_id and running.get("run_id") != body.run_id:
        raise ApiError(409, "not_running", f"Lần chạy {body.run_id} đã kết thúc (đang chạy lần khác: {running.get('run_id')}).")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        raise ApiError(409, "not_running", "Lần cập nhật vừa kết thúc.") from None
    return {"run_id": running.get("run_id"), "pid": pid}


@router.get("/update/status", summary="Tiến độ lần cập nhật mới nhất (hoặc theo run_id)")
def update_status(run_id: str | None = Query(None, pattern=r"^\d{8}-\d{6}$")):
    """Nội dung status.json + `alive` (tiến trình còn sống) + `log_tail` (40 dòng cuối update.log).

    Chưa có lần chạy nào: {"state": "idle"}. Lần chạy thật xong lần đầu thấy thì xoá cache API để web đọc số mới.
    """
    explicit = run_id is not None
    if not explicit:
        latest = (_read_json(RUNS_DIR / "latest.json") or {}).get("run_id")
        latest = latest if isinstance(latest, str) and RUN_ID_RE.fullmatch(latest) else None
        # Tiến trình backend vừa sinh có thể chưa kịp ghi latest.json.
        run_id = max(filter(None, [latest, _child_run_id]), default=None)
        if run_id is None:
            return {"state": "idle"}

    status_path = RUNS_DIR / run_id / "status.json"
    status = _read_json(status_path)
    if status is None:
        if run_id == _child_run_id:
            if _alive(_child.pid):
                return {"run_id": run_id, "state": "starting", "alive": True, "steps": [], "log_tail": []}
            return {"run_id": run_id, "state": "failed", "alive": False, "steps": [], "log_tail": [],
                    "error": f"Lệnh cập nhật dừng trước khi ghi trạng thái: {_spawn_error()}"}
        if explicit:
            raise ApiError(404, "not_found", f"Không có lần chạy {run_id}")
        return {"state": "idle"}

    alive = _alive(status.get("pid"))
    if status.get("state") == "running" and not alive:
        # Có thể vừa xong giữa lần đọc file và lần kiểm tra pid: đọc lại một lần trước khi kết luận.
        status = _read_json(status_path) or status
    out = {**status, "run_id": status.get("run_id") or run_id, "alive": alive,
           "log_tail": _tail(RUNS_DIR / run_id / "update.log")}
    if out.get("state") == "running" and not alive:
        out["state"] = "failed"
        out["error"] = out.get("error") or "tiến trình dừng bất thường"
        out["steps"] = [{**s, "state": "failed"} if isinstance(s, dict) and s.get("state") == "running" else s
                        for s in out.get("steps") or []]
    if out.get("state") == "done" and not out.get("dry_run") and run_id not in _cleared:
        _cleared.add(run_id)
        cache.clear()
    return out
