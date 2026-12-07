"""Một lần Cập nhật tin: crawl → làm sạch → gắn mã → chấm sentiment → content lên R2 → nạp Neon (kèm điểm).

Nút Cập nhật trên web (backend chạy trên Mac với ENABLE_UPDATE=1), lịch chạy, hay chạy tay đều dùng lệnh này:

    .venv/bin/python -m pipeline.update                          # cả 4 trang
    .venv/bin/python -m pipeline.update --sites dantri stockbiz  # chỉ crawl 2 trang
    .venv/bin/python -m pipeline.update --dry-run                # thử: không crawl, không chạy notebook,
                                                                 # R2 / Neon chỉ chạy --dry-run (không ghi gì)
    .venv/bin/python -m pipeline.update --skip-crawl             # chạy tiếp các bước sau (lần trước dừng giữa chừng)

Bước nào lỗi thì dừng ở đó (cả bước chấm: lỗi thì không nạp gì). R2 luôn trước Neon, nên web không có bài thiếu
content. Các bước tự bỏ qua khi không có gì đổi: làm sạch chỉ trang có bài mới, gắn mã chỉ khi kho sạch đổi, chấm chỉ
khi bài equity / kho sạch đổi, R2 + Neon chỉ khi đầu vào (cả file điểm) khác lần nạp trước. Model sentiment đổi thì
dừng trước khi crawl: chấm lại cả kho (~3 giờ) là việc chạy tay ngoài nút.

Trạng thái cho web (backend chỉ đọc): data_news/pipeline_runs/
    update.lock               {"pid", "run_id"} trong lúc chạy
    latest.json               {"run_id"} lần chạy mới nhất
    <run_id>/status.json      trạng thái từng bước (ghi lại sau mỗi thay đổi)
    <run_id>/update.log       log chung; crawl_<trang>.log, score.log, r2.log, neon.log, 2 notebook đã chạy
Mã thoát: 0 xong, 1 lỗi, 2 đang có lần chạy khác.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

from . import steps
from .steps import RUNS_DIR, SITES, StepError

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
LOCK = RUNS_DIR / "update.lock"
LATEST = RUNS_DIR / "latest.json"
STEPS = [
    ("crawl", "Crawl bài mới"),
    ("clean", "Làm sạch"),
    ("extract", "Gắn mã + phân loại"),
    ("score", "Chấm sentiment"),
    ("r2", "Đẩy content lên R2"),
    ("neon", "Nạp Neon"),
]
RUN_ID_PATTERN = re.compile(r"^\d{8}-\d{6}$")


class Cancelled(Exception):
    """Tiến trình bị dừng (SIGTERM / Ctrl+C)."""


def now() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(run_id: str) -> dict | None:
    """Giữ update.lock. Trả None nếu giữ được, hoặc nội dung lock của lần chạy khác còn sống."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            other = steps.read_json(LOCK, {})
            if pid_alive(other.get("pid")):
                return other
            LOCK.unlink(missing_ok=True)  # lock của lần chạy đã chết
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "run_id": run_id, "started_at": now()}, f)
        return None
    return steps.read_json(LOCK, {"run_id": "?"})


def release_lock() -> None:
    if steps.read_json(LOCK, {}).get("pid") == os.getpid():
        LOCK.unlink(missing_ok=True)


class Run:
    """Trạng thái + log của 1 lần chạy."""

    def __init__(self, run_id: str, sites: list[str], dry_run: bool):
        self.run_id = run_id
        self.dir = RUNS_DIR / run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.children: list[subprocess.Popen] = []
        self._log = open(self.dir / "update.log", "a", encoding="utf-8")
        self.status = {
            "run_id": run_id,
            "state": "running",
            "dry_run": dry_run,
            "sites": sites,
            "started_at": now(),
            "finished_at": None,
            "step": None,
            "steps": [{"key": key, "name": name, "state": "pending", "started_at": None, "finished_at": None,
                       "detail": ""} for key, name in STEPS],
            "new_articles": {},
            "warnings": [],
            "error": None,
            "pid": os.getpid(),
        }
        self.save()

    def save(self) -> None:
        steps.write_json_atomic(self.dir / "status.json", self.status)

    def log(self, message: str) -> None:
        stamp = datetime.now(TZ).strftime("%H:%M:%S")
        for line in str(message).splitlines() or [""]:
            self._log.write(f"{stamp} {line}\n")
            print(f"{stamp} {line}", flush=True)
        self._log.flush()

    def warn(self, message: str) -> None:
        self.status["warnings"].append(message)
        self.log(f"CẢNH BÁO: {message}")
        self.save()

    def step(self, key: str) -> dict:
        return next(s for s in self.status["steps"] if s["key"] == key)

    def start(self, key: str) -> None:
        step = self.step(key)
        step.update(state="running", started_at=now())
        self.status["step"] = key
        self.log(f"=== {step['name']} ===")
        self.save()

    def detail(self, key: str, text: str) -> None:
        step = self.step(key)
        if step["detail"] != text:
            step["detail"] = text
            self.save()

    def finish(self, key: str, state: str = "done", detail: str | None = None) -> None:
        step = self.step(key)
        if step["started_at"] is None:
            step["started_at"] = now()
        step.update(state=state, finished_at=now())
        if detail is not None:
            step["detail"] = detail
        self.log(f"--- {step['name']}: {state}{f' ({detail})' if detail else ''}")
        self.status["step"] = None
        self.save()

    def end(self, state: str, error: str | None = None) -> None:
        if error:
            key = self.status["step"]
            if key:
                self.finish(key, "failed", error)
            self.log(f"LỖI: {error}")
        self.status.update(state=state, error=error, finished_at=now(), step=None)
        self.log(f"Kết thúc: {state}")
        self.save()
        self._log.close()

    def stop_children(self) -> None:
        """Ctrl+C cho tiến trình con (crawler gộp bài đã tải rồi dừng), quá 60 s thì kill."""
        alive = [proc for proc in self.children if proc.poll() is None]
        for proc in alive:
            proc.send_signal(signal.SIGINT)
        for proc in alive:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


def preflight() -> None:
    """Kiểm trước khi đụng dữ liệu: 2 notebook có ô tham số, đã có tagged_hashes.csv, script chấm sẵn sàng (có
    model, file điểm, scored_state.json, model khớp). Thiếu mà vẫn crawl + làm sạch thì kho sạch đổi, các bước
    bootstrap (extract_firm.ipynb phần 6, score_equity_news.py --bootstrap) không dùng được nữa."""
    try:
        steps.check_notebook(steps.CLEAN_NB, steps.CLEAN_PARAMS)
        steps.check_extract_ready()
        steps.check_score_ready()
    except StepError as exc:
        raise StepError(f"chưa sẵn sàng, chưa crawl gì: {exc}") from exc


def execute(run: Run, sites: list[str], dry_run: bool, skip_crawl: bool) -> None:
    if not dry_run:
        preflight()

    # 1. Crawl
    new: dict[str, int] = {}
    if dry_run or skip_crawl:
        run.finish("crawl", "skipped", "chạy thử: không crawl" if dry_run else "--skip-crawl")
    else:
        run.start("crawl")
        new = steps.crawl(run, sites)
        run.status["new_articles"] = new
        summary = ", ".join(f"{site} +{n:,}" for site, n in new.items())
        run.finish("crawl", detail=summary or "không trang nào được crawl")

    # 2. Làm sạch: trang có bài mới + trang mà file thô đổi từ lần làm sạch trước
    run.start("clean")
    todo, digests = steps.stale_sites(new)
    if dry_run:
        try:
            steps.check_notebook(steps.CLEAN_NB, steps.CLEAN_PARAMS)
            note = "notebook sẵn sàng"
        except StepError as exc:
            run.warn(str(exc))
            note = "notebook CHƯA sẵn sàng"
        run.finish("clean", "skipped", f"chạy thử ({note}): sẽ làm sạch {', '.join(todo) or 'không trang nào'}")
    elif not todo:
        steps.clean(run, [], digests)
        run.finish("clean", "skipped", "không có bài mới")
    else:
        steps.clean(run, todo, digests)
        run.finish("clean", detail="đã làm sạch: " + ", ".join(todo))

    # 3. Gắn mã + phân loại (INCREMENTAL)
    run.start("extract")
    if dry_run:
        try:
            steps.check_extract_ready()
            note = "notebook sẵn sàng"
        except StepError as exc:
            run.warn(str(exc))
            note = "CHƯA sẵn sàng"
        run.finish("extract", "skipped", f"chạy thử: {note}")
    elif not todo and not steps.needs_extract():
        run.finish("extract", "skipped", "kho sạch không đổi")
    else:
        steps.extract(run)
        run.finish("extract", detail="đã gắn mã phần mới")

    # 4. Chấm sentiment (phần bài equity mới / đổi nội dung)
    run.start("score")
    if dry_run:
        try:
            steps.check_score_ready()
            note = "script chấm sẵn sàng"
        except StepError as exc:
            run.warn(str(exc))
            note = "CHƯA sẵn sàng"
        run.finish("score", "skipped", f"chạy thử: {note}")
    else:
        changed, summary = steps.score(run)
        run.finish("score", "done" if changed else "skipped", summary)

    # 5-6. R2 rồi Neon
    fingerprint = steps.load_fingerprint()
    last = steps.read_json(steps.LOAD_STATE, {})
    if not dry_run and last.get("fingerprint") == fingerprint:
        note = f"không có gì mới so với lần nạp {last.get('run_id')}"
        run.finish("r2", "skipped", note)
        run.finish("neon", "skipped", note)
        return
    run.start("r2")
    run.finish("r2", detail=steps.push_r2(run, dry_run))
    run.start("neon")
    run.finish("neon", detail=steps.load_neon(run, dry_run))
    if not dry_run:
        steps.write_json_atomic(steps.LOAD_STATE, {"fingerprint": fingerprint, "run_id": run.run_id, "at": now()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="YYYYMMDD-HHMMSS (giờ VN); bỏ trống thì lấy giờ hiện tại")
    parser.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES), help="trang cần crawl")
    parser.add_argument("--dry-run", action="store_true", help="không crawl, không chạy notebook, không ghi R2 / Neon")
    parser.add_argument("--skip-crawl", action="store_true", help="bỏ bước crawl, chạy các bước sau")
    args = parser.parse_args()

    run_id = args.run_id or datetime.now(TZ).strftime("%Y%m%d-%H%M%S")
    if not RUN_ID_PATTERN.match(run_id):
        parser.error("--run-id phải có dạng YYYYMMDD-HHMMSS")
    sites = [site for site in SITES if site in args.sites]

    other = acquire_lock(run_id)
    if other is not None:
        print(f"Đang có lần cập nhật khác chạy (run_id {other.get('run_id')}, pid {other.get('pid')}).", file=sys.stderr)
        return 2
    run = None
    try:
        run = Run(run_id, sites, args.dry_run)
        steps.write_json_atomic(LATEST, {"run_id": run_id})

        def on_term(signum, frame):
            raise Cancelled()

        signal.signal(signal.SIGTERM, on_term)
        # Chạy nền từ shell không tương tác thì SIGINT có thể bị bỏ qua (SIG_IGN) và tiến trình con thừa hưởng điều
        # đó: Ctrl+C của stop_children không dừng được crawler / script chấm. Đặt lại để con nhận SIGINT bình thường.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        run.log(f"Cập nhật {run_id}: trang {', '.join(sites)}{' (chạy thử)' if args.dry_run else ''}")
        execute(run, sites, args.dry_run, args.skip_crawl)
        run.end("done")
        return 0
    except StepError as exc:
        run.end("failed", str(exc))
        return 1
    except (Cancelled, KeyboardInterrupt):
        if run:
            run.stop_children()
            run.end("failed", "đã huỷ")
        return 1
    except Exception as exc:  # noqa: BLE001 - mọi lỗi khác cũng phải hiện trên web
        if run is None:
            print(f"Lỗi: {exc}", file=sys.stderr)
            return 1
        run.log(traceback.format_exc())
        run.end("failed", f"{type(exc).__name__}: {exc}"[:300])
        return 1
    finally:
        release_lock()


if __name__ == "__main__":
    sys.exit(main())
