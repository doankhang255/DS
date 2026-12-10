"""Nút Cập nhật chạy trên mạng (GitHub Actions, .github/workflows/update.yml): không cần kho dữ liệu trên Mac.

Neon + R2 là bản gốc. Máy chạy chỉ dùng 1 thư mục tạm W, chỉ xử lý bài mới, ghi kết quả ngược lại:

  prepare  tải R2 state/v1 (signatures, bảng tra cứu, vân tay luật / model) + model (cache); dựng từ Neon
           W/raw/<trang>_news.parquet (link, category, ngày đăng gần nhất: crawler tự tính chỗ crawl tiếp)
           + W/skip/baodautu_links.parquet (mọi link baodautu trên Neon: trang này dừng theo link đã có, không ngày)
  crawl    crawler hiện có, --out-dir W/raw (+ --skip-links W/skip/...); bài mới (link chưa có trên Neon) -> W/new_raw/
  clean    W/recent/<trang>_recent.parquet = bài đã có từ (ngày đăng sớm nhất của bài mới - 4 ngày), Neon + content
           trên R2 (lọc bài đăng lại); EDA_clean/clean_content.ipynb chỉ trên W/new_raw -> W/clean/
  extract  Firm_extractor/extract_firm.ipynb chế độ "chỉ các bài này" -> W/firm/
  score    sentiment_label_model/inference/score_equity_news.py --only (CPU) -> W/scores.parquet
  r2       db/push_content.py --merge (gộp vào file tháng, không xoá)
  neon     db/load_data.py --delta (chỉ thêm / sửa các bài này)

Không lưu file thô ở đâu cả: lần chạy lỗi thì lần sau crawl lại (bài chưa lên Neon vẫn trong khoảng lùi 3 ngày).
Tiến độ ghi vào Neon pipeline_runs (kind = 'update', cột steps / log_tail / updated_at ...), web đọc từ đó.
Hợp đồng giữa các bước: ghi chú chung online_update_contract.md.

    python -m pipeline.online                          # chạy thật (cần DATABASE_URL_DIRECT + R2_* trong môi trường / .env)
    python -m pipeline.online --dry-run                # crawl + xử lý trong W, R2 / Neon chỉ --dry-run (không ghi)
    python -m pipeline.online --dry-run --status-file S.json --work-dir DIR --keep   # thử trên máy, không ghi Neon
Mã thoát: 0 xong, 1 lỗi, 2 đang có lần chạy khác.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import steps
from .steps import PY, ROOT, SITES, StepError

sys.path.insert(0, str(ROOT / "db"))
sys.path.insert(0, str(ROOT / "Crawler"))  # crawl_vietstock: danh sách kênh + mẫu URL
import push_content as pc  # noqa: E402  (R2: open_store, read_group, MANIFEST)

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
STEPS = [
    ("prepare", "Chuẩn bị"),
    ("crawl", "Crawl bài mới"),
    ("clean", "Làm sạch"),
    ("extract", "Gắn mã + phân loại"),
    ("score", "Chấm sentiment"),
    ("r2", "Đẩy content lên R2"),
    ("neon", "Nạp Neon"),
]
DOMAINS = {"vietstock": "vietstock.vn", "stockbiz": "stockbiz.vn", "baodautu": "baodautu.vn", "dantri": "dantri.com.vn"}
STATE_PREFIX = "state/v1"
MODEL_PREFIX = f"models/{steps.MODEL_VERSION}"
# Cache model ngoài repo (workflow lưu thư mục này bằng actions/cache): không đụng model gốc trên Mac
MODEL_DIR = Path.home() / ".cache" / "finnews" / "models" / steps.MODEL_VERSION
CONTEXT_MARGIN_DAYS = 4  # bài gần đây để lọc bài đăng lại: lùi chừng này ngày (DUPLICATE_MAX_DAYS = 3 trong notebook)
# Tham số notebook mà bước clean / extract truyền vào (prepare kiểm ô tham số có đủ, để tên sai không lặng lẽ chạy
# chế độ cả kho)
CLEAN_PARAMS = ("SITES_TO_RUN", "REFRESH_SIGNATURES", "RUN_CLEAN", "RAW_DIR", "OUT_DIR", "SIGNATURES_PATH", "RECENT_DIR")
EXTRACT_PARAMS = ("ARTICLES_PATH", "ONLY_OUT_DIR", "RULES_STATE", "RUN_ID", "RUN_EXTRACT", "RUN_FILTER", "INCREMENTAL",
                  "LIMIT", "WORKERS")
KNOWN_MARGIN_DAYS = 4    # link đã có: từ ngày mới nhất của mỗi mục lùi chừng này ngày (crawler lùi 3 ngày)
# Trang không dừng theo ngày: baodautu dừng một mục khi gặp 2 trang danh sách liền toàn bài đã có. Dòng mồi quanh ngày
# mới nhất quá ít cho điều kiện đó (chạy thử 08/12: lần ngược hết d53, d6 tới trang 464 rồi hết 120 phút), nên đưa
# mọi link của trang trên Neon qua --skip-links, như file thô đủ link trên Mac. Ngày crawl tiếp vẫn tính từ dòng mồi.
SKIP_ALL_KNOWN = ("baodautu",)
# Thêm vào lệnh crawler khi chạy trên mạng (sau steps.CRAWL_ARGS). stockbiz dựng bài mới chậm (2-25 s, có bài không
# bao giờ trả lời, cả từ Mac). Chạy thử 08/12: 4 luồng cách 0,5 s thì 4 bài đang tải cùng timeout (nhiều khả năng quá
# tải); 1 luồng thì mỗi bài hỏng chặn cả lượt ~2,5 phút. 2 luồng cách 1 s: bài hỏng chỉ giữ 1 luồng. Mỗi bài thử 2 lần
# (bài bỏ qua được thử lại lần sau: crawler lùi 3 ngày); 8 bài liền nhau không tải được thì bỏ mục, sang mục sau.
ONLINE_CRAWL_ARGS = {"stockbiz": ["--workers", "2", "--delay", "1", "--retries", "2", "--max-failed-links", "8"]}
HEARTBEAT_S = 30
STALE_MINUTES = 5
LOG_TAIL = 40
URL_ENV = "DATABASE_URL_DIRECT"
# Notebook gắn mã đọc 3 bảng tra cứu ở data_news/ (cố định). Trên GitHub Actions chép bản trên R2 vào đó;
# trên Mac giữ bản của Mac, chỉ cảnh báo nếu khác R2 (lúc đó nên chạy db/push_state.py).
LOOKUP_FILES = ("vn_stock_symbols.csv", "name_history.csv", "subsidiary_names.csv")
ON_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"
WORKERS = 2 if ON_ACTIONS else 4  # máy GitHub (repo private) có 2 vCPU


class Cancelled(Exception):
    """SIGTERM / Ctrl+C (GitHub huỷ job gửi Ctrl+C rồi SIGTERM)."""


def now() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def db_connect():
    import psycopg

    url = os.environ.get(URL_ENV)
    if not url:
        raise StepError(f"thiếu biến {URL_ENV}")
    return psycopg.connect(url, connect_timeout=30, autocommit=True)


# ---------------------------------------------------------------------------
# Trạng thái: Neon pipeline_runs (thật) hoặc file JSON (thử trên máy)
# ---------------------------------------------------------------------------


class NeonStatus:
    def create(self, status: dict) -> None:
        with db_connect() as conn:
            # Lần chạy cũ mất nhịp tim (job bị kill) -> failed, để web không hiện "đang chạy" mãi
            conn.execute("""UPDATE pipeline_runs SET status = 'failed', finished_at = updated_at,
                              error = 'mất nhịp tim: máy chạy dừng đột ngột'
                            WHERE kind = 'update' AND status = 'running'
                              AND updated_at < now() - make_interval(mins => %s)""", (STALE_MINUTES,))
            busy = conn.execute("""SELECT run_key FROM pipeline_runs WHERE kind = 'update' AND status = 'running'
                                   AND updated_at >= now() - make_interval(mins => %s)""", (STALE_MINUTES,)).fetchone()
            if busy:
                raise Busy(busy[0])
            self.row = conn.execute(
                """INSERT INTO pipeline_runs (kind, status, run_key, trigger, dry_run, sites, steps, new_articles,
                     warnings, log_tail, run_url, updated_at, note)
                   VALUES ('update', 'running', %s, %s, %s, %s, %s::jsonb, '{}'::jsonb, '[]'::jsonb, '', %s, now(), %s)
                   RETURNING run_id""",
                (status["run_id"], status["trigger"], status["dry_run"], status["sites"], json.dumps(status["steps"]),
                 status["run_url"], status["run_id"])).fetchone()[0]

    def save(self, status: dict, log_tail: str) -> None:
        finished = status["finished_at"] is not None
        with db_connect() as conn:
            conn.execute(
                """UPDATE pipeline_runs SET status = %s, steps = %s::jsonb, current_step = %s, new_articles = %s::jsonb,
                     warnings = %s::jsonb, log_tail = %s, error = %s, updated_at = now(),
                     finished_at = CASE WHEN %s THEN now() END, n_new_articles = %s
                   WHERE run_id = %s""",
                ({"running": "running", "done": "success"}.get(status["state"], "failed"), json.dumps(status["steps"]),
                 status["step"], json.dumps(status["new_articles"]), json.dumps(status["warnings"], ensure_ascii=False),
                 log_tail, status["error"], finished, sum(status["new_articles"].values()), self.row))


class FileStatus:
    def __init__(self, path: Path):
        self.path = path

    def create(self, status: dict) -> None:
        self.save(status, "")

    def save(self, status: dict, log_tail: str) -> None:
        steps.write_json_atomic(self.path, {**status, "log_tail": log_tail})


class Busy(Exception):
    pass


class OnlineRun:
    """Trạng thái + log; cùng giao diện mà steps.run_script / steps.run_notebook dùng (dir, log, children)."""

    def __init__(self, run_id: str, work: Path, sites: list[str], dry_run: bool, trigger: str, writer):
        self.run_id = run_id
        self.work = work
        self.dir = work / "logs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.children: list[subprocess.Popen] = []
        self.writer = writer
        self.tail: collections.deque[str] = collections.deque(maxlen=LOG_TAIL)
        self.lock = threading.RLock()
        self.last_save = 0.0
        self._log = open(self.dir / "update.log", "a", encoding="utf-8")
        server, repo, gh_run = (os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
        self.status = {
            "run_id": run_id, "state": "running", "dry_run": dry_run, "trigger": trigger, "sites": sites,
            "run_url": f"{server}/{repo}/actions/runs/{gh_run}" if server and repo and gh_run else None,
            "started_at": now(), "finished_at": None, "step": None,
            "steps": [{"key": k, "name": n, "state": "pending", "started_at": None, "finished_at": None, "detail": ""}
                      for k, n in STEPS],
            "new_articles": {}, "warnings": [], "error": None,
        }
        writer.create(self.status)
        self._stop = threading.Event()
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _heartbeat(self) -> None:
        while not self._stop.wait(HEARTBEAT_S):
            try:
                self.save(force=True)
            except Exception as exc:  # noqa: BLE001 - mất mạng tạm thời không làm hỏng lần chạy
                print(f"(không ghi được nhịp tim: {exc})", flush=True)

    def save(self, force: bool = False) -> None:
        with self.lock:
            if not force and time.monotonic() - self.last_save < 3:
                return
            self.last_save = time.monotonic()
            self.writer.save(self.status, "\n".join(self.tail))

    def log(self, message: str) -> None:
        stamp = datetime.now(TZ).strftime("%H:%M:%S")
        with self.lock:
            for line in str(message).splitlines() or [""]:
                self._log.write(f"{stamp} {line}\n")
                self.tail.append(f"{stamp} {line}")
                print(f"{stamp} {line}", flush=True)
            self._log.flush()
        self.save()

    def warn(self, message: str) -> None:
        self.status["warnings"].append(message)
        self.log(f"CẢNH BÁO: {message}")

    def step(self, key: str) -> dict:
        return next(s for s in self.status["steps"] if s["key"] == key)

    def start(self, key: str) -> None:
        step = self.step(key)
        step.update(state="running", started_at=now())
        self.status["step"] = key
        self.log(f"=== {step['name']} ===")
        self.save(force=True)

    def detail(self, key: str, text: str) -> None:
        self.step(key)["detail"] = text
        self.save()

    def finish(self, key: str, state: str = "done", detail: str | None = None) -> None:
        step = self.step(key)
        step["started_at"] = step["started_at"] or now()
        step.update(state=state, finished_at=now())
        if detail is not None:
            step["detail"] = detail
        self.status["step"] = None
        self.log(f"--- {step['name']}: {state}{f' ({detail})' if detail else ''}")
        self.save(force=True)

    def skip_rest(self, reason: str) -> None:
        for step in self.status["steps"]:
            if step["state"] == "pending":
                step.update(state="skipped", detail=reason, started_at=now(), finished_at=now())
        self.save(force=True)

    def end(self, state: str, error: str | None = None) -> None:
        self._stop.set()
        if error:
            key = self.status["step"]
            if key:
                self.finish(key, "failed", error)
            self.log(f"LỖI: {error}")
        self.status.update(state=state, error=error, finished_at=now(), step=None)
        self.log(f"Kết thúc: {state}")
        self.save(force=True)
        self._log.close()

    def stop_children(self, timeout: float = 60) -> None:
        alive = [proc for proc in self.children if proc.poll() is None]
        for proc in alive:
            proc.send_signal(signal.SIGINT)
        deadline = time.monotonic() + timeout
        for proc in alive:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()


# ---------------------------------------------------------------------------
# 0. Chuẩn bị
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


STATE_FROM: Path | None = None  # --state-from: đọc state/v1 + model từ thư mục (push_state.py --local), để thử


def fetch_prefix(prefix: str, dest: Path) -> int:
    """Tải mọi file trong manifest của `prefix` về `dest`, kiểm sha256; file đã có cùng sha256 thì giữ (cache)."""
    store = pc.open_store(prefix, STATE_FROM)
    if store is None:
        raise StepError("thiếu biến R2_ACCOUNT_ID / R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY / R2_BUCKET")
    raw = store.get(pc.MANIFEST)
    if raw is None:
        raise StepError(f"R2 chưa có {prefix}/{pc.MANIFEST}: chạy db/push_state.py trên Mac 1 lần")
    dest.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for name, entry in json.loads(raw)["files"].items():
        path = dest / name
        if path.exists() and path.stat().st_size == entry["bytes"] and sha256_file(path) == entry["sha256"]:
            continue
        store.get_file(name, path)
        if sha256_file(path) != entry["sha256"]:
            raise StepError(f"{prefix}/{name}: sha256 không khớp manifest")
        fetched += 1
    return fetched


KNOWN_SQL = """
WITH cat AS (SELECT source_id, category, max(publication_date) AS mx FROM articles GROUP BY 1, 2),
     site AS (SELECT source_id, max(publication_date) AS smx FROM articles GROUP BY 1)
SELECT s.domain, a.link, a.category,
       to_char(a.publication_date AT TIME ZONE 'Asia/Ho_Chi_Minh', 'YYYY-MM-DD HH24:MI:SS') AS publication_date
FROM articles a
JOIN sources s ON s.source_id = a.source_id
JOIN cat c ON c.source_id = a.source_id AND c.category IS NOT DISTINCT FROM a.category
JOIN site t ON t.source_id = a.source_id
WHERE a.publication_date >= least(
        c.mx - make_interval(days => %(margin)s),
        date_trunc('month', (t.smx AT TIME ZONE 'Asia/Ho_Chi_Minh') - make_interval(days => %(margin)s))
          AT TIME ZONE 'Asia/Ho_Chi_Minh')
"""

SKIP_SQL = "SELECT a.link FROM articles a JOIN sources s ON s.source_id = a.source_id WHERE s.domain = %(domain)s"

CONTEXT_SQL = """
SELECT a.article_id, a.link,
       to_char(a.publication_date AT TIME ZONE 'Asia/Ho_Chi_Minh', 'YYYY-MM-DD HH24:MI:SS') AS publication_date,
       to_char(a.publication_date AT TIME ZONE 'Asia/Ho_Chi_Minh', 'YYYY-MM') AS month
FROM articles a JOIN sources s ON s.source_id = a.source_id
WHERE s.domain = %(domain)s AND a.publication_date >= %(since)s
"""


def build_known(conn, work: Path, sites: list[str]) -> dict[str, int]:
    """W/raw/<trang>_news.parquet: link đã có trên Neon quanh ngày mới nhất của từng mục (+ cả tháng hiện tại),
    để crawler tính ngày crawl tiếp và bỏ qua link đã có. vietstock tính theo channel_id (Neon không có): lấy từ
    URL (/<slug>-<kênh>-<id>.htm) nếu là kênh crawler quét, không thì để trống (kênh không có dòng nào crawl tiếp từ
    ngày mới nhất của cả trang). Thử 07/12: 11/13 kênh ra đúng ngày như file thô trên Mac, 2 kênh sớm hơn vài ngày.
    Trang trong SKIP_ALL_KNOWN có thêm W/skip/<trang>_links.parquet: mọi link của trang trên Neon (cho --skip-links)."""
    rows = conn.execute(KNOWN_SQL, {"margin": KNOWN_MARGIN_DAYS}).fetchall()
    known = pd.DataFrame(rows, columns=["domain", "link", "category", "publication_date"])
    (work / "raw").mkdir(parents=True, exist_ok=True)
    counts = {}
    for site in sites:
        part = known[known["domain"] == DOMAINS[site]].copy()
        if part.empty:
            raise StepError(f"Neon không có bài nào của {site}: không biết crawl tiếp từ đâu")
        if site == "vietstock":
            import crawl_vietstock

            channel = part["link"].str.extract(crawl_vietstock.ARTICLE_URL_PATTERN)[0]
            part["channel_id"] = channel.where(channel.isin({str(c) for c in crawl_vietstock.EQUITY_CHANNELS}), "")
            part["channel_id"] = part["channel_id"].fillna("")
        part.to_parquet(work / "raw" / f"{site}_news.parquet", index=False)
        counts[site] = len(part)
        if site in SKIP_ALL_KNOWN:
            links = [r[0] for r in conn.execute(SKIP_SQL, {"domain": DOMAINS[site]})]
            (work / "skip").mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"link": links}).to_parquet(work / "skip" / f"{site}_links.parquet", index=False)
            counts[f"{site} (mọi link)"] = len(links)
    return counts


def build_context(conn, work: Path, sites: list[str]) -> dict[str, int]:
    """W/recent/<trang>_recent.parquet (link, publication_date giờ VN naive, content sạch; RECENT_DIR của notebook làm
    sạch): bài đã có của mỗi trang từ (ngày đăng sớm nhất của bài mới - CONTEXT_MARGIN_DAYS). Neon cho ngày đăng, R2
    content/v1 cho content. Ghi đủ file cho mọi trang (kể cả 0 bài)."""
    store = pc.open_store(pc.DEFAULT_PREFIX)
    if store is None:
        raise StepError("thiếu biến R2_* (cần content trên R2 để lọc bài đăng lại)")
    (work / "recent").mkdir(parents=True, exist_ok=True)
    counts = {}
    for site in sites:
        new = pd.read_parquet(work / "new_raw" / f"{site}_news.parquet", columns=["publication_date"])
        first = pd.to_datetime(new["publication_date"], errors="coerce", format="ISO8601").min()
        if pd.isna(first):
            first = pd.Timestamp(datetime.now(TZ).replace(tzinfo=None)) - timedelta(days=7)
        since = (first.normalize() - timedelta(days=CONTEXT_MARGIN_DAYS)).tz_localize(TZ).to_pydatetime()
        rows = conn.execute(CONTEXT_SQL, {"domain": DOMAINS[site], "since": since}).fetchall()
        part = pd.DataFrame(rows, columns=["article_id", "link", "publication_date", "month"])
        texts = [pc.read_group(store, f"{site}/{month}.parquet")[["article_id", "content"]]
                 for month in sorted(part["month"].unique())]
        if texts:
            part = part.merge(pd.concat(texts, ignore_index=True), on="article_id", how="left")
        else:
            part = part.assign(content="")
        pd.DataFrame({
            "link": part["link"].astype("string"),
            "publication_date": pd.to_datetime(part["publication_date"]).astype("datetime64[us]"),
            "content": part["content"].astype("string").fillna(""),
        }).to_parquet(work / "recent" / f"{site}_recent.parquet", index=False)
        counts[site] = len(part)
    return counts


def place_lookups(run: "OnlineRun") -> None:
    """3 bảng tra cứu của notebook gắn mã (đọc cố định ở data_news/): xem LOOKUP_FILES."""
    for name in LOOKUP_FILES:
        source, target = run.work / "state" / name, ROOT / "data_news" / name
        if ON_ACTIONS or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        elif sha256_file(source) != sha256_file(target):
            run.warn(f"data_news/{name} trên máy khác bản trên R2 state/v1: dùng bản trên máy "
                     "(chạy db/push_state.py để máy GitHub dùng bản này)")


def prepare(run: OnlineRun, sites: list[str], model_dir: Path) -> None:
    work = run.work
    steps.check_notebook(steps.CLEAN_NB, CLEAN_PARAMS)
    steps.check_notebook(steps.EXTRACT_NB, EXTRACT_PARAMS)
    n_state = fetch_prefix(STATE_PREFIX, work / "state")
    n_model = fetch_prefix(MODEL_PREFIX, model_dir)
    run.log(f"R2: state/v1 tải {n_state} file, model tải {n_model} file (còn lại lấy từ cache)")
    place_lookups(run)
    with db_connect() as conn:
        known = build_known(conn, work, sites)
    run.log(f"Neon: link đã có quanh ngày mới nhất mỗi mục {known}")


# ---------------------------------------------------------------------------
# 1. Crawl
# ---------------------------------------------------------------------------


def crawl(run: OnlineRun, sites: list[str]) -> dict[str, int]:
    """Crawler hiện có, --out-dir W/raw. Bài mới = link chưa có trên Neon -> W/new_raw/<trang>_news.parquet."""
    raw_dir, new_dir = run.work / "raw", run.work / "new_raw"
    new_dir.mkdir(parents=True, exist_ok=True)
    seeded = {site: set(pd.read_parquet(raw_dir / f"{site}_news.parquet", columns=["link"])["link"]) for site in sites}
    procs: dict[str, subprocess.Popen] = {}
    for site in sites:
        cmd = [PY, steps.rel(ROOT / "Crawler" / f"crawl_{site}.py"), "--out-dir", str(raw_dir), *steps.CRAWL_ARGS[site],
               *ONLINE_CRAWL_ARGS.get(site, [])]
        skip = run.work / "skip" / f"{site}_links.parquet"
        if skip.exists():
            cmd += ["--skip-links", str(skip)]  # nargs="+": để cuối lệnh
        log_path = run.dir / f"crawl_{site}.log"
        run.log(f"$ {' '.join(cmd[1:])}  (log: {log_path.name})")
        with open(log_path, "w", encoding="utf-8") as log:
            procs[site] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        run.children.append(procs[site])

    deadline = time.monotonic() + steps.CRAWL_TIMEOUT_S
    interrupted = False
    while any(proc.poll() is None for proc in procs.values()):
        if not interrupted and time.monotonic() > deadline:
            run.warn(f"crawl quá {steps.CRAWL_TIMEOUT_S // 60} phút: dừng (bài đã tải vẫn được dùng)")
            for proc in procs.values():
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            interrupted = True
        running = [site for site, proc in procs.items() if proc.poll() is None]
        run.detail("crawl", "đang crawl: " + ", ".join(running))
        time.sleep(3)

    # Crawler ghi lại W/raw/<trang>_news.parquet = dòng mồi dựng từ Neon + bài vừa tải (trùng link giữ dòng mồi).
    new: dict[str, int] = {}
    failed = []
    with db_connect() as conn:
        for site, proc in procs.items():
            path = raw_dir / f"{site}_news.parquet"
            df = pd.read_parquet(path)
            fresh = df[~df["link"].isin(seeded[site])]
            if len(fresh):
                on_neon = {r[0] for r in conn.execute("SELECT link FROM articles WHERE link = ANY(%s)",
                                                      (list(fresh["link"]),)).fetchall()}
                fresh = fresh[~fresh["link"].isin(on_neon)]
            if len(fresh):
                fresh.to_parquet(new_dir / f"{site}_news.parquet", index=False)
            new[site] = len(fresh)
            run.log(f"{site}: +{new[site]} bài mới, mã thoát {proc.returncode}")
            # Crawler gặp NetworkDown thì in "[dung] ..." (bỏ mục: "[bo muc] ...") rồi vẫn thoát 0: báo lên web
            log_text = (run.dir / f"crawl_{site}.log").read_text(encoding="utf-8", errors="replace")
            for line in log_text.splitlines():
                if line.startswith("[dung]") and proc.returncode == 0:
                    run.warn(f"{site}: crawler dừng giữa chừng ({line[7:120]}); bài đã tải vẫn được dùng")
                elif line.startswith("[bo muc]"):
                    run.warn(f"{site}: bỏ dở 1 mục ({line[9:120]}); bài chưa tải sẽ thử lại lần sau")
            if proc.returncode != 0:
                failed.append(site)
                run.log(f"--- cuối crawl_{site}.log ---\n{steps.tail(run.dir / f'crawl_{site}.log')}")
    if failed and len(failed) == len(procs) and not any(new.values()):
        raise StepError(f"crawl lỗi ở {', '.join(failed)} (xem log crawl_<trang>.log của lần chạy)")
    for site in failed:
        run.warn(f"{site}: crawl dừng có lỗi (mã thoát {procs[site].returncode}); bài đã tải vẫn được dùng")
    return new


# ---------------------------------------------------------------------------
# 2-6. Làm sạch, gắn mã, chấm, R2, Neon (chỉ bài mới)
# ---------------------------------------------------------------------------


def clean(run: OnlineRun, sites: list[str]) -> tuple[int, str]:
    """(số bài còn lại, chi tiết theo trang). Notebook ghi W/clean/<trang>_clean.parquet cho mọi trang được giao
    (kể cả 0 bài) + clean_report.json."""
    work = run.work
    with db_connect() as conn:
        context = build_context(conn, work, sites)
    run.log(f"Bài gần đây để lọc bài đăng lại: {context}")
    params = {"SITES_TO_RUN": sites, "REFRESH_SIGNATURES": False, "RUN_CLEAN": True,
              "RAW_DIR": str(work / "new_raw"), "OUT_DIR": str(work / "clean"),
              "SIGNATURES_PATH": str(work / "state" / "signatures.txt"), "RECENT_DIR": str(work / "recent")}
    assert set(params) == set(CLEAN_PARAMS)
    steps.run_notebook(run, steps.CLEAN_NB, params)
    counts = {path.name.removesuffix("_clean.parquet"): len(pd.read_parquet(path, columns=["link"]))
              for path in clean_files(run)}
    frames = [pd.read_parquet(work / "clean" / f"{site}_clean.parquet") for site in counts]
    articles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    articles.to_parquet(work / "clean_new.parquet", index=False)
    return len(articles), ", ".join(f"{site} {n:,}" for site, n in counts.items())


def clean_files(run: OnlineRun) -> list[Path]:
    """Các W/clean/<trang>_clean.parquet có ít nhất 1 bài."""
    return [path for path in sorted((run.work / "clean").glob("*_clean.parquet"))
            if pd.read_parquet(path, columns=["link"]).shape[0]]


def extract(run: OnlineRun) -> str:
    work = run.work
    params = {"ARTICLES_PATH": str(work / "clean_new.parquet"), "ONLY_OUT_DIR": str(work / "firm"),
              "RULES_STATE": str(work / "state" / "tagged_rules.json"), "RUN_ID": run.run_id,
              "RUN_EXTRACT": True, "RUN_FILTER": True, "INCREMENTAL": False, "LIMIT": None, "WORKERS": WORKERS}
    assert set(params) == set(EXTRACT_PARAMS)
    steps.run_notebook(run, steps.EXTRACT_NB, params)
    equity = pd.read_csv(work / "firm" / "equity_news_articles.csv", usecols=["is_equity"])
    return f"{len(equity):,} bài, {int(equity['is_equity'].astype(str).str.lower().eq('true').sum()):,} bài equity"


def score(run: OnlineRun) -> str:
    """Model lấy từ SENTIMENT_MODEL_PATH (main đặt = --model-dir)."""
    work = run.work
    lines = steps.run_script(run, "score", [
        steps.rel(steps.SCORE_SCRIPT), "--only", "--equity-path", str(work / "firm" / "equity_news_articles.csv"),
        "--articles", str(work / "clean_new.parquet"), "--out", str(work / "scores.parquet"),
        "--state", str(work / "state" / "scored_state.json"), "--device", "cpu", "--workers", str(WORKERS)])
    return next((line.strip() for line in reversed(lines) if line.strip().startswith("Chấm:")), "đã chấm")


def push_r2(run: OnlineRun, dry_run: bool) -> str:
    files = [str(p) for p in clean_files(run)]
    lines = steps.run_script(run, "r2", ["db/push_content.py", "--merge", "--corpus", *files,
                                         *(["--dry-run"] if dry_run else [])])
    return next((line.strip() for line in reversed(lines) if line.strip().startswith(("Xong:", "Gộp"))), "")


def load_neon(run: OnlineRun, dry_run: bool) -> str:
    work = run.work
    files = [str(p) for p in clean_files(run)]
    lines = steps.run_script(run, "neon", [
        "db/load_data.py", "--delta", "--corpus", *files, "--firm-dir", str(work / "firm"),
        "--scores", str(work / "scores.parquet"), "--model-version", steps.MODEL_VERSION,
        "--lookup-dir", str(work / "state"), "--note", run.run_id, *(["--dry-run"] if dry_run else [])])
    for line in lines:
        if line.startswith("Thay đổi:"):
            n = eval_changes(line)
            if n is not None:
                return (f"{n.get('articles_new', 0):,} bài mới, {n.get('articles_updated', 0):,} sửa, "
                        f"{n.get('scored_new', 0):,} điểm mới (run_id {n.get('run_id')})")
            return line.strip()
    return "chạy thử: đã đọc và kiểm tra, không kết nối database" if dry_run else ""


def eval_changes(line: str) -> dict | None:
    import ast

    try:
        return ast.literal_eval(line.split(":", 1)[1].strip())
    except (ValueError, SyntaxError):
        return None


def execute(run: OnlineRun, sites: list[str], dry_run: bool, model_dir: Path) -> None:
    run.start("prepare")
    prepare(run, sites, model_dir)
    run.finish("prepare", detail="đã tải trạng thái từ Neon + R2")

    run.start("crawl")
    new = crawl(run, sites)
    run.status["new_articles"] = new
    run.finish("crawl", detail=", ".join(f"{site} +{n:,}" for site, n in new.items()))
    todo = [site for site in sites if new.get(site)]
    if not todo:
        run.skip_rest("không có bài mới")
        return

    run.start("clean")
    n_clean, per_site = clean(run, todo)
    run.finish("clean", detail=f"còn {n_clean:,} bài ({per_site})")
    if not n_clean:
        run.skip_rest("không còn bài nào sau khi làm sạch")
        return

    run.start("extract")
    run.finish("extract", detail=extract(run))

    run.start("score")
    run.finish("score", detail=score(run))

    run.start("r2")   # R2 trước Neon: bài nào lên web cũng đã có content
    run.finish("r2", detail=push_r2(run, dry_run))
    run.start("neon")
    run.finish("neon", detail=load_neon(run, dry_run))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="YYYYMMDD-HHMMSS (giờ VN); bỏ trống thì lấy giờ hiện tại")
    parser.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    parser.add_argument("--dry-run", action="store_true", help="crawl + xử lý trong thư mục tạm, R2 / Neon không ghi")
    parser.add_argument("--trigger", default="manual", choices=["web", "schedule", "manual"])
    parser.add_argument("--work-dir", type=Path, help="thư mục tạm (mặc định: tạo mới, xoá khi xong)")
    parser.add_argument("--keep", action="store_true", help="giữ thư mục tạm khi xong")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="chỗ để model (cache giữa các lần chạy)")
    parser.add_argument("--status-file", type=Path, help="ghi trạng thái ra file JSON thay vì Neon (thử trên máy)")
    parser.add_argument("--state-from", type=Path,
                        help="đọc state/v1 + model từ thư mục này (db/push_state.py --local DIR) thay vì R2 (thử trên máy)")
    args = parser.parse_args()
    global STATE_FROM
    STATE_FROM = args.state_from

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # trên GitHub Actions không có .env: biến lấy từ secrets
    # Secret dán kèm dấu xuống dòng / dấu cách (08/12: "invalid channel_binding value: require\n"): cắt bỏ, và ghi
    # lại vào os.environ để load_data / push_content (tiến trình con) cũng nhận bản đã cắt.
    for name in ("DATABASE_URL_DIRECT", "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        if name in os.environ:
            os.environ[name] = os.environ[name].strip()
    run_id = args.run_id or datetime.now(TZ).strftime("%Y%m%d-%H%M%S")
    sites = [site for site in SITES if site in args.sites]
    work = args.work_dir or Path(tempfile.mkdtemp(prefix=f"finnews-{run_id}-"))
    work.mkdir(parents=True, exist_ok=True)
    # Chạy nền thì SIGINT có thể bị bỏ qua (SIG_IGN) và tiến trình con thừa hưởng: đặt lại để Ctrl+C dừng được crawler
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.environ["SENTIMENT_MODEL_PATH"] = str(args.model_dir.resolve())  # script chấm (tiến trình con) đọc biến này

    def on_term(signum, frame):
        raise Cancelled()

    signal.signal(signal.SIGTERM, on_term)
    writer = FileStatus(args.status_file) if args.status_file else NeonStatus()
    run = None
    try:
        run = OnlineRun(run_id, work, sites, args.dry_run, args.trigger, writer)
        run.log(f"Cập nhật trên mạng {run_id}: trang {', '.join(sites)}{' (chạy thử)' if args.dry_run else ''}, "
                f"thư mục tạm {work}")
        execute(run, sites, args.dry_run, args.model_dir)
        run.end("done")
        return 0
    except Busy as exc:
        print(f"Đang có lần cập nhật khác chạy (run_key {exc}).", file=sys.stderr)
        return 2
    except StepError as exc:
        if run is None:
            print(f"Lỗi: {exc}", file=sys.stderr)
            return 1
        run.end("failed", str(exc))
        return 1
    except (Cancelled, KeyboardInterrupt):
        # GitHub huỷ: Ctrl+C, ~7 s sau SIGTERM, rồi kill. Ghi "đã huỷ" lên Neon trước, sau đó mới dừng tiến trình con.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if run:
            run.end("failed", "đã huỷ")
            run.stop_children(timeout=5)
        return 1
    except Exception as exc:  # noqa: BLE001 - mọi lỗi khác cũng phải hiện trên web
        if run is None:
            traceback.print_exc()
            return 1
        run.log(traceback.format_exc())
        run.end("failed", f"{type(exc).__name__}: {exc}"[:300])
        return 1
    finally:
        if not args.keep and not args.work_dir:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
