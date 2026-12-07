"""Các bước của một lần Cập nhật (pipeline/update.py gọi lần lượt).

Mỗi hàm nhận `run` (pipeline.update.Run) để ghi log và dòng tóm tắt của bước. Lỗi làm hỏng bước thì raise
StepError(thông báo ngắn cho web); chi tiết nằm trong update.log và log riêng của từng bước.

Chỉ chạy lại code đã có, không chứa luật nào:
  crawl   : Crawler/crawl_<trang>.py (crawl tiếp từ ngày mới nhất trong file, lùi 3 ngày, tới hôm nay)
  clean   : EDA_clean/clean_content.ipynb qua papermill, chỉ các trang có bài mới, không đếm lại chữ ký
  extract : Firm_extractor/extract_firm.ipynb qua papermill, INCREMENTAL (chỉ bài mới / đổi content)
  score   : sentiment_label_model/inference/score_equity_news.py --incremental (chỉ bài equity mới / đổi content)
  r2      : db/push_content.py (chỉ đẩy file tháng đổi)
  neon    : db/load_data.py --scores <file điểm> --model-version <tên model>
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CRAWL_DIR = ROOT / "Crawler" / "data"
CLEAN_DIR = ROOT / "data_news" / "clean"
FIRM_DIR = ROOT / "data_news" / "firm_extract"
LOOKUP_DIR = ROOT / "data_news"
RUNS_DIR = ROOT / "data_news" / "pipeline_runs"
CLEAN_NB = ROOT / "EDA_clean" / "clean_content.ipynb"
EXTRACT_NB = ROOT / "Firm_extractor" / "extract_firm.ipynb"
TAGGED_HASHES = FIRM_DIR / "tagged_hashes.csv"
# Tập link của file thô mà kho sạch đang phản ánh (ghi sau mỗi lần làm sạch thành công)
CLEAN_STATE = RUNS_DIR / "clean_state.json"
# Dấu vân tay đầu vào của lần R2 + Neon thành công gần nhất: không đổi thì bỏ qua 2 bước đó
LOAD_STATE = RUNS_DIR / "load_state.json"
EQUITY_FILE = FIRM_DIR / "equity_news_articles.csv"

# Chấm sentiment. Script tự giữ data_news/sentiment/scored_state.json: model đổi thì báo lỗi (không tự chấm lại
# cả kho); equity_news_articles.csv + kho sạch không đổi từ lần chấm trước thì in "Chấm: không đổi ..." rồi thoát.
SCORE_SCRIPT = ROOT / "sentiment_label_model" / "inference" / "score_equity_news.py"
SCORES_FILE = ROOT / "data_news" / "sentiment" / "article_scores_E3.parquet"
MODEL_VERSION = "E3-article"
SCORE_UNCHANGED = "Chấm: không đổi"

SITES = ("vietstock", "stockbiz", "baodautu", "dantri")
# Tham số thêm cho lệnh crawl tiếp của từng trang (không truyền --start)
CRAWL_ARGS = {
    "vietstock": [],
    # Doanh nghiệp + Kinh tế (vi-mo; người dùng giữ lại mục này 07/12/2026). Thị trường + Tài chính không crawl.
    # Không truyền thì crawler quét cả 4 mục.
    "stockbiz": ["--categories", "doanh-nghiep", "vi-mo"],
    "baodautu": [],
    "dantri": ["--delay", "6"],  # robots.txt ghi 1 s, thực tế cần 6 s mới không bị chặn
}
CRAWL_TIMEOUT_S = 2 * 3600  # quá thì gửi Ctrl+C: crawler tự gộp bài đã tải vào file chính rồi dừng
CLEAN_PARAMS = ("SITES_TO_RUN", "REFRESH_SIGNATURES", "RUN_CLEAN")
EXTRACT_PARAMS = ("INCREMENTAL", "RUN_ID", "RUN_EXTRACT", "RUN_FILTER")


class StepError(Exception):
    """Lỗi của 1 bước: thông báo ngắn hiện trên web."""


def raw_path(site: str) -> Path:
    return CRAWL_DIR / f"{site}_news.parquet"


def clean_path(site: str) -> Path:
    return CLEAN_DIR / f"{site}_clean.parquet"


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def raw_links(site: str) -> set[str]:
    path = raw_path(site)
    if not path.exists():
        return set()
    return set(pd.read_parquet(path, columns=["link"])["link"].dropna())


def links_digest(links: set[str]) -> str:
    return hashlib.sha1("\n".join(sorted(links)).encode("utf-8")).hexdigest()


def running_crawlers() -> set[str]:
    """Trang đang có crawl_<trang>.py chạy (ví dụ crawler dantri người dùng tự chạy): không chạy bản thứ hai."""
    out = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True, check=False).stdout
    return {site for site in SITES if any(f"crawl_{site}.py" in line for line in out.splitlines())}


def tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except FileNotFoundError:
        return ""


# ---------------------------------------------------------------------------
# 1. Crawl
# ---------------------------------------------------------------------------


def crawl(run, sites: list[str]) -> dict[str, int]:
    """Crawl tiếp các trang song song (mỗi trang 1 tiến trình). Trả số bài mới theo trang."""
    busy = running_crawlers() & set(sites)
    todo = [site for site in sites if site not in busy]
    for site in sorted(busy):
        run.warn(f"{site}: đang có crawl_{site}.py chạy sẵn, bỏ qua crawl trang này")
    if not todo:
        return {}

    before = {site: raw_links(site) for site in todo}
    procs: dict[str, subprocess.Popen] = {}
    for site in todo:
        cmd = [PY, rel(ROOT / "Crawler" / f"crawl_{site}.py"), *CRAWL_ARGS[site]]
        log_path = run.dir / f"crawl_{site}.log"
        run.log(f"$ {' '.join(cmd[1:])}  (log: {log_path.name})")
        with open(log_path, "w", encoding="utf-8") as log:
            procs[site] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        run.children.append(procs[site])

    deadline = time.monotonic() + CRAWL_TIMEOUT_S
    interrupted = False
    while any(proc.poll() is None for proc in procs.values()):
        if not interrupted and time.monotonic() > deadline:
            run.warn(f"crawl quá {CRAWL_TIMEOUT_S // 60} phút: dừng (bài đã tải vẫn được gộp vào file)")
            for proc in procs.values():
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            interrupted = True
        running = [site for site, proc in procs.items() if proc.poll() is None]
        run.detail("crawl", "đang crawl: " + ", ".join(running))
        time.sleep(3)

    new: dict[str, int] = {}
    failed = []
    for site, proc in procs.items():
        new[site] = len(raw_links(site) - before[site])
        run.log(f"{site}: +{new[site]} bài mới, mã thoát {proc.returncode}")
        if proc.returncode != 0:
            failed.append(site)
            run.log(f"--- cuối crawl_{site}.log ---\n{tail(run.dir / f'crawl_{site}.log')}")
    if failed and len(failed) == len(procs) and not any(new.values()):
        raise StepError(f"crawl lỗi ở {', '.join(failed)} (xem crawl_<trang>.log)")
    for site in failed:
        run.warn(f"{site}: crawl dừng có lỗi (mã thoát {procs[site].returncode}); bài đã tải vẫn được dùng")
    return new


# ---------------------------------------------------------------------------
# 2-3. Chạy notebook (papermill)
# ---------------------------------------------------------------------------


def notebook_params(path: Path) -> set[str]:
    """Tên biến gán trong ô có tag "parameters" của notebook (rỗng nếu chưa có ô đó)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if "parameters" in cell.get("metadata", {}).get("tags", []):
            names = set()
            for node in ast.parse("".join(cell["source"])).body:
                targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
                names.update(t.id for t in targets if isinstance(t, ast.Name))
            return names
    return set()


def check_notebook(path: Path, names: tuple[str, ...]) -> None:
    missing = [name for name in names if name not in notebook_params(path)]
    if missing:
        raise StepError(f"{rel(path)} chưa có ô tham số (tag 'parameters') với {', '.join(missing)}")


class _LogToRun(logging.Handler):
    def __init__(self, run):
        super().__init__()
        self.run = run

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage().rstrip()
        if message:
            self.run.log(message)


def run_notebook(run, path: Path, parameters: dict) -> None:
    """Chạy notebook không giao diện, cwd = thư mục notebook; bản đã chạy (có output) lưu vào thư mục lần chạy."""
    import papermill as pm

    output = run.dir / path.name
    run.log(f"papermill {rel(path)} -> {rel(output)} {parameters}")
    handler = _LogToRun(run)
    logger = logging.getLogger("papermill")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        pm.execute_notebook(str(path), str(output), parameters=parameters, cwd=str(path.parent),
                            kernel_name="python3", progress_bar=False, log_output=True, request_save_on_cell_execute=True)
    except pm.PapermillExecutionError as exc:
        raise StepError(f"{path.name} lỗi ở ô {exc.exec_count}: {exc.ename}: {str(exc.evalue)[:200]}") from exc
    finally:
        logger.removeHandler(handler)


def stale_sites(new: dict[str, int]) -> tuple[list[str], dict[str, str]]:
    """Trang cần làm sạch: có bài mới lần này, hoặc tập link file thô khác lần làm sạch thành công trước
    (lần trước dừng giữa chừng, hay người dùng tự crawl). Chưa có clean_state.json thì coi kho sạch hiện tại
    khớp file thô (trừ trang có bài mới). Trả (danh sách trang, digest tập link hiện tại của mọi trang)."""
    state = read_json(CLEAN_STATE, {})
    digests = {site: links_digest(raw_links(site)) for site in SITES}
    todo = [site for site in SITES
            if new.get(site, 0) > 0 or (site in state and state[site] != digests[site])]
    return todo, digests


def clean(run, sites: list[str], digests: dict[str, str]) -> None:
    """Làm sạch lại các trang `sites` (cả trang, cùng luật + cùng signatures.txt nên bài cũ ra y hệt), rồi ghi
    clean_state.json: tập link mà kho sạch của từng trang đang phản ánh."""
    if sites:
        check_notebook(CLEAN_NB, CLEAN_PARAMS)
        run_notebook(run, CLEAN_NB, {"SITES_TO_RUN": sites, "REFRESH_SIGNATURES": False, "RUN_CLEAN": True})
        for site in sites:
            n = pd.read_parquet(clean_path(site), columns=["link"]).shape[0]
            run.log(f"{site}: kho sạch {n:,} bài")
    state = read_json(CLEAN_STATE, {})
    state.update({site: digests[site] for site in SITES if site in sites or site not in state})
    write_json_atomic(CLEAN_STATE, state)


def needs_extract() -> bool:
    """Có file sạch nào mới hơn lần gắn mã gần nhất (tagged_hashes.csv) không."""
    if not TAGGED_HASHES.exists():
        return True
    tagged = TAGGED_HASHES.stat().st_mtime
    return any(clean_path(site).stat().st_mtime > tagged for site in SITES)


def check_extract_ready() -> None:
    check_notebook(EXTRACT_NB, EXTRACT_PARAMS)
    if not TAGGED_HASHES.exists():
        raise StepError(f"chưa có {rel(TAGGED_HASHES)}: chạy extract_firm.ipynb đầy đủ 1 lần, "
                        "hoặc ô bootstrap (phần 6, BOOTSTRAP = True)")


def extract(run) -> None:
    """Gắn mã + phân loại phần đổi (INCREMENTAL theo article_id + content_hash)."""
    check_extract_ready()
    run_notebook(run, EXTRACT_NB, {"INCREMENTAL": True, "RUN_ID": run.run_id,
                                   "RUN_EXTRACT": True, "RUN_FILTER": True, "LIMIT": None})


# ---------------------------------------------------------------------------
# 4. Chấm sentiment
# ---------------------------------------------------------------------------


def files_fingerprint(files: list[Path]) -> str:
    """sha1 của đường dẫn + kích thước + giờ sửa các file (file thiếu ghi -1)."""
    parts = []
    for path in files:
        stat = path.stat() if path.exists() else None
        parts.append(f"{rel(path)}:{stat.st_size if stat else -1}:{stat.st_mtime_ns if stat else -1}")
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()


def check_score_ready() -> None:
    """score_equity_news.py --check: có model, file điểm, scored_state.json và model khớp (không nạp model)."""
    if not SCORE_SCRIPT.exists():
        raise StepError(f"không thấy {rel(SCORE_SCRIPT)}")
    proc = subprocess.run([PY, rel(SCORE_SCRIPT), "--check"], cwd=ROOT, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, check=False, timeout=300)
    if proc.returncode != 0:
        # Dòng cuối là lý do: "Chưa sẵn sàng: chưa có content_hash / scored_state.json: chạy --bootstrap 1 lần",
        # "Chưa sẵn sàng: model đổi ..."
        lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
        reason = lines[-1].strip() if lines else f"mã thoát {proc.returncode}"
        raise StepError(f"{SCORE_SCRIPT.name} --check: {reason[:250]}")


def score(run) -> tuple[bool, str]:
    """Chấm phần bài equity mới / đổi nội dung. Trả (có chấm gì không, dòng "Chấm: ..." của script).
    Script tự so equity_news_articles.csv + kho sạch với lần chấm trước: không đổi thì thoát ngay (~0,5 s)."""
    lines = run_script(run, "score", [rel(SCORE_SCRIPT), "--incremental"])
    summary = next((line.strip() for line in reversed(lines) if line.strip().startswith("Chấm:")), "")
    return not summary.startswith(SCORE_UNCHANGED), summary or "đã chấm phần đổi"


# ---------------------------------------------------------------------------
# 5-6. R2 + Neon
# ---------------------------------------------------------------------------


def load_fingerprint() -> str:
    """Kích thước + giờ sửa của mọi file mà push_content.py / load_data.py đọc (cả file điểm)."""
    files = [clean_path(site) for site in SITES]
    files += [EQUITY_FILE, FIRM_DIR / "firm_symbols.csv", SCORES_FILE]
    files += sorted(LOOKUP_DIR.glob("*.csv"))
    return files_fingerprint(files)


def run_script(run, step: str, args: list[str]) -> list[str]:
    """Chạy 1 script Python (đường dẫn tính từ gốc repo), chép output vào update.log và <step>.log; trả các dòng
    output. Mã thoát khác 0 thì StepError với dòng cuối của output."""
    cmd = [PY, *args]
    log_path = run.dir / f"{step}.log"
    run.log(f"$ {' '.join(args)}")
    lines: list[str] = []
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        run.children.append(proc)
        for line in proc.stdout:
            line = line.rstrip("\n")
            log.write(line + "\n")
            lines.append(line)
            run.log(line)
        proc.wait()
    if proc.returncode != 0:
        last = next((line for line in reversed(lines) if line.strip()), "")
        raise StepError(f"{Path(args[0]).name} lỗi (mã {proc.returncode}): {last[:200]}")
    return lines


def push_r2(run, dry_run: bool) -> str:
    lines = run_script(run, "r2", ["db/push_content.py", *(["--dry-run"] if dry_run else [])])
    for line in lines:
        if "file mới" in line and "file đổi" in line:
            return line.strip()
    return next((line.strip() for line in reversed(lines) if line.strip()), "")


def load_neon(run, dry_run: bool) -> str:
    """Nạp kho + cặp bài–mã + điểm. Chạy thật luôn kèm file điểm (preflight đã kiểm có file); chạy thử mà chưa có
    file điểm thì kiểm phần còn lại."""
    args = ["db/load_data.py"]
    if SCORES_FILE.exists() or not dry_run:
        args += ["--scores", rel(SCORES_FILE), "--model-version", MODEL_VERSION]
    if dry_run:
        args.append("--dry-run")
    lines = run_script(run, "neon", args)
    for line in lines:
        if line.startswith("Thay đổi:"):
            try:
                n = ast.literal_eval(line.split(":", 1)[1].strip())
            except (ValueError, SyntaxError):
                return line.strip()
            text = (f"{n.get('articles_new', 0):,} bài mới, {n.get('articles_updated', 0):,} sửa, "
                    f"{n.get('articles_deleted', 0):,} xoá, {n.get('scored_new', 0):,} điểm mới")
            if n.get("scored_updated") or n.get("scored_deleted"):
                text += f" ({n.get('scored_updated', 0):,} điểm đổi, {n.get('scored_deleted', 0):,} điểm xoá)"
            return f"{text} (run_id {n.get('run_id')})"
    return "chạy thử: đã đọc và kiểm tra, không kết nối database" if dry_run else ""
