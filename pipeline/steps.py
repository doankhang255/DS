"""Phần dùng chung cho pipeline/online.py (nút Cập nhật chạy trên GitHub Actions): đường dẫn notebook / script,
tham số crawler, và cách chạy notebook (papermill) / script con, chép output vào log của lần chạy.

Hàm nhận `run` (online.OnlineRun: run.dir, run.log(), run.children). Lỗi làm hỏng bước thì raise StepError(thông báo
ngắn cho web); chi tiết nằm trong update.log và log riêng của từng bước.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CLEAN_NB = ROOT / "EDA_clean" / "clean_content.ipynb"
EXTRACT_NB = ROOT / "Firm_extractor" / "extract_firm.ipynb"
SCORE_SCRIPT = ROOT / "sentiment_label_model" / "inference" / "score_equity_news.py"
MODEL_VERSION = "E3-article"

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


class StepError(Exception):
    """Lỗi của 1 bước: thông báo ngắn hiện trên web."""


def rel(path: Path) -> str:
    """Rút gọn đường dẫn để in ra."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def write_json_atomic(path: Path, data) -> None:
    """Ghi file JSON an toàn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def tail(path: Path, n: int = 15) -> str:
    """Đọc vài dòng cuối của file log."""
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except FileNotFoundError:
        return ""


def notebook_params(path: Path) -> set[str]:
    """Lấy tên các tham số mà notebook nhận."""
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
    """Báo lỗi nếu notebook thiếu tham số cần truyền."""
    missing = [name for name in names if name not in notebook_params(path)]
    if missing:
        raise StepError(f"{rel(path)} chưa có ô tham số (tag 'parameters') với {', '.join(missing)}")


class _LogToRun(logging.Handler):
    def __init__(self, run):
        """Nối log của papermill vào lần chạy."""
        super().__init__()
        self.run = run

    def emit(self, record: logging.LogRecord) -> None:
        """Chuyển từng dòng log sang log của lần chạy."""
        message = record.getMessage().rstrip()
        if message:
            self.run.log(message)


def run_notebook(run, path: Path, parameters: dict) -> None:
    """Chạy notebook bằng papermill, lưu bản đã chạy; lỗi thì báo ô nào lỗi."""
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


def run_script(run, step: str, args: list[str]) -> list[str]:
    """Chạy script Python con, chép output vào log; mã thoát khác 0 thì báo lỗi."""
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
