"""Đẩy trạng thái nhỏ + model lên Cloudflare R2 cho nút Cập nhật chạy trên mạng (pipeline/online.py tải về).

    state/v1/   signatures.txt (làm sạch), vn_stock_symbols.csv, name_history.csv, subsidiary_names.csv (gắn mã),
                tagged_rules.json (vân tay luật gắn mã), scored_state.json (vân tay model + cách chấm)
    models/E3-article/   các file model chấm sentiment (không có training_args.bin)

Mỗi thư mục có _manifest.json: {file: {sha256, bytes}}, ghi sau cùng. Pipeline kiểm sha256 khi tải; file model đã có
trong cache máy chạy mà cùng sha256 thì không tải lại.

Chạy tay mỗi khi các file trên đổi trên Mac (sửa bảng tra cứu, đếm lại chữ ký, đổi luật gắn mã, đổi model):

    python db/push_state.py --dry-run          # so với manifest trên R2, in việc sẽ làm
    python db/push_state.py                    # đẩy cả state và model (chỉ file khác sha256)
    python db/push_state.py --only state       # chỉ state/v1
    python db/push_state.py --local DIR        # ghi ra thư mục trên máy thay vì R2 (để thử)

Kết nối: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET trong .env.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from push_content import MANIFEST, open_store
import load_data as ld

STATE_PREFIX = "state/v1"
MODEL_VERSION = "E3-article"
MODEL_PREFIX = f"models/{MODEL_VERSION}"
MODEL_DIR = ld.ROOT / "sentiment_label_model" / "Model_Output" / "phobert_finetuned_ground_truth"
# Cùng danh sách MODEL_FILES của sentiment_label_model/inference/score_equity_news.py
MODEL_FILES = ("config.json", "model.safetensors", "vocab.txt", "bpe.codes", "added_tokens.json", "tokenizer_config.json")
STATE_FILES = {
    "signatures.txt": ld.DATA_DIR / "clean" / "signatures.txt",
    "vn_stock_symbols.csv": ld.DATA_DIR / "vn_stock_symbols.csv",
    "name_history.csv": ld.DATA_DIR / "name_history.csv",
    "subsidiary_names.csv": ld.DATA_DIR / "subsidiary_names.csv",
    "tagged_rules.json": ld.DATA_DIR / "firm_extract" / "tagged_rules.json",
    "scored_state.json": ld.DATA_DIR / "sentiment" / "scored_state.json",
}
CONTENT_TYPES = {".txt": "text/plain; charset=utf-8", ".csv": "text/csv; charset=utf-8", ".json": "application/json"}


def sha256_file(path: Path) -> str:
    """Tính sha256 của 1 file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def push(store, files: dict[str, Path], dry_run: bool) -> None:
    """Đẩy các file có thay đổi lên R2, rồi ghi manifest."""
    raw = store.get(MANIFEST) if store else None
    old = json.loads(raw)["files"] if raw else {}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        sys.exit(f"Thiếu file: {missing}")
    entries = {name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for name, path in files.items()}
    todo = [name for name, entry in entries.items() if old.get(name, {}).get("sha256") != entry["sha256"]]
    where = store.name() if store else "(chưa kết nối)"
    print(f"{where}: {len(todo)} file cần đẩy {todo}, giữ nguyên {len(entries) - len(todo)}")
    if dry_run or not todo:
        return
    for name in todo:
        path = files[name]
        store.put_file(name, path, CONTENT_TYPES.get(path.suffix, "application/octet-stream"))
        print(f"  đã đẩy {name} ({entries[name]['bytes'] / 1e6:,.1f} MB)")
    manifest = {"version": 1, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": entries}
    store.put(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"), "application/json")


def main() -> None:
    """Đẩy trạng thái (chữ ký, bảng tra cứu) và model lên R2, cho máy GitHub dùng."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["state", "model"], help="chỉ đẩy 1 phần (mặc định cả hai)")
    parser.add_argument("--dry-run", action="store_true", help="chỉ in việc sẽ làm, không ghi")
    parser.add_argument("--local", type=Path, help="ghi ra thư mục này trên máy thay vì R2")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(ld.ROOT / ".env")
    jobs = []
    if args.only in (None, "state"):
        jobs.append((STATE_PREFIX, STATE_FILES))
    if args.only in (None, "model"):
        jobs.append((MODEL_PREFIX, {name: MODEL_DIR / name for name in MODEL_FILES}))
    for prefix, files in jobs:
        store = open_store(prefix, args.local)
        if store is None and not args.dry_run:
            sys.exit("Thiếu biến R2_* trong .env (hoặc dùng --local DIR)")
        push(store, files, args.dry_run)


if __name__ == "__main__":
    main()
