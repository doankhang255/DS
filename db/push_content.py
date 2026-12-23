"""Đẩy content + sapo của kho sạch lên Cloudflare R2 (docs/ke_hoach_luu_tru_neon_r2.pdf, cách B).

Mỗi trang mỗi tháng 1 file: <prefix>/<trang>/<YYYY-MM>.parquet, prefix mặc định content/v1.
- <trang> = vietstock | stockbiz | dantri | baodautu (theo domain_norm); tháng theo publication_date giờ Việt Nam,
  giống bảng articles trên Neon, nên backend ghép được đường dẫn từ sources.domain + publication_date.
- Cột: article_id, link, content_hash, description, content. Sắp theo article_id, nhóm dòng 500, nén zstd:
  đọc 1 bài chỉ đọc 1 nhóm dòng.
- <prefix>/_manifest.json: mỗi file có số bài, group_hash = sha256 các dòng "article_id:content_hash" đã sắp,
  sha256 và kích thước file. Ghi sau khi đẩy xong file, nên người đọc theo manifest không gặp bộ file dở.

Chỉ đẩy nhóm có group_hash khác manifest; file của nhóm không còn bài thì xoá sau khi ghi manifest. Trang
không có trong lần chạy (chỉ định vài file kho) giữ nguyên. Từ chối nếu số bài của 1 trang giảm quá
--max-delete-share, trừ khi có --force-delete.

    python db/push_content.py --dry-run                 # so với manifest trên R2, in việc sẽ làm, không ghi
    python db/push_content.py                           # đẩy lên R2
    python db/push_content.py --prefix test/content/v1  # thử vào thư mục test/ của bucket
    python db/push_content.py --local DIR               # ghi ra thư mục trên máy thay vì R2
    python db/push_content.py --verify                  # so từng nhóm (trang, tháng) với bảng articles trên Neon
    python db/push_content.py --merge --corpus W/clean/*.parquet   # nút Cập nhật trên mạng: gộp bài mới vào
                                                        # file tháng đang có, không xoá gì (pipeline/online.py)

Chạy trước db/load_data.py, để bài nào có trên Neon cũng đã có content trên R2.
Kết nối: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET (và DATABASE_URL_DIRECT cho --verify)
trong .env.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import load_data as ld   # cùng article_id, content_hash, giờ Việt Nam và kho đầu vào với lần nạp Neon

DEFAULT_PREFIX = "content/v1"
MANIFEST = "_manifest.json"
SITES = {"vietstock.vn": "vietstock", "stockbiz.vn": "stockbiz", "dantri.com.vn": "dantri", "baodautu.vn": "baodautu"}
SCHEMA = pa.schema([("article_id", pa.string()), ("link", pa.string()), ("content_hash", pa.string()),
                    ("description", pa.string()), ("content", pa.string())])
ROW_GROUP = 500
PARQUET_TYPE = "application/vnd.apache.parquet"
R2_VARS = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")


# ---------------------------------------------------------------- nơi lưu: R2 hoặc thư mục trên máy

class R2Store:
    def __init__(self, prefix: str):
        """Kết nối tới bucket R2."""
        import boto3
        from botocore.config import Config

        self.bucket, self.prefix = os.environ["R2_BUCKET"], prefix
        self.client = boto3.client(
            "s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
            config=Config(retries={"max_attempts": 5, "mode": "standard"}, max_pool_connections=16,
                          request_checksum_calculation="when_required", response_checksum_validation="when_required"))

    def name(self) -> str:
        """Tên nơi lưu để in ra."""
        return f"r2://{self.bucket}/{self.prefix}"

    def read_manifest(self) -> dict | None:
        """Đọc file manifest (danh sách file và mã kiểm tra)."""
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=f"{self.prefix}/{MANIFEST}")["Body"].read()
        except self.client.exceptions.NoSuchKey:
            return None
        return json.loads(body)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        """Ghi dữ liệu lên R2."""
        self.client.put_object(Bucket=self.bucket, Key=f"{self.prefix}/{key}", Body=data, ContentType=content_type)

    def get(self, key: str) -> bytes | None:
        """Đọc dữ liệu từ R2, không có thì trả None."""
        try:
            return self.client.get_object(Bucket=self.bucket, Key=f"{self.prefix}/{key}")["Body"].read()
        except self.client.exceptions.NoSuchKey:
            return None

    def put_file(self, key: str, path: Path, content_type: str) -> None:
        """Tải 1 file lớn lên R2."""
        self.client.upload_file(str(path), self.bucket, f"{self.prefix}/{key}", ExtraArgs={"ContentType": content_type})

    def get_file(self, key: str, path: Path) -> None:
        """Tải 1 file từ R2 về."""
        self.client.download_file(self.bucket, f"{self.prefix}/{key}", str(path))

    def delete(self, key: str) -> None:
        """Xóa 1 file trên R2."""
        self.client.delete_object(Bucket=self.bucket, Key=f"{self.prefix}/{key}")


class LocalStore:
    def __init__(self, root: Path, prefix: str):
        """Dùng thư mục trên máy thay cho R2, để chạy thử."""
        self.base = root / prefix

    def name(self) -> str:
        """Tên thư mục lưu."""
        return str(self.base)

    def read_manifest(self) -> dict | None:
        """Đọc manifest trong thư mục."""
        path = self.base / MANIFEST
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, key: str, data: bytes, content_type: str) -> None:
        """Ghi dữ liệu ra file."""
        path = self.base / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key: str) -> bytes | None:
        """Đọc dữ liệu từ file."""
        path = self.base / key
        return path.read_bytes() if path.exists() else None

    def put_file(self, key: str, path: Path, content_type: str) -> None:
        """Chép 1 file vào thư mục lưu."""
        self.put(key, path.read_bytes(), content_type)

    def get_file(self, key: str, path: Path) -> None:
        """Chép 1 file từ thư mục lưu ra."""
        path.write_bytes((self.base / key).read_bytes())

    def delete(self, key: str) -> None:
        """Xóa 1 file trong thư mục."""
        (self.base / key).unlink(missing_ok=True)


def open_store(prefix: str, local: Path | None = None):
    """Chọn nơi lưu: R2 hay thư mục trên máy."""
    if local:
        return LocalStore(local, prefix)
    if all(os.environ.get(name) for name in R2_VARS):
        return R2Store(prefix)
    return None


# ---------------------------------------------------------------- đọc kho, chia nhóm

def group_hash(ids, hashes) -> str:
    """Tính mã băm của cả nhóm (trang, tháng) để biết nhóm có đổi không."""
    lines = sorted(f"{a}:{h}\n" for a, h in zip(ids, hashes))
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def read_site(path: Path) -> pd.DataFrame:
    """Đọc file sạch, tính article_id, mã băm, trang và tháng của từng bài."""
    df = pd.read_parquet(path, columns=["link", "publication_date", "domain_norm", "title", "description", "content"])
    unknown = set(df["domain_norm"].unique()) - SITES.keys()
    if unknown:
        sys.exit(f"{path}: domain lạ {sorted(unknown)}")
    df["article_id"] = df["link"].map(ld.article_id)
    df["content_hash"] = ld.content_hashes(df)
    df["site"] = df["domain_norm"].map(SITES)
    df["month"] = ld.local_time(df["publication_date"]).dt.strftime("%Y-%m")
    if df["month"].isna().any():
        sys.exit(f"{path}: {int(df['month'].isna().sum())} bài không có ngày đăng")
    return df.drop(columns=["title", "publication_date", "domain_norm"])


def parquet_bytes(part: pd.DataFrame) -> bytes:
    """Đóng gói bài thành file parquet nén, sắp theo article_id."""
    table = pa.Table.from_pandas(part.sort_values("article_id")[SCHEMA.names], schema=SCHEMA, preserve_index=False)
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd", row_group_size=ROW_GROUP)
    return buffer.getvalue()


def plan(corpus: list[Path], old: dict, force: bool) -> tuple[dict, dict, set]:
    """So với manifest để biết file nào cần đẩy."""
    files, todo, sites, seen = {}, {}, set(), set()
    for path in corpus:
        df = read_site(path)
        file_sites = set(df["site"].unique())
        if file_sites & sites:
            sys.exit(f"{path}: trang {sorted(file_sites & sites)} có ở nhiều file kho")
        sites |= file_sites
        ids = df["article_id"]
        if ids.duplicated().any() or ids.isin(seen).any():
            sys.exit(f"{path}: article_id trùng")
        seen.update(ids)
        for (site, month), part in df.groupby(["site", "month"], sort=True):
            key = f"{site}/{month}.parquet"
            entry = {"rows": len(part), "group_hash": group_hash(part["article_id"], part["content_hash"])}
            previous = old.get(key)
            if previous and previous["group_hash"] == entry["group_hash"] and not force:
                files[key] = previous
            else:
                files[key] = entry
                todo[key] = path
        print(f"  {path.name:<28} {len(df):>8,} bài, {df.groupby(['site', 'month']).ngroups:>4} nhóm")
    return files, todo, sites


def empty_group() -> pd.DataFrame:
    """Bảng rỗng đúng các cột."""
    return pd.DataFrame({name: pd.Series(dtype="string") for name in SCHEMA.names})


def read_group(store, key: str) -> pd.DataFrame:
    """Đọc 1 file tháng từ R2."""
    data = store.get(key)
    return empty_group() if data is None else pq.read_table(io.BytesIO(data)).to_pandas()


def merge(store, manifest: dict | None, corpus: list[Path], dry_run: bool, workers: int, prefix: str) -> None:
    """Gộp bài mới vào file tháng đang có; bài trùng khóa thì lấy bản mới, không xóa bài khác."""
    started = time.time()
    new = pd.concat([read_site(path) for path in corpus], ignore_index=True)
    if new["article_id"].duplicated().any():
        sys.exit("kho đầu vào có article_id trùng")
    files = dict((manifest or {}).get("files", {}))
    groups = dict(tuple(new.groupby(["site", "month"], sort=True)))
    print(f"Gộp {len(new):,} bài vào {len(groups)} file tháng ({sum(f'{s}/{m}.parquet' in files for s, m in groups)} "
          f"file đang có) trên {store.name() if store else '(chưa kết nối)'}")
    if dry_run:
        for site, month in groups:
            print(f"  {site}/{month}.parquet: +{len(groups[(site, month)]):,} bài")
        return

    def one(item):
        """Gộp bài mới vào 1 file tháng và đẩy lên nếu có thay đổi."""
        (site, month), part = item
        key = f"{site}/{month}.parquet"
        old = read_group(store, key) if key in files else empty_group()
        merged = pd.concat([old[~old["article_id"].isin(part["article_id"])], part[SCHEMA.names]], ignore_index=True)
        merged_hash = group_hash(merged["article_id"], merged["content_hash"])
        if key in files and files[key].get("group_hash") == merged_hash:
            return key, files[key], 0, False
        data = parquet_bytes(merged)
        store.put(key, data, PARQUET_TYPE)
        entry = {"rows": len(merged), "group_hash": merged_hash,
                 "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        added = len(merged) - len(old)
        return key, entry, added, True

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, groups.items()))
    for key, entry, added, pushed in results:
        print(f"  {key}: {entry['rows']:,} bài (+{added:,}){'' if pushed else ', không đổi'}")
        files[key] = entry
    pushed_keys = [key for key, _, _, pushed in results if pushed]
    if not pushed_keys:
        print(f"Xong: file mới 0, file đổi 0, không đẩy gì. {time.time() - started:.0f}s")
        return
    new_manifest = {**(manifest or {"version": 1, "prefix": prefix, "columns": SCHEMA.names,
                                    "row_group_size": ROW_GROUP, "month_timezone": ld.TZ, "sites": SITES}),
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "n_articles": sum(e["rows"] for e in files.values()), "files": dict(sorted(files.items()))}
    store.put(MANIFEST, json.dumps(new_manifest, ensure_ascii=False, indent=1).encode("utf-8"), "application/json")
    print(f"Xong: file mới {sum(k not in (manifest or {}).get('files', {}) for k in pushed_keys)}, "
          f"file đổi {sum(k in (manifest or {}).get('files', {}) for k in pushed_keys)}, "
          f"{new_manifest['n_articles']:,} bài trên R2. {time.time() - started:.0f}s")


# ---------------------------------------------------------------- so với Neon

VERIFY_SQL = """
SELECT s.domain, to_char(a.publication_date AT TIME ZONE 'Asia/Ho_Chi_Minh', 'YYYY-MM') AS month, count(*) AS rows,
       encode(sha256(convert_to(string_agg(a.article_id::text || ':' || a.content_hash::text || E'\\n', ''
                                           ORDER BY a.article_id COLLATE "C"), 'UTF8')), 'hex') AS group_hash
FROM articles a JOIN sources s USING (source_id)
GROUP BY 1, 2
"""


def verify(manifest: dict | None, url_env: str) -> None:
    """So R2 với Neon xem có khớp không, chỉ đọc."""
    import psycopg

    if not manifest:
        sys.exit("Chưa có manifest: chưa đẩy lần nào.")
    url = os.environ.get(url_env)
    if not url:
        sys.exit(f"Thiếu biến {url_env} (đặt trong .env)")
    with psycopg.connect(url, connect_timeout=30) as conn:
        rows = conn.execute(VERIFY_SQL).fetchall()
    neon = {f"{SITES.get(domain, domain)}/{month}.parquet": {"rows": n, "group_hash": h} for domain, month, n, h in rows}
    files = manifest["files"]
    only_r2 = sorted(files.keys() - neon.keys())
    only_neon = sorted(neon.keys() - files.keys())
    differ = sorted(k for k in files.keys() & neon.keys() if files[k]["group_hash"] != neon[k]["group_hash"])
    print(f"Neon: {sum(v['rows'] for v in neon.values()):,} bài, {len(neon)} nhóm. "
          f"R2: {manifest['n_articles']:,} bài, {len(files)} file.")
    for label, keys in (("chỉ có trên R2", only_r2), ("chỉ có trên Neon", only_neon), ("khác nhau", differ)):
        if keys:
            print(f"  {len(keys)} nhóm {label}: {keys[:10]}{' ...' if len(keys) > 10 else ''}")
    if only_r2 or only_neon or differ:
        sys.exit(1)
    print("Khớp: mọi bài trên Neon có đúng content trên R2.")


# ---------------------------------------------------------------- chạy

def main() -> None:
    """Đọc tham số, chạy kiểm tra / gộp / đẩy toàn bộ; manifest ghi sau các file dữ liệu."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, nargs="+", default=[ld.DEFAULT_CORPUS],
                        help="thư mục kho sạch (đủ 4 file <trang>_clean.parquet) hoặc từng file parquet")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="thư mục trong bucket")
    parser.add_argument("--local", type=Path, help="ghi ra thư mục này trên máy thay vì R2")
    parser.add_argument("--dry-run", action="store_true", help="chỉ in việc sẽ làm, không ghi")
    parser.add_argument("--force", action="store_true", help="đẩy lại mọi file dù không đổi")
    parser.add_argument("--max-delete-share", type=float, default=0.10)
    parser.add_argument("--force-delete", action="store_true")
    parser.add_argument("--verify", action="store_true", help="so manifest với bảng articles trên Neon, không đẩy")
    parser.add_argument("--url-env", default="DATABASE_URL_DIRECT", help="biến chứa chuỗi kết nối Neon (--verify)")
    parser.add_argument("--workers", type=int, default=8, help="số file đẩy song song")
    parser.add_argument("--merge", action="store_true",
                        help="kho chỉ gồm bài mới / đổi: gộp vào file tháng đang có, không xoá (nút Cập nhật trên mạng)")
    args = parser.parse_args()
    prefix = args.prefix.strip("/")

    from dotenv import load_dotenv

    load_dotenv(ld.ROOT / ".env")
    missing = [name for name in R2_VARS if not os.environ.get(name)]
    store = open_store(prefix, args.local)
    if store:
        pass
    elif args.dry_run:
        store = None
        print(f"Chưa có {', '.join(missing)} trong .env: so với manifest rỗng (coi như đẩy lần đầu).")
    else:
        sys.exit(f"Thiếu biến {', '.join(missing)} trong .env (hoặc dùng --local DIR)")

    manifest = store.read_manifest() if store else None
    if args.verify:
        verify(manifest, args.url_env)
        return

    if args.merge:
        merge(store, manifest, ld.corpus_files(args.corpus, need_all=False), args.dry_run, args.workers, prefix)
        return

    started = time.time()
    corpus = ld.corpus_files(args.corpus)
    print(f"Nơi lưu: {store.name() if store else '(chưa kết nối)'}")
    print("Đọc kho:")
    old = (manifest or {}).get("files", {})
    files, todo, sites = plan(corpus, old, args.force)
    for key, entry in old.items():
        if key.split("/")[0] not in sites:
            files[key] = entry
    removed = sorted(k for k in old if k.split("/")[0] in sites and k not in files)

    print(f"\nSo với manifest ({'chưa có' if not manifest else manifest['updated_at']}):")
    print(f"  file mới {sum(k not in old for k in todo)}, file đổi {sum(k in old for k in todo)}, "
          f"giữ nguyên {len(files) - len(todo)}, xoá {len(removed)}")
    blocked = []
    for site in sorted(sites):
        before = sum(e["rows"] for k, e in old.items() if k.startswith(f"{site}/"))
        after = sum(e["rows"] for k, e in files.items() if k.startswith(f"{site}/"))
        print(f"  {site:<10} {before:>8,} -> {after:>8,} bài")
        if before and before - after > args.max_delete_share * before:
            blocked.append(site)
    print(f"Lượt 1 (đọc + so): {time.time() - started:.0f}s")
    if blocked and not args.force_delete:
        sys.exit(f"Số bài của {blocked} giảm quá {args.max_delete_share:.0%}: kiểm tra lại kho, "
                 "hoặc chạy lại với --force-delete.")
    if args.dry_run:
        return
    if manifest and not todo and not removed and files == old:
        print("Không có gì thay đổi, không ghi.")
        return

    sent_bytes = 0
    by_path: dict[Path, list[str]] = {}
    for key, path in todo.items():
        by_path.setdefault(path, []).append(key)
    with ThreadPoolExecutor(args.workers) as pool:
        for path, keys in by_path.items():
            df = read_site(path)
            groups = dict(tuple(df.groupby(["site", "month"])))
            futures = []
            for key in keys:
                site, month = key.removesuffix(".parquet").split("/")
                data = parquet_bytes(groups[(site, month)])
                files[key] = {**files[key], "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                sent_bytes += len(data)
                futures.append(pool.submit(store.put, key, data, PARQUET_TYPE))
            for future in futures:
                future.result()
            print(f"  đã đẩy {path.name:<28} {len(keys):>4} file  ({time.time() - started:.0f}s)")

    new_manifest = {
        "version": 1, "prefix": prefix, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": [p.name for p in corpus], "n_articles": sum(e["rows"] for e in files.values()),
        "columns": SCHEMA.names, "row_group_size": ROW_GROUP, "month_timezone": ld.TZ, "sites": SITES,
        "files": dict(sorted(files.items())),
    }
    store.put(MANIFEST, json.dumps(new_manifest, ensure_ascii=False, indent=1).encode("utf-8"), "application/json")
    for key in removed:
        store.delete(key)
    print(f"\nXong: {len(todo)} file ({sent_bytes / 1e6:,.0f} MB) + manifest, xoá {len(removed)} file. "
          f"{new_manifest['n_articles']:,} bài trên {store.name()}. Tổng {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
