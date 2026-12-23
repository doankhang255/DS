"""Phần dùng chung cho các crawler (stockbiz, baodautu, dantri; vietstock dùng phần lưu file).

Mỗi crawl_<trang>.py khai báo NAME, DOMAIN, DEFAULT_DELAY, list_batches(fetcher, start, end, resume) ->
(nhãn, [(link, category), ...]), parse_article(content, link, category) -> dict theo RAW_COLUMNS; tuỳ chọn
add_arguments(parser), configure(args), COLUMNS. Rồi gọi run(module).

Mỗi trang 1 file thô <out-dir>/<NAME>_news.parquet. Lúc crawl ghi dần file tạm <NAME>_parts/part-*.parquet,
khi dừng (kể cả Ctrl+C) gộp vào file chính rồi xoá. Mặc định crawl tiếp từ ngày mới nhất của từng mục trong
file (lùi RECRAWL_DAYS ngày) tới hôm nay; --start để crawl bù. File tên cũ (_articles.jsonl,
_dataset_news.parquet, bản 9 cột đã làm sạch) vẫn đọc và gộp được.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests
from lxml import html as lxml_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = Path(__file__).resolve().parent / "data"
# Muốn ghi liên hệ cho trang báo thì đặt biến môi trường CRAWLER_USER_AGENT
USER_AGENT = os.environ.get("CRAWLER_USER_AGENT", "Mozilla/5.0 (research crawler)")

RAW_COLUMNS = [
    "link",
    "domain",
    "category",
    "title",
    "description",
    "keywords",
    "publication_date",
    "year",
    "content",
]

DEFAULT_START = date(2010, 1, 1)  # file còn trống thì crawl từ ngày này
RECRAWL_DAYS = 3  # crawl tiếp: lùi từng ấy ngày (bài đăng muộn, bài lần trước lỗi)
PART_FLUSH_EVERY = 20  # bị kill cứng chỉ mất tối đa ngần ấy bài chưa ghi

TIMEZONE_SUFFIX_PATTERN = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")
FRACTION_PATTERN = re.compile(r"\.\d+$")
NON_BODY_TAGS = {"figure", "figcaption", "table"}  # <p> trong các thẻ này không thuộc thân bài


class NetworkDown(RuntimeError):
    """Quá nhiều lỗi kết nối liên tiếp: bị chặn / mất mạng."""


class SectionDown(NetworkDown):
    """Trang chủ vẫn vào được nhưng quá nhiều bài liền nhau không tải được (bài hỏng phía trang). Trang crawl theo
    từng mục (site.sections) thì bỏ mục đang crawl, sang mục sau; trang khác thì dừng như NetworkDown."""


class Fetcher:
    def __init__(
        self,
        min_interval: float,
        timeout: float = 30.0,
        retries: int = 4,
        proxy: str | None = None,
        max_consecutive_errors: int = 8,
        max_failed_links: int = 4,
    ) -> None:
        """Tạo phiên HTTP; đặt khoảng cách giữa 2 request, số lần thử lại, ngưỡng lỗi và proxy."""
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        if proxy:
            self.session.proxies.update({"http": proxy, "https": proxy})
        self.min_interval = min_interval
        self.timeout = timeout
        self.retries = retries
        self.max_consecutive_errors = max_consecutive_errors
        self.max_failed_links = max_failed_links
        self._consecutive_errors = 0
        self._failed_links = 0
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _note_result(self, error: bool, url: str = "") -> None:
        """Đếm lỗi kết nối liên tiếp. Quá ngưỡng mà trang chủ cũng không vào được thì báo NetworkDown."""
        with self._lock:
            if not error:
                self._consecutive_errors = 0
                self._failed_links = 0
                return
            self._consecutive_errors += 1
            if self._consecutive_errors < self.max_consecutive_errors:
                return
            count = self._consecutive_errors
            self._consecutive_errors = 0
        home = self._home(url)
        if not self._reachable(home):
            raise NetworkDown(
                f"{count} loi ket noi lien tiep, {home} cung khong vao duoc: trang khong truy cap duoc tu mang nay "
                "(thu --proxy, bat VPN hoac doi mang)"
            )
        print(f"  [bo qua] {count} loi lien tiep nhung {home} van vao duoc: coi la bai hong phia trang, crawl tiep")

    def _note_failed_link(self, url: str) -> None:
        """Đếm số bài liên tiếp không tải được. Quá ngưỡng mà trang chủ vẫn vào được thì báo SectionDown để bỏ mục
        đó."""
        with self._lock:
            self._failed_links += 1
            if self._failed_links < self.max_failed_links:
                return
            count = self._failed_links
            self._failed_links = 0
        home = self._home(url)
        if not self._reachable(home):
            raise NetworkDown(f"{count} bai lien tiep khong tai duoc, {home} cung khong vao duoc")
        raise SectionDown(f"{count} bai lien tiep khong tai duoc du {home} van vao duoc")

    @staticmethod
    def _home(url: str) -> str:
        """Lấy địa chỉ trang chủ từ một link."""
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.netloc}/"

    def _reachable(self, url: str) -> bool:
        """Gửi 1 request kiểm tra trang có trả lời không, không thử lại."""
        self._wait_for_slot()
        if self.stop_event.is_set():
            return False
        try:
            return self._send("GET", url).ok
        except requests.RequestException:
            return False

    def _wait_for_slot(self) -> None:
        """Giữ khoảng cách tối thiểu giữa 2 request, dùng chung cho mọi luồng."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_slot)
            self._next_slot = start + self.min_interval
        if start > now:
            self.stop_event.wait(start - now)

    def _send(self, method: str, url: str, **kwargs) -> requests.Response:
        """Gửi request; ở luồng chính thì chạy qua luồng phụ để Ctrl+C dừng được ngay."""
        if threading.current_thread() is not threading.main_thread():
            return self.session.request(method, url, timeout=self.timeout, **kwargs)
        box: dict = {}

        def target() -> None:
            """Gửi request trong luồng phụ, cất kết quả hoặc lỗi để luồng chính lấy."""
            try:
                box["response"] = self.session.request(method, url, timeout=self.timeout, **kwargs)
            except BaseException as error:  # noqa: BLE001
                box["error"] = error

        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        while worker.is_alive():
            worker.join(0.2)
        if "error" in box:
            raise box["error"]
        return box["response"]

    def request(self, method: str, url: str, **kwargs) -> requests.Response | None:
        """Gửi request và tự thử lại khi lỗi mạng hoặc mã 429/5xx, mỗi lần chờ lâu hơn. Hết lượt thì trả None."""
        network_error = False
        for attempt in range(self.retries):
            self._wait_for_slot()
            if self.stop_event.is_set():
                return None
            last = attempt + 1 == self.retries
            try:
                response = self._send(method, url, **kwargs)
            except requests.RequestException as error:
                print(f"  [loi mang] {url} ({error.__class__.__name__}), thu lai {attempt + 1}/{self.retries}")
                network_error = True
                self._note_result(error=True, url=url)
                if not last:
                    self.stop_event.wait(2 ** attempt * 2)
                continue
            network_error = False
            self._note_result(error=False)
            if response.status_code in (429, 500, 502, 503, 504):
                print(f"  [http {response.status_code}] {url}, thu lai {attempt + 1}/{self.retries}")
                if not last:
                    self.stop_event.wait(2 ** attempt * 5)
                continue
            return response
        if network_error and not self.stop_event.is_set():
            self._note_failed_link(url)
        return None


def iter_months(start: date, end: date):
    """Lần lượt trả (năm, tháng) từ ngày đầu tới ngày cuối."""
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


# ---------------------------------------------------------------------------
# Đọc trang bài
# ---------------------------------------------------------------------------


def parse_html(content: bytes):
    """Đọc nội dung trang thành cây HTML, mã hóa UTF-8."""
    return lxml_html.fromstring(content, parser=lxml_html.HTMLParser(encoding="utf-8"))


def first_attribute(document, xpath: str) -> str:
    """Lấy giá trị thuộc tính đầu tiên khớp XPath, gộp khoảng trắng."""
    values = document.xpath(xpath)
    return " ".join(html.unescape(values[0]).split()) if values else ""


def first_text(document, xpath: str) -> str:
    """Lấy chữ của phần tử đầu tiên khớp XPath."""
    nodes = document.xpath(xpath)
    return " ".join(nodes[0].text_content().split()) if nodes else ""


def ld_json_value(document, key: str) -> str:
    """Lấy giá trị của một khóa (vd datePublished) trong khối JSON-LD của trang."""
    pattern = re.compile(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"')
    for script in document.xpath('//script[@type="application/ld+json"]/text()'):
        match = pattern.search(script)
        if match:
            return html.unescape(json.loads(f'"{match.group(1)}"')).strip()
    return ""


def normalize_datetime(raw: str) -> str:
    """Đưa chuỗi ngày giờ về một dạng: bỏ múi giờ, chữ T và phần lẻ của giây."""
    value = TIMEZONE_SUFFIX_PATTERN.sub("", raw.strip()).replace("T", " ")
    return FRACTION_PATTERN.sub("", value)


def keywords_json(raw: str) -> str:
    """Đổi chuỗi từ khóa "a, b" thành JSON."""
    tags = {}
    for tag_name in raw.split(","):
        tag_name = " ".join(tag_name.split())
        if tag_name:
            tags.setdefault(tag_name, "")
    return json.dumps(tags, ensure_ascii=False) if tags else ""


def paragraphs(container, skip_classes: set[str] = frozenset(), skip_ancestor_classes: set[str] = frozenset()) -> str:
    """Ghép các thẻ <p> thành nội dung bài, mỗi đoạn 1 dòng; bỏ chú thích ảnh, bảng."""
    if container is None:
        return ""
    lines = []
    for paragraph in container.iter("p"):
        if skip_classes.intersection((paragraph.get("class") or "").split()):
            continue
        skipped = False
        for ancestor in paragraph.iterancestors():
            if ancestor is container:
                break
            if ancestor.tag in NON_BODY_TAGS or skip_ancestor_classes.intersection(
                (ancestor.get("class") or "").split()
            ):
                skipped = True
                break
        if skipped:
            continue
        text = " ".join(paragraph.text_content().split())
        if text:
            lines.append(text)
    return "\n".join(lines)


def make_row(
    link: str,
    domain: str,
    category: str,
    title: str,
    description: str,
    keywords: str,
    publication_date: str,
    content: str,
) -> dict:
    """Tạo 1 dòng dữ liệu bài báo theo các cột chuẩn; bỏ sapo nếu trùng tiêu đề."""
    if description == title:
        description = ""
    return {
        "link": link,
        "domain": domain,
        "category": category,
        "title": title,
        "description": description,
        "keywords": keywords,
        "publication_date": publication_date,
        "year": publication_date[:4],
        "content": content,
    }


# ---------------------------------------------------------------------------
# Lưu file
# ---------------------------------------------------------------------------


class PartWriter:
    """Gom bài, cứ flush_every bài ghi 1 part-*.parquet vào `folder`."""

    def __init__(self, folder: Path, flush_every: int = PART_FLUSH_EVERY, columns: list[str] = RAW_COLUMNS) -> None:
        """Tạo bộ gom bài để ghi dần ra đĩa."""
        self.folder = folder
        self.flush_every = flush_every
        self.columns = columns
        self.rows: list[dict] = []
        self.count = 0

    def add(self, row: dict) -> None:
        """Thêm 1 bài, đủ số lượng thì ghi ra file."""
        self.rows.append(row)
        if len(self.rows) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        """Ghi các bài đang giữ thành 1 file part-*.parquet."""
        if not self.rows:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count += 1
        name = f"part-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{self.count:05d}-{uuid.uuid4().hex[:8]}.parquet"
        frame = pd.DataFrame(self.rows, columns=self.columns).astype("string")
        tmp = self.folder / (name + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, self.folder / name)
        self.rows = []


def dataset_path(output_dir: Path, name: str) -> Path:
    """Đường dẫn file thô <trang>_news.parquet."""
    return output_dir / f"{name}_news.parquet"


def parts_dir(output_dir: Path, name: str) -> Path:
    """Đường dẫn thư mục chứa các file part tạm."""
    return output_dir / f"{name}_parts"


def legacy_jsonl_path(output_dir: Path, name: str) -> Path:
    """Đường dẫn file jsonl của phiên bản cũ."""
    return output_dir / f"{name}_articles.jsonl"


def legacy_dataset_path(output_dir: Path, name: str) -> Path:
    """Đường dẫn file parquet tên cũ."""
    return output_dir / f"{name}_dataset_news.parquet"


def to_raw_columns(frame: pd.DataFrame, domain: str, columns: list[str] = RAW_COLUMNS) -> pd.DataFrame:
    """Đưa bảng về đúng bộ cột thô, mọi cột kiểu chuỗi."""
    out = frame.copy()
    if "domain" not in out.columns:
        out["domain"] = domain
    if "keywords" not in out.columns and "keywords_norm" in out.columns:
        out["keywords"] = [keywords_json(value) if isinstance(value, str) else pd.NA for value in out["keywords_norm"]]
    if pd.api.types.is_datetime64_any_dtype(out["publication_date"]):
        out["publication_date"] = out["publication_date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    if "year" not in out.columns:
        out["year"] = out["publication_date"].astype("string").str[:4]
    return out.reindex(columns=columns).astype("string")


def part_paths(output_dir: Path, name: str) -> list[Path]:
    """Liệt kê các file part chưa gộp."""
    folder = parts_dir(output_dir, name)
    return sorted(folder.glob("part-*.parquet")) if folder.exists() else []


def read_legacy_jsonl(path: Path) -> pd.DataFrame:
    """Đọc file jsonl cũ, bỏ qua dòng ghi dở."""
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def stored_paths(output_dir: Path, name: str) -> list[Path]:
    """Liệt kê các file dữ liệu chính đang có."""
    return [path for path in (dataset_path(output_dir, name), legacy_dataset_path(output_dir, name)) if path.exists()]


def load_done_links(output_dir: Path, name: str) -> set[str]:
    """Lấy tập link đã tải, để không tải lại."""
    done: set[str] = set()
    for path in [*stored_paths(output_dir, name), *part_paths(output_dir, name)]:
        done.update(pd.read_parquet(path, columns=["link"])["link"].dropna())
    done.update(read_legacy_jsonl(legacy_jsonl_path(output_dir, name))["link"].dropna())
    return done


@dataclass
class Resume:
    """Cho list_batches biết phần còn thiếu."""

    known_links: set[str]  # link đã có, cập nhật dần lúc crawl
    incremental: bool  # True: không có --start
    category_starts: dict[str, date] = field(default_factory=dict)  # mục -> ngày bắt đầu
    default_start: date = DEFAULT_START  # mục không có trong category_starts

    def start_for(self, category: str) -> date:
        """Trả ngày bắt đầu crawl của một mục."""
        return self.category_starts.get(category, self.default_start)


def latest_dates(output_dir: Path, name: str, key: str = "category") -> dict[str, date]:
    """Tìm ngày đăng mới nhất của từng mục (hoặc kênh)."""
    frames = [pd.read_parquet(path, columns=[key, "publication_date"])
              for path in [*stored_paths(output_dir, name), *part_paths(output_dir, name)]]
    frames.append(read_legacy_jsonl(legacy_jsonl_path(output_dir, name)).reindex(columns=[key, "publication_date"]))
    table = pd.concat(
        [pd.DataFrame({"key": frame[key].astype("string").fillna(""),
                       "published": pd.to_datetime(frame["publication_date"], errors="coerce", format="ISO8601")})
         for frame in frames],
        ignore_index=True,
    ).dropna(subset=["published"])
    return {value: published.date() for value, published in table.groupby("key")["published"].max().items()}


def resolve_resume(output_dir: Path, name: str, start: date | None, known_links: set[str]) -> tuple[date, Resume]:
    """Tính ngày crawl tiếp: ngày mới nhất của mỗi mục lùi 3 ngày. Có --start thì dùng ngày đó."""
    if start is not None:
        return start, Resume(known_links, incremental=False, default_start=start)
    latest = latest_dates(output_dir, name)
    if not latest:
        return DEFAULT_START, Resume(known_links, incremental=True)
    margin = timedelta(days=RECRAWL_DAYS)
    starts = {category: value - margin for category, value in latest.items()}
    resume = Resume(known_links, incremental=True, category_starts=starts, default_start=max(latest.values()) - margin)
    return min(starts.values()), resume


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Ghi file tạm rồi đổi tên, để không bao giờ có file ghi dở."""
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def export_parquet(output_dir: Path, name: str, domain: str, columns: list[str] = RAW_COLUMNS) -> pd.DataFrame:
    """Gộp file chính với các part, bỏ link trùng. Chỉ xóa part khi file mới đã có đủ bài."""
    path = dataset_path(output_dir, name)
    parts = part_paths(output_dir, name)
    frames = [pd.read_parquet(stored) for stored in stored_paths(output_dir, name)]
    frames.append(read_legacy_jsonl(legacy_jsonl_path(output_dir, name)))
    frames.extend(pd.read_parquet(part) for part in parts)
    result = pd.concat([to_raw_columns(frame, domain, columns) for frame in frames], ignore_index=True)
    result = result.mask(result.eq("")).drop_duplicates(subset=["link"]).sort_values("publication_date", kind="mergesort")
    result = result.reset_index(drop=True)
    write_parquet_atomic(result, path)

    if parts:
        written = set(pd.read_parquet(path, columns=["link"])["link"].dropna())
        part_links = set().union(*(set(pd.read_parquet(part, columns=["link"])["link"].dropna()) for part in parts))
        if not part_links <= written:
            raise RuntimeError(f"{path.name} thieu {len(part_links - written)} link cua cac part: giu nguyen cac part")
        for part in parts:
            part.unlink()
        if not any(parts_dir(output_dir, name).iterdir()):
            parts_dir(output_dir, name).rmdir()
    return result


# ---------------------------------------------------------------------------
# Chạy crawl
# ---------------------------------------------------------------------------


def fetch_article(site, fetcher: Fetcher, link: str, category: str) -> tuple[str, dict | None, str]:
    """Tải và đọc 1 bài; trả về bài hoặc lý do lỗi."""
    response = fetcher.request("GET", link)
    if response is None:
        return link, None, "khong tai duoc"
    if response.status_code != 200:
        return link, None, f"http {response.status_code}"
    row = site.parse_article(response.content, link, category)
    if row is None:
        return link, None, "khong doc duoc bai"
    return link, row, ""


def crawl_range(
    site,
    fetcher: Fetcher,
    writer: PartWriter,
    start: date,
    end: date,
    done_links: set[str],
    workers: int,
    max_articles: int | None,
    resume: Resume,
) -> tuple[int, list[tuple[str, str]]]:
    """Lấy danh sách bài theo từng đợt, bỏ link đã có, tải song song và ghi dần."""
    new_articles = 0
    failed: list[tuple[str, str]] = []
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        for label, items in site.list_batches(fetcher, start, end, resume):
            todo = list(dict.fromkeys((link, category) for link, category in items if link not in done_links))
            if max_articles is not None:
                todo = todo[: max_articles - new_articles]
            futures = [pool.submit(fetch_article, site, fetcher, link, category) for link, category in todo]
            batch_new = 0
            pending = set(futures)
            while pending:
                finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    link, row, error = future.result()
                    if row is None:
                        failed.append((link, error))
                        continue
                    writer.add(row)
                    done_links.add(link)
                    batch_new += 1
            new_articles += batch_new
            print(f"{label}: liet ke {len(items)} bai, tai moi {batch_new}/{len(todo)} (tong moi {new_articles})")
            if max_articles is not None and new_articles >= max_articles:
                break
    finally:
        fetcher.stop_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
        writer.flush()
    return new_articles, failed


def export_all(site, output_dir: Path) -> None:
    """Gộp mọi part của 1 trang thành file chính."""
    path = dataset_path(output_dir, site.NAME)
    has_legacy = legacy_jsonl_path(output_dir, site.NAME).exists()
    parts = part_paths(output_dir, site.NAME)
    if not stored_paths(output_dir, site.NAME) and not parts and not has_legacy:
        print("Chua co bai nao de xuat")
        return
    raw = export_parquet(output_dir, site.NAME, site.DOMAIN, getattr(site, "COLUMNS", RAW_COLUMNS))
    print(f"Tong trong file: {len(raw)} bai -> {path} (gop va xoa {len(parts)} part)")
    for legacy in (legacy_jsonl_path(output_dir, site.NAME), legacy_dataset_path(output_dir, site.NAME)):
        if legacy.exists():
            print(f"Da gop {legacy.name} (ban cu) vao {path.name}; co the xoa {legacy.name}")


def parse_args(site) -> argparse.Namespace:
    """Khai báo tham số dòng lệnh chung (--start, --delay, --workers...)."""
    parser = argparse.ArgumentParser(description=site.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=None,
        help=f"mac dinh: moi muc tu ngay moi nhat trong file - {RECRAWL_DAYS} ngay ({DEFAULT_START} neu file trong)",
    )
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="mac dinh: hom nay")
    parser.add_argument("--max-articles", type=int, default=None, help="dung sau khi lay du N bai moi (de chay thu)")
    parser.add_argument(
        "--delay", type=float, default=site.DEFAULT_DELAY, help="khoang cach toi thieu (giay) giua 2 request"
    )
    parser.add_argument("--workers", type=int, default=4, help="so luong tai bai song song (van chiu --delay chung)")
    parser.add_argument(
        "--export-only", action="store_true", help="khong crawl, chi gop cac part vao <NAME>_news.parquet"
    )
    parser.add_argument(
        "--watch-hours",
        type=float,
        default=0,
        help="sau khi crawl xong, cu moi N gio crawl tiep tu ngay moi nhat trong file (0 = chay 1 lan roi thoat)",
    )
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="thu muc ghi ket qua")
    parser.add_argument(
        "--skip-links",
        type=Path,
        nargs="+",
        default=[],
        help="file parquet (co cot link) cua lan crawl khac: bo qua cac bai da co, vd khi crawl bu vao --out-dir rieng",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help="di qua proxy khi trang chan IP, vd http://127.0.0.1:8080 hoac socks5h://127.0.0.1:1080",
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="giay cho moi request (giam xuong khi mang chap chon)"
    )
    parser.add_argument("--retries", type=int, default=4, help="so lan thu moi request (loi mang / http 5xx)")
    parser.add_argument(
        "--max-failed-links",
        type=int,
        default=4,
        help="chung nay bai lien tiep khong tai duoc (trang chu van vao duoc) thi bo muc dang crawl (trang crawl "
        "theo muc, vd stockbiz) hoac dung",
    )
    if hasattr(site, "add_arguments"):
        site.add_arguments(parser)
    return parser.parse_args()


def run(site) -> None:
    """Chạy crawler; bấm Ctrl+C thì dừng gọn và báo đã lưu."""
    try:
        _run(site)
    except KeyboardInterrupt:
        print("\n[Ctrl+C] Da dung, bai da tai da gop vao parquet.", flush=True)
        sys.stderr.flush()
        os._exit(130)


def _run(site) -> None:
    """Luồng chính: đọc tham số, tính ngày crawl tiếp, crawl từng mục rồi gộp file. Có thể lặp lại sau mỗi N giờ."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(site)
    if hasattr(site, "configure"):
        site.configure(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        export_all(site, args.out_dir)
        return

    writer = PartWriter(parts_dir(args.out_dir, site.NAME))
    done_links = load_done_links(args.out_dir, site.NAME)
    print(f"Da co {len(done_links)} bai trong {dataset_path(args.out_dir, site.NAME).name} (+ part chua gop, file ban cu)")
    for path in args.skip_links:
        skipped = set(pd.read_parquet(path, columns=["link"])["link"].dropna())
        print(f"Bo qua {len(skipped)} bai da co trong {path}")
        done_links |= skipped
    start_arg = args.start
    while True:
        end = args.end or date.today()
        start, resume = resolve_resume(args.out_dir, site.NAME, start_arg, done_links)
        print(f"{site.DOMAIN}: khoang {start} .. {end} | bo qua {len(done_links)} bai da co")
        if resume.incremental:
            for category, category_start in sorted(resume.category_starts.items(), key=lambda item: item[1]):
                print(f"  muc {category}: tu {category_start}")
            print(f"  muc chua co bai: tu {resume.default_start} (muon lay lich su thi truyen --start)")
        sections = site.sections() if hasattr(site, "sections") else [None]
        before = len(done_links)
        failed: list[tuple[str, str]] = []
        try:
            for section in sections:
                if section is not None:
                    site.use_sections([section])
                fetcher = Fetcher(min_interval=args.delay, timeout=args.timeout, retries=args.retries, proxy=args.proxy,
                                  max_failed_links=args.max_failed_links)
                limit = None if args.max_articles is None else args.max_articles - (len(done_links) - before)
                try:
                    _, section_failed = crawl_range(
                        site, fetcher, writer, start, end, done_links, args.workers, limit, resume
                    )
                    failed += section_failed
                except SectionDown as error:
                    if section is None:
                        raise
                    print(f"\n[bo muc] {section}: {error}; sang muc sau (bai chua tai se thu lai o lan crawl sau)")
                if args.max_articles is not None and len(done_links) - before >= args.max_articles:
                    break
            print(f"\nBai moi lan nay: {len(done_links) - before} | loi/bo qua: {len(failed)}")
            for link, error in failed[:10]:
                print(f"  {error}: {link}")
        except NetworkDown as error:
            print(f"\n[dung] {error}")
            return
        finally:
            if sections != [None]:
                site.use_sections(sections)
            export_all(site, args.out_dir)

        if args.watch_hours <= 0 or args.end is not None:
            break
        print(f"Cho {args.watch_hours} gio roi crawl lai bai moi...")
        time.sleep(args.watch_hours * 3600)
        start_arg = None
