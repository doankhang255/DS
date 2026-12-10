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
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        if proxy:
            # vd http://127.0.0.1:8080, socks5h://127.0.0.1:1080 (cần requests[socks])
            self.session.proxies.update({"http": proxy, "https": proxy})
        self.min_interval = min_interval
        self.timeout = timeout
        self.retries = retries
        self.max_consecutive_errors = max_consecutive_errors
        self.max_failed_links = max_failed_links
        self._consecutive_errors = 0  # lần thử lỗi kết nối liền nhau
        self._failed_links = 0  # link liền nhau hết lượt thử mà lần cuối vẫn lỗi kết nối
        self.stop_event = threading.Event()  # Ctrl+C: các luồng dừng ngay, không chờ thử lại
        self._lock = threading.Lock()
        self._next_slot = 0.0

    # Lỗi liền nhau có thể chỉ là bài hỏng phía trang (stockbiz 08/12/2026: nhiều bài timeout / 502 cả từ Mac, trang
    # chủ vẫn vào được). Nên mỗi lần đủ max_consecutive_errors lần thử lỗi thì thử trang chủ: không vào được mới là
    # mất mạng / bị chặn (NetworkDown); vào được thì bỏ qua các bài đó, crawl tiếp. Chỉ khi max_failed_links bài liền
    # nhau không tải được (không có request nào được trả lời xen giữa) mới SectionDown.
    def _note_result(self, error: bool, url: str = "") -> None:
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
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.netloc}/"

    def _reachable(self, url: str) -> bool:
        """1 request, không thử lại: trang trả lời mã < 400."""
        self._wait_for_slot()
        if self.stop_event.is_set():
            return False
        try:
            return self._send("GET", url).ok
        except requests.RequestException:
            return False

    def _wait_for_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_slot)
            self._next_slot = start + self.min_interval
        if start > now:
            self.stop_event.wait(start - now)

    def _send(self, method: str, url: str, **kwargs) -> requests.Response:
        if threading.current_thread() is not threading.main_thread():
            return self.session.request(method, url, timeout=self.timeout, **kwargs)
        # Luồng chính: gửi ở luồng phụ để Ctrl+C không phải chờ hết timeout
        box: dict = {}

        def target() -> None:
            try:
                box["response"] = self.session.request(method, url, timeout=self.timeout, **kwargs)
            except BaseException as error:  # noqa: BLE001 - chuyen loi ve luong chinh
                box["error"] = error

        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        while worker.is_alive():
            worker.join(0.2)
        if "error" in box:
            raise box["error"]
        return box["response"]

    def request(self, method: str, url: str, **kwargs) -> requests.Response | None:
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
                if not last:  # lần thử cuối: không chờ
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
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


# ---------------------------------------------------------------------------
# Đọc trang bài
# ---------------------------------------------------------------------------


def parse_html(content: bytes):
    return lxml_html.fromstring(content, parser=lxml_html.HTMLParser(encoding="utf-8"))


def first_attribute(document, xpath: str) -> str:
    values = document.xpath(xpath)
    return " ".join(html.unescape(values[0]).split()) if values else ""


def first_text(document, xpath: str) -> str:
    nodes = document.xpath(xpath)
    return " ".join(nodes[0].text_content().split()) if nodes else ""


def ld_json_value(document, key: str) -> str:
    """Giá trị chuỗi đầu tiên của `key` trong <script type="application/ld+json">."""
    pattern = re.compile(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"')
    for script in document.xpath('//script[@type="application/ld+json"]/text()'):
        match = pattern.search(script)
        if match:
            return html.unescape(json.loads(f'"{match.group(1)}"')).strip()
    return ""


def normalize_datetime(raw: str) -> str:
    value = TIMEZONE_SUFFIX_PATTERN.sub("", raw.strip()).replace("T", " ")
    return FRACTION_PATTERN.sub("", value)


def keywords_json(raw: str) -> str:
    """Chuỗi "a, b" -> JSON {"a": "", "b": ""} (cùng dạng cột keywords của vietstock)."""
    tags = {}
    for tag_name in raw.split(","):
        tag_name = " ".join(tag_name.split())
        if tag_name:
            tags.setdefault(tag_name, "")
    return json.dumps(tags, ensure_ascii=False) if tags else ""


def paragraphs(container, skip_classes: set[str] = frozenset(), skip_ancestor_classes: set[str] = frozenset()) -> str:
    """Mỗi <p> thành 1 dòng; bỏ <p> trong ảnh / bảng và trong khối có class bị loại."""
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
        self.folder = folder
        self.flush_every = flush_every
        self.columns = columns
        self.rows: list[dict] = []
        self.count = 0

    def add(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count += 1
        # Đoạn ngẫu nhiên: không đè part chưa gộp của lần chạy trước
        name = f"part-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{self.count:05d}-{uuid.uuid4().hex[:8]}.parquet"
        frame = pd.DataFrame(self.rows, columns=self.columns).astype("string")
        tmp = self.folder / (name + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, self.folder / name)  # không để lại part ghi dở
        self.rows = []


def dataset_path(output_dir: Path, name: str) -> Path:
    return output_dir / f"{name}_news.parquet"


def parts_dir(output_dir: Path, name: str) -> Path:
    return output_dir / f"{name}_parts"


def legacy_jsonl_path(output_dir: Path, name: str) -> Path:
    return output_dir / f"{name}_articles.jsonl"


def legacy_dataset_path(output_dir: Path, name: str) -> Path:
    return output_dir / f"{name}_dataset_news.parquet"


def to_raw_columns(frame: pd.DataFrame, domain: str, columns: list[str] = RAW_COLUMNS) -> pd.DataFrame:
    """Đưa bảng về `columns`, kiểu chuỗi. Bản 9 cột đã làm sạch: thêm domain, keywords_norm -> JSON, ngày -> chuỗi."""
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
    folder = parts_dir(output_dir, name)
    return sorted(folder.glob("part-*.parquet")) if folder.exists() else []


def read_legacy_jsonl(path: Path) -> pd.DataFrame:
    """Đọc jsonl của bản cũ; bỏ dòng ghi dở."""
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
    """<NAME>_news.parquet và file tên cũ, nếu có."""
    return [path for path in (dataset_path(output_dir, name), legacy_dataset_path(output_dir, name)) if path.exists()]


def load_done_links(output_dir: Path, name: str) -> set[str]:
    """Link đã tải: file chính, part chưa gộp, file tên cũ."""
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
        return self.category_starts.get(category, self.default_start)


def latest_dates(output_dir: Path, name: str, key: str = "category") -> dict[str, date]:
    """Ngày đăng mới nhất theo từng giá trị của cột `key` (vietstock dùng channel_id)."""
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
    """(ngày bắt đầu sớm nhất, Resume). Không có --start: mỗi mục từ ngày mới nhất của nó - RECRAWL_DAYS, mục
    chưa có bài từ ngày mới nhất của cả file - RECRAWL_DAYS, file trống từ DEFAULT_START."""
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
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def export_parquet(output_dir: Path, name: str, domain: str, columns: list[str] = RAW_COLUMNS) -> pd.DataFrame:
    """Gộp file chính + file tên cũ + part -> <NAME>_news.parquet (trùng link giữ bản trước). Chỉ xoá part
    khi file mới có đủ link của chúng."""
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
                # Chờ từng nhịp ngắn để Ctrl+C được xử lý ngay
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
        # Dừng các luồng, bỏ việc còn chờ, ghi nốt bài đã tải
        fetcher.stop_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
        writer.flush()
    return new_articles, failed


def export_all(site, output_dir: Path) -> None:
    """Gộp các part vào <NAME>_news.parquet, theo site.COLUMNS nếu có."""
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
    try:
        _run(site)
    except KeyboardInterrupt:
        # Đã gộp part trong finally của _run; thoát ngay, không chờ request đang treo
        print("\n[Ctrl+C] Da dung, bai da tai da gop vao parquet.", flush=True)
        sys.stderr.flush()
        os._exit(130)


def _run(site) -> None:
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
        # Trang có site.sections (stockbiz): crawl từng mục, mục quá nhiều bài hỏng (SectionDown) thì sang mục sau
        sections = site.sections() if hasattr(site, "sections") else [None]
        before = len(done_links)
        failed: list[tuple[str, str]] = []
        try:
            for section in sections:
                if section is not None:
                    site.use_sections([section])
                # Fetcher mới mỗi mục / mỗi lượt: lần trước đã đặt stop_event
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
            export_all(site, args.out_dir)  # kể cả khi Ctrl+C / lỗi

        if args.watch_hours <= 0 or args.end is not None:
            break
        print(f"Cho {args.watch_hours} gio roi crawl lai bai moi...")
        time.sleep(args.watch_hours * 3600)
        start_arg = None  # lượt sau crawl tiếp từ file
