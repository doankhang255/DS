"""Phần dùng chung cho crawler các trang tin ngoài vietstock / cafef:
crawl_baodautu.py, crawl_dantri.py, crawl_stockbiz.py.

Mỗi file crawl_<trang>.py khai báo:
    NAME, DOMAIN, DEFAULT_DELAY
    list_batches(fetcher, start, end) -> lần lượt từng nhóm (nhãn, [(link, category), ...])
    parse_article(content, link, category) -> dict theo RAW_COLUMNS, None nếu không đọc được bài
rồi gọi run(module). Bài tải xong ghi nối vào Crawler/data/<NAME>_articles.jsonl, nên bị ngắt
chạy lại sẽ bỏ qua bài đã có. Cuối mỗi lần chạy (kể cả khi Ctrl+C) xuất 2 file:
    <NAME>_dataset_news.parquet: RAW_COLUMNS (keywords là JSON {tag: href} như vietstock)
    <NAME>_equity_news_clean_content.parquet: đúng 9 cột của equity_news_clean_content.parquet,
        content làm sạch bằng các hàm của EDA_clean/clean_content.py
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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from lxml import html as lxml_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = Path(__file__).resolve().parent / "data"
# Muốn ghi liên hệ cho trang báo thì tự đặt biến môi trường, vd:
#   export CRAWLER_USER_AGENT="Mozilla/5.0 (research crawler; contact: <email>)"
USER_AGENT = os.environ.get("CRAWLER_USER_AGENT", "Mozilla/5.0 (research crawler)")

RAW_COLUMNS = [
    "link",
    "domain",
    "category",
    "title",
    "description",
    "keywords",
    "author",
    "publication_date",
    "year",
    "content",
]
CLEAN_COLUMNS = [
    "source_row_id",
    "link",
    "publication_date",
    "domain_norm",
    "category",
    "title",
    "description",
    "keywords_norm",
    "content",
]

TIMEZONE_SUFFIX_PATTERN = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")
FRACTION_PATTERN = re.compile(r"\.\d+$")
# Phần tử chứa <p> không thuộc thân bài: ảnh, chú thích ảnh, bảng
NON_BODY_TAGS = {"figure", "figcaption", "table"}


class NetworkDown(RuntimeError):
    """Quá nhiều lỗi kết nối liên tiếp: trang bị chặn / mất mạng, dừng thay vì thử mãi."""


class Fetcher:
    def __init__(
        self,
        min_interval: float,
        timeout: float = 30.0,
        retries: int = 4,
        proxy: str | None = None,
        max_consecutive_errors: int = 8,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        if proxy:
            # vd: http://127.0.0.1:8080 hoac socks5h://127.0.0.1:1080 (socks can `pip install requests[socks]`)
            self.session.proxies.update({"http": proxy, "https": proxy})
        self.min_interval = min_interval
        self.timeout = timeout
        self.retries = retries
        self.max_consecutive_errors = max_consecutive_errors
        self._consecutive_errors = 0
        # Ctrl+C: dat co nay de cac luong tai ngung ngay, khong ngu cho thu lai nua
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _note_result(self, error: bool) -> None:
        with self._lock:
            self._consecutive_errors = self._consecutive_errors + 1 if error else 0
            if self._consecutive_errors >= self.max_consecutive_errors:
                raise NetworkDown(
                    f"{self._consecutive_errors} loi ket noi lien tiep: trang khong truy cap duoc tu mang nay "
                    "(thu --proxy, bat VPN hoac doi mang)"
                )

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
        # Luong chinh (lay danh sach bai): request chay o luong phu, luong chinh cho tung nhip ngan
        # de Ctrl+C khong phai doi het timeout cua socket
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
        for attempt in range(self.retries):
            self._wait_for_slot()
            if self.stop_event.is_set():
                return None
            try:
                response = self._send(method, url, **kwargs)
            except requests.RequestException as error:
                print(f"  [loi mang] {url} ({error.__class__.__name__}), thu lai {attempt + 1}/{self.retries}")
                self._note_result(error=True)
                self.stop_event.wait(2 ** attempt * 2)
                continue
            self._note_result(error=False)
            if response.status_code in (429, 500, 502, 503, 504):
                print(f"  [http {response.status_code}] {url}, thu lai {attempt + 1}/{self.retries}")
                self.stop_event.wait(2 ** attempt * 5)
                continue
            return response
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
    """Giá trị chuỗi đầu tiên của `key` trong các thẻ <script type="application/ld+json">."""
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
    """Meta keywords "a, b" -> JSON {"a": "", "b": ""}, cùng dạng cột keywords của vietstock/cafef."""
    tags = {}
    for tag_name in raw.split(","):
        tag_name = " ".join(tag_name.split())
        if tag_name:
            tags.setdefault(tag_name, "")
    return json.dumps(tags, ensure_ascii=False) if tags else ""


def paragraphs(container, skip_classes: set[str] = frozenset(), skip_ancestor_classes: set[str] = frozenset()) -> str:
    """Mỗi <p> trong container thành 1 dòng; bỏ <p> trong ảnh/bảng và <p> / khối có class bị loại."""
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
    author: str,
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
        "author": author,
        "publication_date": publication_date,
        "year": publication_date[:4],
        "content": content,
    }


# ---------------------------------------------------------------------------
# Xuất file
# ---------------------------------------------------------------------------


def load_done_links(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                done.add(json.loads(line)["link"])
    return done


def export_parquet(jsonl_path: Path, parquet_path: Path) -> pd.DataFrame:
    rows = []
    with jsonl_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    result = pd.DataFrame(rows, columns=RAW_COLUMNS).astype("string")
    result = result.mask(result.eq("")).drop_duplicates(subset=["link"]).sort_values("publication_date", kind="mergesort")
    result = result.reset_index(drop=True)
    result.to_parquet(parquet_path, index=False)
    return result


def keywords_to_norm(raw: object) -> object:
    # Giống news_clean.parse_dict_like_keywords: {"tag": "/tag/..."} -> "tag1, tag2"
    if pd.isna(raw) or not str(raw).strip():
        return pd.NA
    keys = [key for key in json.loads(raw) if key]
    return ", ".join(keys) if keys else pd.NA


def export_clean_parquet(raw: pd.DataFrame, parquet_path: Path, domain: str) -> int:
    """Đưa bản crawl về đúng format equity_news_clean_content.parquet."""
    from EDA_clean.EDA_raw_news import count_words_in_text, normalize_text_columns
    from EDA_clean.clean_content import (
        keep_content_before_interest_marker,
        keep_content_between_dic_and_nav,
        remove_records_by_content1,
        remove_title_description_from_content,
        replace_short_content_with_description,
    )

    out = normalize_text_columns(raw, ["link", "category", "title", "description", "keywords"])
    out["publication_date"] = pd.to_datetime(out["publication_date"], errors="coerce").dt.floor("min")
    out = out.loc[out["publication_date"].notna() & out["publication_date"].dt.year.ge(2010)]
    out = out.loc[out["description"].apply(count_words_in_text).ge(5)]
    out = out.loc[out["content"].notna() | out["description"].notna()].copy()
    out["domain_norm"] = pd.Series(domain, index=out.index, dtype="string")
    out["keywords_norm"] = out["keywords"].apply(keywords_to_norm).astype("string")
    out["content"] = out["content"].fillna("").astype(str)

    for step in (
        remove_records_by_content1,
        keep_content_between_dic_and_nav,
        keep_content_before_interest_marker,
        remove_title_description_from_content,
        replace_short_content_with_description,
    ):
        # 0 bài (trang chặn / chưa tải được bài nào): các bước làm sạch đổi kiểu cột của bảng rỗng
        # rồi lỗi .str, nên bỏ qua và xuất file rỗng đúng cột
        if out.empty:
            break
        out, _ = step(out)

    out = out.sort_values("publication_date", kind="mergesort").reset_index(drop=True)
    out.insert(0, "source_row_id", range(len(out)))
    out = out[CLEAN_COLUMNS]
    out["content"] = out["content"].astype(str)
    out.to_parquet(parquet_path, index=False)
    return len(out)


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
    jsonl_path: Path,
    start: date,
    end: date,
    done_links: set[str],
    workers: int,
    max_articles: int | None,
) -> tuple[int, list[tuple[str, str]]]:
    new_articles = 0
    failed: list[tuple[str, str]] = []
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        with jsonl_path.open("a", encoding="utf-8") as sink:
            for label, items in site.list_batches(fetcher, start, end):
                todo = list(dict.fromkeys((link, category) for link, category in items if link not in done_links))
                if max_articles is not None:
                    todo = todo[: max_articles - new_articles]
                futures = [pool.submit(fetch_article, site, fetcher, link, category) for link, category in todo]
                batch_new = 0
                pending = set(futures)
                while pending:
                    # Cho tung nhip ngan de Ctrl+C tren Windows duoc xu ly ngay
                    finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                    for future in finished:
                        link, row, error = future.result()
                        if row is None:
                            failed.append((link, error))
                            continue
                        sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                        sink.flush()
                        done_links.add(link)
                        batch_new += 1
                new_articles += batch_new
                print(f"{label}: liet ke {len(items)} bai, tai moi {batch_new}/{len(todo)} (tong moi {new_articles})")
                if max_articles is not None and new_articles >= max_articles:
                    break
    finally:
        # Ctrl+C / loi: bao cac luong dung, bo cac bai con trong hang doi thay vi cho tai het
        fetcher.stop_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
    return new_articles, failed


def export_all(site, output_dir: Path) -> None:
    jsonl_path = output_dir / f"{site.NAME}_articles.jsonl"
    if not jsonl_path.exists():
        print("Chua co bai nao de xuat")
        return
    raw = export_parquet(jsonl_path, output_dir / f"{site.NAME}_dataset_news.parquet")
    print(f"Tong trong file: {len(raw)} bai -> {output_dir / f'{site.NAME}_dataset_news.parquet'}")
    clean_path = output_dir / f"{site.NAME}_equity_news_clean_content.parquet"
    clean_rows = export_clean_parquet(raw, clean_path, site.DOMAIN)
    print(f"Format equity_news_clean_content: {clean_rows} bai -> {clean_path}")


def parse_args(site) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=site.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2010, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="mac dinh: hom nay")
    parser.add_argument("--max-articles", type=int, default=None, help="dung sau khi lay du N bai moi (de chay thu)")
    parser.add_argument(
        "--delay", type=float, default=site.DEFAULT_DELAY, help="khoang cach toi thieu (giay) giua 2 request"
    )
    parser.add_argument("--workers", type=int, default=4, help="so luong tai bai song song (van chiu --delay chung)")
    parser.add_argument("--export-only", action="store_true", help="khong crawl, chi xuat lai parquet tu jsonl")
    parser.add_argument(
        "--watch-hours",
        type=float,
        default=0,
        help="sau khi crawl xong, cu moi N gio crawl lai 3 ngay gan nhat (0 = chay 1 lan roi thoat)",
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
    return parser.parse_args()


def run(site) -> None:
    try:
        _run(site)
    except KeyboardInterrupt:
        # parquet da xuat trong finally cua _run; thoat ngay, khong cho cac request dang treo
        print("\n[Ctrl+C] Da dung, bai da tai van con trong jsonl/parquet.", flush=True)
        sys.stderr.flush()
        os._exit(130)


def _run(site) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(site)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        export_all(site, args.out_dir)
        return

    jsonl_path = args.out_dir / f"{site.NAME}_articles.jsonl"
    fetcher = Fetcher(min_interval=args.delay, timeout=args.timeout, proxy=args.proxy)
    done_links = load_done_links(jsonl_path)
    for path in args.skip_links:
        skipped = set(pd.read_parquet(path, columns=["link"])["link"].dropna())
        print(f"Bo qua {len(skipped)} bai da co trong {path}")
        done_links |= skipped
    start = args.start
    while True:
        end = args.end or date.today()
        print(f"{site.DOMAIN}: khoang {start} .. {end} | da co {len(done_links)} bai trong {jsonl_path.name}")
        # Bị ngắt (Ctrl+C) vẫn xuất parquet từ những bài đã tải; chạy lại sẽ tải tiếp
        try:
            new_articles, failed = crawl_range(
                site, fetcher, jsonl_path, start, end, done_links, args.workers, args.max_articles
            )
            print(f"\nBai moi lan nay: {new_articles} | loi/bo qua: {len(failed)}")
            for link, error in failed[:10]:
                print(f"  {error}: {link}")
        except NetworkDown as error:
            print(f"\n[dung] {error}")
            return
        finally:
            export_all(site, args.out_dir)

        if args.watch_hours <= 0 or args.end is not None:
            break
        print(f"Cho {args.watch_hours} gio roi crawl lai bai moi...")
        time.sleep(args.watch_hours * 3600)
        start = date.today() - timedelta(days=3)