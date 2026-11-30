"""Crawl equity news của vietstock.vn, có NỘI DUNG bài.

- Chỉ quét các kênh con là tin cổ phiếu / doanh nghiệp (EQUITY_CHANNELS), không quét cả 5 kênh
  cha (kinh tế, tài chính... phần lớn không phải equity news).
- Lấy nội dung bài từ khung #vst_detail của trang bài: pHead = sapo (description), pSubTitle +
  pBody = content (mỗi đoạn 1 dòng, như cột content của equity_news_clean_content.parquet).
  Bảng trong bài hầu hết là ảnh biểu đồ / file đính kèm nên không lấy.
- Chạy 2 phase, mỗi phase chạy tiếp được khi bị ngắt / crash:
  1. --phase meta: lấy các cột có sẵn trên trang danh sách (POST /StartPage/ChannelContentPage,
     10 bài/trang, nhận cả channelID kênh con): link, article_id, channel_id, category, title,
     publication_date (đến phút), description (sapo bị cắt ngắn "..."). Chỉ ~1 request / 10 bài
     nên nhanh. (kênh, tháng) đã qua và liệt kê hết thì ghi vào windows.parquet, lần sau không
     liệt kê lại; tháng hiện tại lần nào cũng liệt kê lại để lấy bài mới.
  2. --phase content: tải trang từng bài trong meta: sapo đầy đủ, content, keywords, author,
     source, thời gian đăng đến giây (đều nằm trên trang bài nên lấy chung 1 request). Bỏ qua bài
     đã có. Bài lỗi vĩnh viễn (404, không có thời gian đăng) ghi vào failed.parquet và bỏ qua; lỗi
     mạng thì lần sau thử lại. --shard K/N chia meta cho N máy (máy thứ K lấy bài có
     article_id % N == K - 1); chép vietstock_news.parquet của các máy kia vào article_parts/ của 1
     máy, đặt tên part-<tên máy>.parquet, rồi chạy --phase export trên máy đó.
  Mặc định (--phase all) chạy meta rồi content.

Đầu ra: Crawler/data/vietstock/. vietstock_news.parquet là bộ dữ liệu thô của trang, đủ mọi cột kể cả
content; meta.parquet là danh sách bài đã liệt kê (cột của trang danh sách), crawler dùng để biết bài
nào còn phải tải. Hai file tổng này (khử trùng theo link) là gốc của mọi lần chạy: bài đã có thì không
liệt kê / tải lại. Parquet không ghi nối được, nên trong lúc crawl các dòng mới được gom lại rồi ghi
thành file tạm part-*.parquet: bị ngắt / crash chỉ mất phần chưa ghi (tối đa 300 bài), lần sau tải
lại. Khi dừng (chạy xong, Ctrl+C, mất mạng) part được gộp vào file tổng rồi xoá.
    meta_parts/, article_parts/   part-*.parquet tạm, chỉ có trong lúc crawl
    windows.parquet               (kênh, tháng) đã liệt kê xong
    failed.parquet                bài lỗi vĩnh viễn (404...), không thử lại
    meta.parquet, vietstock_news.parquet   file tổng = file tổng cũ + part mới, ghi lại khi dừng
    meta_sample_1000.csv, vietstock_news_sample_1000.csv   1000 bài ngẫu nhiên để kiểm tra bằng mắt
Cột của news: link, article_id, domain, channel_id, category, title, description, content,
keywords, author, source, publication_date, year. Phần tải trang (giãn request, thử lại, dừng khi
mất mạng, --proxy) dùng chung Fetcher của news_common.py.

Ví dụ (từ thư mục gốc dự án):
    python Crawler/crawl_vietstock.py --phase meta --start 2010-01-01 --end 2015-12-31 --workers 4 --delay 0.5
    python Crawler/crawl_vietstock.py --phase content --workers 4 --delay 0.5   # chạy tiếp phần còn lại
    python Crawler/crawl_vietstock.py --phase content --shard 1/3    # máy 1 trong 3 máy
    python Crawler/crawl_vietstock.py --phase export                 # chỉ gộp part -> parquet + csv mẫu
    python Crawler/crawl_vietstock.py --start 2024-01-01 --end 2024-01-31 --max-articles 20
"""

from __future__ import annotations

import argparse
import calendar
import html
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from lxml import html as lxml_html

from news_common import OUTPUT_DIR, Fetcher, NetworkDown, first_attribute, iter_months, normalize_datetime

BASE_URL = "https://vietstock.vn"
LIST_ENDPOINT = f"{BASE_URL}/StartPage/ChannelContentPage"
DOMAIN = "vietstock.vn"
PAGE_SIZE = 10  # bài / trang danh sách

# Kênh con của "Chứng khoán" (144), "Doanh nghiệp" (733), "Nhận định - Phân tích" (579), channelID
# lấy từ trang của từng kênh (biến channelID trong HTML). Chọn theo tỉ lệ is_equity trên bộ thử
# 2010-2023 (filter_equity_news.py): giữ các kênh >= 60%. Nhân vật (214) không có trong bộ thử;
# đo trên mẫu 06/2012, 06/2015, 06/2024 (30 bài, classify của filter_equity_news.py): 80% là tin
# công ty (bổ nhiệm, HĐQT của công ty niêm yết) nên giữ. Bỏ (cùng mẫu đo): Trái phiếu (785, 57%
# trên bộ thử - trái phiếu chính phủ, lãi suất), Phái sinh (4186), Ý kiến chuyên gia (145 - nhận
# định của công ty chứng khoán), Câu chuyện đầu tư (3355), Nhận định thị trường (1636) / Phân tích
# kỹ thuật (585) (tin thị trường chung), Ngân hàng (757, 27% - phần lớn quảng bá sản phẩm),
# Kinh tế - Đầu tư (768, 27%), Bảo hiểm, Bất động sản, Vĩ mô, Thuế, Hàng hóa (<= 22%).
# Muốn lấy thêm thì truyền --channels.
EQUITY_CHANNELS = {
    737: "Hoạt động kinh doanh",  # 98% equity trên bộ thử
    739: "Giao dịch nội bộ",  # 99%
    830: "Cổ phiếu",  # 83%
    738: "Cổ tức",  # 99%
    764: "Tăng vốn - M&A",  # 96%
    741: "Niêm yết",  # 100%
    746: "IPO - Cổ phần hóa",  # 64%
    3358: "ETF và các quỹ",  # 95%
    3118: "Trái phiếu doanh nghiệp",  # 81%
    143: "Chính sách",  # 82%
    582: "Phân tích cơ bản",  # 98%
    4308: "Chứng quyền",  # 92%
    214: "Nhân vật",  # 80% tin công ty trên mẫu 30 bài
}

OUTPUT_COLUMNS = [
    "link",
    "article_id",
    "domain",
    "channel_id",
    "category",
    "title",
    "description",
    "content",
    "keywords",
    "author",
    "source",
    "publication_date",
    "year",
]
META_COLUMNS = ["link", "article_id", "channel_id", "category", "title", "description", "publication_date", "month"]
WINDOW_COLUMNS = ["channel_id", "month", "articles"]
FAILED_COLUMNS = ["link", "reason"]
SAMPLE_SIZE = 1000

# Link bài: /2026/11/<slug>-<channelID>-<articleID>.htm
ARTICLE_URL_PATTERN = re.compile(r"-(\d+)-(\d+)\.htm$")
TITLE_SUFFIX_PATTERN = re.compile(r"\s*\|\s*Vietstock\s*$", re.IGNORECASE)
TOTAL_ROWS_PATTERN = re.compile(r"totalChannelRow\s*=\s*(\d+)")
# Thời gian trên trang danh sách: "30/03 18:56" (không có năm); bài mới đăng thì là "2 giờ trước"
LIST_TIME_PATTERN = re.compile(r"^(\d{2})/(\d{2}) (\d{2}:\d{2})$")
# Đoạn của nội dung bài, theo thứ tự trong bài; class có thể kèm class khác ("pBody right").
# Tin thông báo (niêm yết, cổ tức...) hay viết thân bài thành danh sách <li> thay vì pBody;
# <li> trong bảng là chú thích ảnh / file đính kèm nên bỏ.
CONTENT_XPATH = (
    './/p[contains(concat(" ", normalize-space(@class), " "), " pBody ")'
    ' or contains(concat(" ", normalize-space(@class), " "), " pSubTitle ")]'
    " | .//li[not(ancestor::table)]"
)
# Đoạn không phải nội dung, dùng khi bài không có pBody (lấy mọi <p> còn lại của #vst_detail)
NON_CONTENT_CLASSES = {"pTitle", "pHead", "pAuthor", "pSource", "pPublishTimeSource", "pCaption"}


# ---------------------------------------------------------------------------
# Lưu parquet: part-*.parquet ghi dần + file gộp
# ---------------------------------------------------------------------------


class PartWriter:
    """Gom dòng rồi ghi thành part-*.parquet trong `folder` (thay cho file jsonl ghi nối)."""

    def __init__(self, folder: Path, columns: list[str], flush_every: int) -> None:
        self.folder = folder
        self.columns = columns
        self.flush_every = flush_every
        self.rows: list[dict] = []
        self.count = 0
        folder.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        self.count += 1
        # Tên có giờ + pid: các máy chạy --shard chép chung 1 thư mục không đè nhau
        name = f"part-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{self.count:05d}.parquet"
        frame = pd.DataFrame(self.rows, columns=self.columns).astype("string")
        tmp = self.folder / (name + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, self.folder / name)  # crash giữa chừng không để lại part ghi dở
        self.rows = []


def read_parts(folder: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Gộp mọi part trong thư mục (chưa khử trùng). `columns` để chỉ đọc vài cột cho nhanh."""
    paths = sorted(folder.glob("part-*.parquet")) if folder.exists() else []
    if not paths:
        return pd.DataFrame(columns=columns or [])
    return pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


class SiteStore:
    """Toàn bộ file dữ liệu trong Crawler/data/vietstock/."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.meta_parts = folder / "meta_parts"
        self.article_parts = folder / "article_parts"
        self.windows_path = folder / "windows.parquet"
        self.failed_path = folder / "failed.parquet"
        self.meta_path = folder / "meta.parquet"
        self.news_path = folder / "vietstock_news.parquet"

    # --- bảng nhỏ: (kênh, tháng) đã xong, bài lỗi vĩnh viễn ---
    def _read_table(self, path: Path, columns: list[str]) -> pd.DataFrame:
        return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=columns)

    def _append_table(self, path: Path, rows: list[dict], columns: list[str]) -> None:
        if rows:
            old = self._read_table(path, columns)
            write_parquet(pd.concat([old, pd.DataFrame(rows, columns=columns)], ignore_index=True).astype("string"), path)

    def done_windows(self) -> set[tuple[str, str]]:
        """{(mã kênh dạng chuỗi, "YYYY-MM")}."""
        table = self._read_table(self.windows_path, WINDOW_COLUMNS)
        return {(str(channel), str(month)) for channel, month in zip(table["channel_id"], table["month"])}

    def mark_windows(self, rows: list[dict]) -> None:
        """rows: {"channel_id", "month", "articles"}. Gọi SAU KHI đã flush meta của các tháng đó."""
        self._append_table(self.windows_path, rows, WINDOW_COLUMNS)

    def failed_links(self) -> set[str]:
        return set(self._read_table(self.failed_path, FAILED_COLUMNS)["link"])

    def add_failed(self, rows: list[dict]) -> None:
        self._append_table(self.failed_path, rows, FAILED_COLUMNS)

    # --- meta / bài: file tổng + part tạm ---
    def meta_writer(self) -> PartWriter:
        return PartWriter(self.meta_parts, META_COLUMNS, flush_every=5000)

    def article_writer(self) -> PartWriter:
        return PartWriter(self.article_parts, OUTPUT_COLUMNS, flush_every=300)

    def _read_total(self, path: Path, columns: list[str] | None = None) -> pd.DataFrame:
        return pd.read_parquet(path, columns=columns) if path.exists() else pd.DataFrame(columns=columns or [])

    def known_meta_links(self) -> set[str]:
        return set(self._read_total(self.meta_path, ["link"])["link"]) | set(read_parts(self.meta_parts, ["link"])["link"])

    def read_meta(self) -> pd.DataFrame:
        frame = pd.concat([self._read_total(self.meta_path), read_parts(self.meta_parts)], ignore_index=True)
        return frame.reindex(columns=META_COLUMNS).drop_duplicates(subset=["link"])

    def done_article_links(self) -> set[str]:
        return set(self._read_total(self.news_path, ["link"])["link"]) | set(read_parts(self.article_parts, ["link"])["link"])

    def export(self, kind: str) -> int:
        """Gộp file tổng + part -> meta.parquet / news.parquet, xoá part đã gộp, ghi <kind>_sample_1000.csv
        (bài ngẫu nhiên, để kiểm tra). Không có part mới thì giữ nguyên file tổng."""
        folder, columns, out_path = (
            (self.meta_parts, META_COLUMNS, self.meta_path)
            if kind == "meta"
            else (self.article_parts, OUTPUT_COLUMNS, self.news_path)
        )
        parts = sorted(folder.glob("part-*.parquet")) if folder.exists() else []
        if not parts and out_path.exists():
            print(f"[{kind}] khong co part moi, giu nguyen {out_path}")
            return len(self._read_total(out_path, ["link"]))
        # File tổng đứng trước: bài trùng link giữ bản đã có
        frame = pd.concat([self._read_total(out_path), read_parts(folder)], ignore_index=True)
        frame = frame.reindex(columns=columns).astype("string")
        frame = frame.mask(frame.eq("")).drop_duplicates(subset=["link"]).sort_values("publication_date", kind="mergesort")
        frame = frame.reset_index(drop=True)
        write_parquet(frame, out_path)
        # Ghi file tổng xong mới xoá part: bị ngắt giữa chừng thì part còn nguyên, lần sau gộp lại
        for path in parts:
            path.unlink()
        sample_path = self.folder / f"{out_path.stem}_sample_{SAMPLE_SIZE}.csv"
        sample = frame.sample(min(SAMPLE_SIZE, len(frame)), random_state=0).sort_values("publication_date", kind="mergesort")
        sample.to_csv(sample_path, index=False, encoding="utf-8-sig")  # utf-8-sig: Excel đọc đúng tiếng Việt
        print(f"[{kind}] tong {len(frame)} bai -> {out_path} (gop va xoa {len(parts)} part) | "
              f"mau {len(sample)} bai -> {sample_path}")
        return len(frame)


STORE = SiteStore(OUTPUT_DIR / "vietstock")


# ---------------------------------------------------------------------------
# Đọc trang danh sách / trang bài
# ---------------------------------------------------------------------------


def iter_month_windows(start: date, end: date):
    """(ngày đầu, ngày cuối) của từng tháng trong [start, end], cắt theo start / end."""
    for year, month in iter_months(start, end):
        first = date(year, month, 1)
        last = date(year, month, calendar.monthrange(year, month)[1])
        yield max(first, start), min(last, end)


def article_id(url: str) -> str:
    match = ARTICLE_URL_PATTERN.search(url)
    return match.group(2) if match else ""


def clean_text(node) -> str:
    return " ".join(node.text_content().split())


def first_text(node, class_name: str) -> str:
    """Chữ của <p> đầu tiên có class `class_name` trong node ("" nếu không có)."""
    if node is None:
        return ""
    found = node.xpath(f'.//p[contains(concat(" ", normalize-space(@class), " "), " {class_name} ")]')
    return clean_text(found[0]) if found else ""


def parse_article(content: bytes, url: str, list_category: str, channel_id: int) -> dict | None:
    parser = lxml_html.HTMLParser(encoding="utf-8")
    document = lxml_html.fromstring(content, parser=parser)

    published_raw = first_attribute(document, '//meta[@property="article:published_time"]/@content')
    if not published_raw:
        published_raw = first_attribute(document, '//meta[@name="pubdate"]/@content')
    if not published_raw:
        return None
    publication_date = normalize_datetime(published_raw)

    details = document.xpath('//div[@id="vst_detail"]')
    detail = details[0] if details else None

    title = first_text(detail, "pTitle") or TITLE_SUFFIX_PATTERN.sub("", first_attribute(document, "//title/text()"))

    description = first_text(detail, "pHead")
    if not description:
        description = first_attribute(document, '//meta[@name="description"]/@content')
    if description == title:
        description = ""

    paragraphs: list[str] = []
    if detail is not None:
        nodes = detail.xpath(CONTENT_XPATH)
        if not nodes:
            nodes = [p for p in detail.xpath(".//p") if not NON_CONTENT_CLASSES & set((p.get("class") or "").split())]
        # Bài cũ có thêm 1 <p> không class ở cuối lặp lại tiêu đề
        paragraphs = [text for text in map(clean_text, nodes) if text and text != title]

    tags = {}
    for anchor in document.xpath('//ul[li[contains(@class, "tag_list")]]/li/a[starts-with(@href, "/tag/")]'):
        tag_name = anchor.text_content().strip()
        if tag_name:
            tags[tag_name] = anchor.get("href")

    return {
        "link": url,
        "article_id": article_id(url),
        "domain": DOMAIN,
        "channel_id": str(channel_id),
        "category": list_category or EQUITY_CHANNELS.get(channel_id, ""),
        "title": title,
        "description": description,
        "content": "\n".join(paragraphs),
        "keywords": json.dumps(tags, ensure_ascii=False) if tags else "",
        "author": first_text(detail, "pAuthor"),
        "source": first_text(detail, "pSource"),
        "publication_date": publication_date,
        "year": publication_date[:4],
    }


def parse_list_items(fragment: str, year: int) -> tuple[list[dict], int]:
    """(các bài trên 1 trang danh sách, tổng số bài của khoảng ngày). `year`: năm của khoảng ngày
    (khoảng ngày luôn nằm trong 1 tháng), vì thời gian trên danh sách không ghi năm."""
    total_match = TOTAL_ROWS_PATTERN.search(fragment)
    total_rows = int(total_match.group(1)) if total_match else 0
    if not fragment.strip():
        return [], total_rows

    document = lxml_html.fromstring(f"<div>{fragment}</div>")
    items: list[dict] = []
    for node in document.xpath('//div[contains(@class, "channelContent")]'):
        hrefs = node.xpath('.//div[contains(@class, "post_img")]//a/@href')
        if not hrefs:
            continue
        meta = node.xpath('.//div[contains(@class, "meta3")]/a')
        time_match = LIST_TIME_PATTERN.match(meta[1].get("title", "").strip()) if len(meta) > 1 else None
        titles = node.xpath(".//h4/a")
        summaries = node.xpath('.//p[contains(@class, "post-p")]')
        items.append({
            "link": urljoin(BASE_URL, hrefs[0]),
            "category": meta[0].get("title", "").strip() if meta else "",
            # Tiêu đề, sapo trên danh sách bị escape 2 lần ("&amp;nbsp;"); sapo còn bị cắt ngắn
            "title": " ".join(html.unescape(titles[0].text_content()).split()) if titles else "",
            "description": " ".join(html.unescape(summaries[0].text_content()).split()) if summaries else "",
            "publication_date": f"{year}-{time_match[2]}-{time_match[1]} {time_match[3]}:00" if time_match else "",
        })
    return items, total_rows


def list_channel_window(
    fetcher: Fetcher,
    channel_id: int,
    window_start: date,
    window_end: date,
) -> tuple[list[dict], bool]:
    """(các bài của 1 kênh trong 1 khoảng ngày, đã liệt kê hết chưa)."""
    found: list[dict] = []
    page = 1
    while True:
        response = fetcher.request(
            "POST",
            LIST_ENDPOINT,
            data={
                "channelID": channel_id,
                "page": page,
                "fromdate": window_start.isoformat(),
                "todate": window_end.isoformat(),
            },
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        if response is None or response.status_code != 200:
            print(f"  [bo qua] kenh {channel_id} trang {page}: khong lay duoc danh sach")
            return found, False
        items, total_rows = parse_list_items(response.text, window_start.year)
        found.extend(items)
        if not items or page * PAGE_SIZE >= total_rows:
            return found, True
        page += 1


def fetch_article(fetcher: Fetcher, meta: dict) -> tuple[str, dict | None, str, bool]:
    """(link, bài, lỗi, lỗi vĩnh viễn?) - lỗi vĩnh viễn thì lần sau không thử lại."""
    url = meta["link"]
    response = fetcher.request("GET", url)
    if response is None:
        return url, None, "khong tai duoc", False
    if response.status_code in (404, 410):
        return url, None, f"http {response.status_code}", True
    if response.status_code != 200:
        return url, None, f"http {response.status_code}", False
    row = parse_article(response.content, url, meta["category"], int(meta["channel_id"]))
    if row is None:
        return url, None, "khong co thoi gian dang", True
    return url, row, "", False


# ---------------------------------------------------------------------------
# 2 phase
# ---------------------------------------------------------------------------


def crawl_meta(args: argparse.Namespace, fetcher: Fetcher) -> None:
    known = STORE.known_meta_links()
    done_windows = STORE.done_windows()
    print(f"[meta] {args.start} .. {args.end} | {len(args.channels)} kenh | da co {len(known)} bai, "
          f"{len(done_windows)} (kenh, thang) xong")

    writer = STORE.meta_writer()
    new_links = 0
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    try:
        for window_start, window_end in iter_month_windows(args.start, args.end):
            month = f"{window_start:%Y-%m}"
            # Chỉ đánh dấu xong khi quét trọn 1 tháng đã qua (tháng hiện tại còn bài mới;
            # --start/--end giữa tháng thì chưa đủ tháng)
            last_day = calendar.monthrange(window_start.year, window_start.month)[1]
            full_past_month = window_start.day == 1 and window_end.day == last_day and window_end < date.today()
            month_links = 0
            finished: list[dict] = []
            # Các kênh liệt kê song song (vẫn chịu --delay chung); ghi file ở luồng chính
            futures = {
                pool.submit(list_channel_window, fetcher, channel_id, window_start, window_end): channel_id
                for channel_id in args.channels
                if (str(channel_id), month) not in done_windows
            }
            for future in as_completed(futures):
                channel_id = futures[future]
                items, complete = future.result()
                for item in items:
                    if item["link"] in known:
                        continue
                    writer.add({
                        "link": item["link"],
                        "article_id": article_id(item["link"]),
                        "channel_id": channel_id,
                        "category": item["category"] or EQUITY_CHANNELS.get(channel_id, ""),
                        "title": item["title"],
                        "description": item["description"],
                        "publication_date": item["publication_date"],
                        "month": month,
                    })
                    known.add(item["link"])
                    month_links += 1
                if complete and full_past_month:
                    finished.append({"channel_id": channel_id, "month": month, "articles": len(items)})
            # Ghi meta của tháng ra đĩa rồi mới đánh dấu (kênh, tháng) xong
            writer.flush()
            STORE.mark_windows(finished)
            done_windows.update((str(row["channel_id"]), month) for row in finished)
            new_links += month_links
            print(f"{month}: +{month_links} bai (tong {len(known)})")
    except BaseException:
        # Ctrl+C / mất mạng: các luồng đang chờ thử lại dừng ngay. Tháng đang dở chưa đánh dấu
        # xong nên lần sau liệt kê lại (link đã ghi thì bỏ qua)
        fetcher.stop_event.set()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        writer.flush()
    print(f"[meta] bai moi lan nay: {new_links}")


def crawl_content(args: argparse.Namespace, fetcher: Fetcher) -> None:
    """Tải trang từng bài trong meta (trong --start/--end, --channels, --shard) chưa có."""
    meta = STORE.read_meta().astype("string")
    first_month, last_month = f"{args.start:%Y-%m}", f"{args.end:%Y-%m}"
    in_range = meta[(meta["month"] >= first_month) & (meta["month"] <= last_month)] if len(meta) else meta
    if in_range.empty:
        print(f"[content] meta chua co bai nao trong {first_month} .. {last_month} ({STORE.meta_path}). "
              f"Chay --phase meta cho khoang nay truoc.")
        return
    done_links = STORE.done_article_links()
    failed_links = STORE.failed_links()
    channels = {str(channel) for channel in args.channels}
    todo = in_range[in_range["channel_id"].astype(str).isin(channels)
                    & ~in_range["link"].isin(done_links) & ~in_range["link"].isin(failed_links)]
    if args.shard:
        shard, shards = map(int, args.shard.split("/"))
        todo = todo[pd.to_numeric(todo["article_id"], errors="coerce").fillna(0).astype("int64") % shards == shard - 1]
    if args.max_articles is not None:
        todo = todo.head(args.max_articles)
    rows = todo.to_dict("records")
    print(f"[content] {first_month} .. {last_month} | {len(meta)} bai trong meta, da tai {len(done_links)}, "
          f"loi bo qua {len(failed_links)} | can tai {len(rows)}")

    writer = STORE.article_writer()
    new_articles = 0
    failed: list[tuple[str, str]] = []
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    try:
        futures = [pool.submit(fetch_article, fetcher, row) for row in rows]
        for count, future in enumerate(as_completed(futures), 1):
            url, row, error, permanent = future.result()
            if row is None:
                failed.append((url, error))
                if permanent:
                    STORE.add_failed([{"link": url, "reason": error}])
            else:
                writer.add(row)
                new_articles += 1
            if count % 200 == 0 or count == len(rows):
                rate = count / (time.monotonic() - started)
                eta_hours = (len(rows) - count) / rate / 3600
                print(f"  {count}/{len(rows)} bai | {rate:.2f} bai/giay | con ~{eta_hours:.1f} gio | loi {len(failed)}")
    except BaseException:
        # Ctrl+C / mất mạng: huỷ các bài chưa tải, luồng đang chờ thử lại dừng ngay
        fetcher.stop_event.set()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        writer.flush()  # ghi nốt bài đã tải

    print(f"[content] bai moi lan nay: {new_articles} | loi/bo qua: {len(failed)}")
    for url, error in failed[:10]:
        print(f"  {error}: {url}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["all", "meta", "content", "export"], default="all",
                        help="meta: cot tu trang danh sach; content: tai trang bai; export: chi gop part -> parquet + csv mau")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2010, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--channels", type=int, nargs="+", default=list(EQUITY_CHANNELS),
                        help="channelID can quet (mac dinh EQUITY_CHANNELS)")
    parser.add_argument("--shard", default=None, help="K/N: may thu K trong N may chia nhau phase content (VD 1/3)")
    parser.add_argument("--max-articles", type=int, default=None, help="phase content: dung sau N bai (de chay thu)")
    parser.add_argument("--delay", type=float, default=1.0, help="khoang cach toi thieu (giay) giua 2 request")
    parser.add_argument("--workers", type=int, default=1, help="so luong request song song (van chiu --delay chung)")
    parser.add_argument("--timeout", type=float, default=30.0, help="giay cho moi request")
    parser.add_argument("--proxy", default=None,
                        help="di qua proxy khi trang chan IP, vd http://127.0.0.1:8080 hoac socks5h://127.0.0.1:1080")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    fetcher = Fetcher(min_interval=args.delay, timeout=args.timeout, proxy=args.proxy)
    try:
        if args.phase in ("all", "meta"):
            crawl_meta(args, fetcher)
            STORE.export("meta")
        if args.phase in ("all", "content"):
            crawl_content(args, fetcher)
        if args.phase in ("all", "content", "export"):
            STORE.export("news")
        if args.phase == "export":
            STORE.export("meta")
    except NetworkDown as error:
        print(f"\n[dung] {error}\nGop part vao file tong; chay lai de lam tiep.")
        export_on_stop()
    except KeyboardInterrupt:
        # Part đã ghi trong finally; gộp vào file tổng rồi thoát ngay, không chờ các request đang treo.
        # Ctrl+C lần nữa trong lúc gộp thì part vẫn còn (chỉ xoá sau khi ghi xong), lần sau gộp tiếp.
        print("\n[Ctrl+C] Da dung; gop part vao file tong, chay lai de lam tiep.", flush=True)
        try:
            export_on_stop()
        finally:
            os._exit(130)


def export_on_stop() -> None:
    """Dừng giữa chừng: gộp part đã ghi vào meta.parquet / news.parquet."""
    STORE.export("meta")
    STORE.export("news")


if __name__ == "__main__":
    main()
