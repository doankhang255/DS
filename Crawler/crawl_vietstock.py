"""Crawl equity news của vietstock.vn (các kênh trong EQUITY_CHANNELS), có nội dung bài.

Từng tháng: liệt kê bài của các kênh qua API trang danh sách, rồi tải trang bài chưa có (#vst_detail:
pHead = sapo, pSubTitle + pBody = content, mỗi đoạn 1 dòng). Mặc định mỗi kênh crawl tiếp từ ngày mới nhất
của nó trong file (lùi RECRAWL_DAYS ngày) tới hôm nay; --start để crawl bù. Bài lỗi không ghi lại, lần sau
thử lại.

Đầu ra: Crawler/data/vietstock_news.parquet (cột COLUMNS). Tải trang và lưu file (part tạm, gộp khi dừng)
dùng chung news_common.py.

Ví dụ (từ thư mục gốc dự án):
    python Crawler/crawl_vietstock.py --workers 4 --delay 0.5                          # crawl tiếp tới hôm nay
    python Crawler/crawl_vietstock.py --start 2015-01-01 --end 2015-12-31 --workers 4  # crawl bù 1 khoảng
    python Crawler/crawl_vietstock.py --export-only                                    # chỉ gộp part -> parquet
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urljoin

from lxml import html as lxml_html

import news_common
from news_common import (
    DEFAULT_START,
    OUTPUT_DIR,
    RECRAWL_DAYS,
    Fetcher,
    NetworkDown,
    PartWriter,
    dataset_path,
    first_attribute,
    iter_months,
    latest_dates,
    load_done_links,
    normalize_datetime,
    parts_dir,
)

NAME = "vietstock"  # tên file cho news_common: vietstock_news.parquet, vietstock_parts/
DOMAIN = "vietstock.vn"
BASE_URL = "https://vietstock.vn"
LIST_ENDPOINT = f"{BASE_URL}/StartPage/ChannelContentPage"
PAGE_SIZE = 10  # bài / trang danh sách
DEFAULT_OUT_DIR = OUTPUT_DIR
FLUSH_EVERY = 100  # bài / part tạm

# Kênh con (channelID) có tỉ lệ equity >= 60% trên bộ thử 2010-2023; Nhân vật 80% trên mẫu 30 bài. Đã bỏ:
# Trái phiếu, Phái sinh, Ý kiến chuyên gia, Câu chuyện đầu tư, Nhận định thị trường, Phân tích kỹ thuật,
# Ngân hàng, Kinh tế - Đầu tư, Bảo hiểm, Bất động sản, Vĩ mô, Thuế, Hàng hóa. Thêm kênh: --channels.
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
    "source",
    "publication_date",
    "year",
]
COLUMNS = OUTPUT_COLUMNS  # news_common gộp file theo bộ cột này

ARTICLE_URL_PATTERN = re.compile(r"-(\d+)-(\d+)\.htm$")  # /yyyy/mm/<slug>-<channelID>-<articleID>.htm
TITLE_SUFFIX_PATTERN = re.compile(r"\s*\|\s*Vietstock\s*$", re.IGNORECASE)
TOTAL_ROWS_PATTERN = re.compile(r"totalChannelRow\s*=\s*(\d+)")
LIST_TIME_PATTERN = re.compile(r"^(\d{2})/(\d{2}) (\d{2}:\d{2})$")  # "30/03 18:56", không có năm
# Đoạn nội dung: pBody / pSubTitle, hoặc <li> (tin thông báo); <li> trong bảng là chú thích nên bỏ
CONTENT_XPATH = (
    './/p[contains(concat(" ", normalize-space(@class), " "), " pBody ")'
    ' or contains(concat(" ", normalize-space(@class), " "), " pSubTitle ")]'
    " | .//li[not(ancestor::table)]"
)
# Bài không có pBody: lấy mọi <p> của #vst_detail trừ các class này
NON_CONTENT_CLASSES = {"pTitle", "pHead", "pAuthor", "pSource", "pPublishTimeSource", "pCaption"}


# ---------------------------------------------------------------------------
# Đọc trang danh sách / trang bài
# ---------------------------------------------------------------------------


def iter_month_windows(start: date, end: date):
    """(ngày đầu, ngày cuối) của từng tháng, cắt theo start / end."""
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
    """Chữ của <p> đầu tiên có class `class_name`."""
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
        # Bài cũ có 1 <p> cuối lặp lại tiêu đề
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
        "source": first_text(detail, "pSource"),
        "publication_date": publication_date,
        "year": publication_date[:4],
    }


def parse_list_items(fragment: str, year: int) -> tuple[list[dict], int]:
    """(các bài trên 1 trang danh sách, tổng số bài). `year`: năm của khoảng ngày (danh sách không ghi năm)."""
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
            # Bị escape 2 lần ("&amp;nbsp;"); sapo bị cắt ngắn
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
                # API không tính ngày todate (đo 30/11/2026: 31/10..31/10 ra 0 bài) nên gửi ngày hôm sau
                "todate": (window_end + timedelta(days=1)).isoformat(),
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


def fetch_article(fetcher: Fetcher, link: str, category: str, channel_id: int) -> tuple[str, dict | None, str]:
    """(link, bài, lỗi)."""
    response = fetcher.request("GET", link)
    if response is None:
        return link, None, "khong tai duoc"
    if response.status_code != 200:
        return link, None, f"http {response.status_code}"
    row = parse_article(response.content, link, category, channel_id)
    if row is None:
        return link, None, "khong co thoi gian dang"
    return link, row, ""


# ---------------------------------------------------------------------------
# Crawl
# ---------------------------------------------------------------------------


def channel_starts(out_dir: Path, channels: list[int], start: date | None) -> dict[int, date]:
    """Ngày bắt đầu từng kênh: --start; không thì ngày mới nhất của kênh - RECRAWL_DAYS (kênh chưa có bài: của
    cả file; file trống: DEFAULT_START)."""
    if start is not None:
        return {channel: start for channel in channels}
    latest = latest_dates(out_dir, NAME, key="channel_id")
    if not latest:
        return {channel: DEFAULT_START for channel in channels}
    margin = timedelta(days=RECRAWL_DAYS)
    site_start = max(latest.values()) - margin
    return {channel: latest[str(channel)] - margin if str(channel) in latest else site_start for channel in channels}


def crawl(args: argparse.Namespace, fetcher: Fetcher) -> None:
    done = load_done_links(args.out_dir, NAME)
    starts = channel_starts(args.out_dir, args.channels, args.start)
    first = min(starts.values())
    print(f"{DOMAIN}: {len(args.channels)} kenh, tu {first} (som nhat) .. {args.end} | da co {len(done)} bai")
    if args.start is None:
        for channel, start in sorted(starts.items(), key=lambda item: item[1]):
            print(f"  kenh {channel} ({EQUITY_CHANNELS.get(channel, '?')}): tu {start}")

    writer = PartWriter(parts_dir(args.out_dir, NAME), FLUSH_EVERY, COLUMNS)
    new_articles = 0
    failed: list[tuple[str, str]] = []
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    try:
        for window_start, window_end in iter_month_windows(first, args.end):
            # 1. Liệt kê các kênh song song, mỗi kênh từ ngày bắt đầu của nó
            listings = {
                pool.submit(list_channel_window, fetcher, channel, max(window_start, starts[channel]), window_end): channel
                for channel in args.channels
                if starts[channel] <= window_end
            }
            todo: dict[str, tuple[str, int]] = {}
            incomplete = 0
            for future in as_completed(listings):
                channel = listings[future]
                items, complete = future.result()
                incomplete += not complete
                for item in items:
                    if item["link"] not in done:
                        todo.setdefault(item["link"], (item["category"] or EQUITY_CHANNELS.get(channel, ""), channel))
            todo_items = list(todo.items())
            if args.max_articles is not None:
                todo_items = todo_items[: args.max_articles - new_articles]
            # 2. Tải bài chưa có
            downloads = [pool.submit(fetch_article, fetcher, link, category, channel) for link, (category, channel) in todo_items]
            month_new = 0
            for future in as_completed(downloads):
                link, row, error = future.result()
                if row is None:
                    failed.append((link, error))
                    continue
                writer.add(row)
                done.add(link)
                month_new += 1
            new_articles += month_new
            note = f" | {incomplete} kenh liet ke chua het" if incomplete else ""
            print(f"{window_start:%Y-%m}: {len(todo)} bai chua co, tai moi {month_new} (tong moi {new_articles}){note}")
            if args.max_articles is not None and new_articles >= args.max_articles:
                break
    except BaseException:
        fetcher.stop_event.set()  # Ctrl+C / mất mạng: dừng các luồng ngay
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        writer.flush()  # ghi nốt bài đã tải

    print(f"Bai moi lan nay: {new_articles} | loi/bo qua: {len(failed)}")
    for link, error in failed[:10]:
        print(f"  {error}: {link}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=None,
                        help=f"mac dinh: moi kenh tu ngay moi nhat trong file - {RECRAWL_DAYS} ngay ({DEFAULT_START} neu file trong)")
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--channels", type=int, nargs="+", default=list(EQUITY_CHANNELS),
                        help="channelID can quet (mac dinh EQUITY_CHANNELS)")
    parser.add_argument("--max-articles", type=int, default=None, help="dung sau N bai moi (de chay thu)")
    parser.add_argument("--export-only", action="store_true", help="khong crawl, chi gop part vao vietstock_news.parquet")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="thu muc chua vietstock_news.parquet")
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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    site = sys.modules[__name__]
    news_file = dataset_path(args.out_dir, NAME).name
    if args.export_only:
        news_common.export_all(site, args.out_dir)
        return
    fetcher = Fetcher(min_interval=args.delay, timeout=args.timeout, proxy=args.proxy)
    try:
        crawl(args, fetcher)
        news_common.export_all(site, args.out_dir)
    except NetworkDown as error:
        print(f"\n[dung] {error}\nGop part vao {news_file}; chay lai de lam tiep.")
        news_common.export_all(site, args.out_dir)
    except KeyboardInterrupt:
        # Gộp part rồi thoát ngay, không chờ request đang treo
        print(f"\n[Ctrl+C] Da dung; gop part vao {news_file}, chay lai de lam tiep.", flush=True)
        try:
            news_common.export_all(site, args.out_dir)
        finally:
            os._exit(130)


if __name__ == "__main__":
    main()
