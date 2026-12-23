"""Crawl stockbiz.vn, 4 mục: Doanh nghiệp, Kinh tế (/vi-mo), Thị trường, Tài chính (tin có từ ~09/2021).

Trang danh mục /{mục}?trang={N} (20 bài, mới trước, có ngày đăng): dừng mục khi cả trang cũ hơn ngày bắt
đầu của mục (mặc định ngày mới nhất của mục trong file, lùi vài ngày; hoặc --start). Ngày đăng từ
datePublished (JSON-LD), content từ <p> của .article-body.

Lưu ý: robots.txt khai báo "ai-train=no" - không dùng nội dung để huấn luyện mô hình AI.

Ví dụ (từ thư mục gốc dự án):
    python Crawler\\crawl_stockbiz.py --start 2026-10-01 --max-articles 20   # chạy thử
    python Crawler\\crawl_stockbiz.py                   # crawl tiếp từ ngày mới nhất trong file tới hôm nay
    python Crawler\\crawl_stockbiz.py --export-only     # chỉ gộp part vào stockbiz_news.parquet
    python Crawler\\crawl_stockbiz.py --categories doanh-nghiep --start 2021-09-01   # chỉ 1 mục
    python Crawler\\crawl_stockbiz.py --categories doanh-nghiep --start-page 3000 --end 2023-05-18
        # crawl bù đoạn cũ, bỏ qua các trang mới hơn
"""

from __future__ import annotations

import re
import sys
from datetime import date
from urllib.parse import urljoin

import news_common
from news_common import (
    first_attribute,
    first_text,
    keywords_json,
    ld_json_value,
    make_row,
    normalize_datetime,
    paragraphs,
    parse_html,
)

NAME = "stockbiz"
DOMAIN = "stockbiz.vn"
DEFAULT_DELAY = 0.5
BASE_URL = "https://stockbiz.vn"
CATEGORIES = {
    "doanh-nghiep": "Doanh nghiệp",
    "vi-mo": "Kinh tế",
    "thi-truong": "Thị trường",
    "tai-chinh": "Tài chính",
}
selected_categories = dict(CATEGORIES)  # đặt bằng --categories
start_page = 1  # đặt bằng --start-page
MAX_PAGES = 20000
MAX_BAD_PAGES = 5  # trang lỗi / không có bài thì bỏ qua; liền chừng này trang thì coi là hết mục

ARTICLE_LINK_PATTERN = re.compile(r"^/tin-tuc/[^/]+/\d+$")
TITLE_SUFFIX_PATTERN = re.compile(r"\s*·\s*Stockbiz\s*$", re.IGNORECASE)
# Chỉ cột trái; cột phải và cuối trang là bài của mục khác
LIST_ITEM_XPATH = '//div[contains(@class, "lg:col-span-8")]//article'


def add_arguments(parser) -> None:
    """Thêm tham số riêng: chọn mục, trang danh sách bắt đầu."""
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=list(CATEGORIES),
        default=list(CATEGORIES),
        help="chi quet cac muc nay (slug), mac dinh ca 4 muc",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
        help="bat dau tu trang danh sach nay o moi muc (bo qua cac trang moi hon), mac dinh 1",
    )


def configure(args) -> None:
    """Áp dụng các tham số riêng của stockbiz (mục, trang bắt đầu)."""
    global start_page
    start_page = max(1, args.start_page)
    use_sections(args.categories)


def sections() -> list[str]:
    """Trả danh sách mục đang chọn, để mỗi mục crawl độc lập (mục này lỗi thì vẫn sang mục sau)."""
    return list(selected_categories)


def use_sections(slugs: list[str]) -> None:
    """Đặt lại danh sách mục cần crawl."""
    selected_categories.clear()
    selected_categories.update((slug, name) for slug, name in CATEGORIES.items() if slug in slugs)


def list_batches(fetcher, start: date, end: date, resume):
    """Duyệt từng trang danh mục, lấy link bài; dừng khi cả trang cũ hơn ngày bắt đầu."""
    for slug, category in selected_categories.items():
        start = resume.start_for(category)
        bad_pages = 0
        for page in range(start_page, MAX_PAGES + 1):
            if fetcher.stop_event.is_set():
                return
            response = fetcher.request("GET", f"{BASE_URL}/{slug}?trang={page}")
            if response is None or response.status_code != 200:
                bad_pages += 1
                print(f"  [bo qua] {slug} trang {page}: khong lay duoc danh sach ({bad_pages}/{MAX_BAD_PAGES})")
                if bad_pages >= MAX_BAD_PAGES:
                    break
                continue
            items = []
            published_dates = []
            for article in parse_html(response.content).xpath(LIST_ITEM_XPATH):
                hrefs = [href for href in article.xpath(".//a/@href") if ARTICLE_LINK_PATTERN.match(href)]
                times = article.xpath(".//time/@datetime")
                if not hrefs or not times:
                    continue
                published = date.fromisoformat(times[0][:10])
                published_dates.append(published)
                if start <= published <= end:
                    items.append((urljoin(BASE_URL, hrefs[0]), category))
            if not published_dates:
                bad_pages += 1
                print(f"  [bo qua] {slug} trang {page}: khong doc ra bai nao ({bad_pages}/{MAX_BAD_PAGES})")
                if bad_pages >= MAX_BAD_PAGES:
                    break
                continue
            bad_pages = 0
            yield f"{slug} trang {page} ({max(published_dates)})", items
            if max(published_dates) < start:
                break


def parse_article(content: bytes, link: str, category: str) -> dict | None:
    """Đọc trang bài: ngày đăng từ JSON-LD, nội dung từ .article-body."""
    document = parse_html(content)
    published_raw = ld_json_value(document, "datePublished")
    if not published_raw:
        return None
    publication_date = normalize_datetime(published_raw)

    title = first_attribute(document, '//meta[@property="og:title"]/@content')
    title = TITLE_SUFFIX_PATTERN.sub("", title or first_text(document, "//title"))
    body = document.xpath('//div[contains(@class, "article-body")]')
    return make_row(
        link=link,
        domain=DOMAIN,
        category=category,
        title=title,
        description=first_attribute(document, '//meta[@name="description"]/@content'),
        keywords=keywords_json(first_attribute(document, '//meta[@name="keywords"]/@content')),
        publication_date=publication_date,
        content=paragraphs(body[0] if body else None),
    )


if __name__ == "__main__":
    news_common.run(sys.modules[__name__])