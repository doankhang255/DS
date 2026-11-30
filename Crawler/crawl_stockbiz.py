"""Crawl tin của stockbiz.vn ở 4 mục như bộ thử: Doanh nghiệp, Kinh tế (nay là /vi-mo), Thị trường,
Tài chính; xuất theo format của news_common.py.

Cách lấy danh sách bài: trang danh mục /{mục}?trang={N}, 20 bài/trang, bài mới trước, mỗi bài có
thời gian đăng (<time datetime>), nên dừng khi cả trang cũ hơn --start. Tin trên stockbiz có từ
khoảng 9/2021. Bài nằm ở nhiều mục thì lấy category của mục quét trước. Ngày đăng lấy từ
datePublished (JSON-LD) của trang bài, content từ các <p> của .article-body, author là báo gốc
(stockbiz tổng hợp tin từ báo khác).

Lưu ý: robots.txt của stockbiz khai báo Content-Signal "ai-train=no" (không cho dùng nội dung để
huấn luyện / fine-tune mô hình AI).

Ví dụ (từ thư mục gốc dự án):
    python Crawler\\crawl_stockbiz.py --start 2026-10-01 --max-articles 20   # chạy thử
    python Crawler\\crawl_stockbiz.py                   # toàn bộ, chạy tiếp được
    python Crawler\\crawl_stockbiz.py --export-only     # chỉ xuất lại 2 file parquet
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
MAX_PAGES = 20000
# Trang danh sách tải lỗi / không đọc ra bài thì bỏ qua trang đó; chỉ coi là hết mục khi gặp liền
# chừng này trang như vậy (trước đây 1 trang lỗi là bỏ luôn phần còn lại của mục)
MAX_BAD_PAGES = 5

ARTICLE_LINK_PATTERN = re.compile(r"^/tin-tuc/[^/]+/\d+$")
TITLE_SUFFIX_PATTERN = re.compile(r"\s*·\s*Stockbiz\s*$", re.IGNORECASE)
# Danh sách chính nằm ở cột trái; cột phải (<aside>) và cuối trang là bài nổi bật của mục khác
LIST_ITEM_XPATH = '//div[contains(@class, "lg:col-span-8")]//article'


def list_batches(fetcher, start: date, end: date):
    for slug, category in CATEGORIES.items():
        bad_pages = 0
        for page in range(1, MAX_PAGES + 1):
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
                if bad_pages >= MAX_BAD_PAGES:  # đã quá trang cuối của mục
                    break
                continue
            bad_pages = 0
            yield f"{slug} trang {page} ({max(published_dates)})", items
            if max(published_dates) < start:
                break


def parse_article(content: bytes, link: str, category: str) -> dict | None:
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
        author=ld_json_value(document, "name"),
        publication_date=publication_date,
        content=paragraphs(body[0] if body else None),
    )


if __name__ == "__main__":
    news_common.run(sys.modules[__name__])