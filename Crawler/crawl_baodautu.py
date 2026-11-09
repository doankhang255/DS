"""Crawl mục "Sức khỏe doanh nghiệp" của baodautu.vn (cùng mục với bộ thử: category
"/suc-khoe-doanh-nghiep-d53"), xuất theo format của news_common.py.

Cách lấy danh sách bài: trang danh mục /suc-khoe-doanh-nghiep-d53/p{trang}, quét đến trang không
còn bài (sitemap theo tháng của trang đang lỗi "Not found act function sitemap_month"). Trang danh
mục không ghi ngày nên lần nào cũng quét hết các trang; bài đã tải thì bỏ qua. Thông tin bài lấy
từ thẻ meta, ngày đăng từ dòng "tác giả - dd/mm/yyyy HH:MM", content từ các <p> của
#content_detail_news.

Ví dụ (từ thư mục gốc dự án):
    python Crawler\\crawl_baodautu.py --max-articles 20   # chạy thử
    python Crawler\\crawl_baodautu.py                     # toàn bộ mục, chạy tiếp được
    python Crawler\\crawl_baodautu.py --export-only       # chỉ xuất lại 2 file parquet
"""

from __future__ import annotations

import re
import sys
from datetime import date, datetime

import news_common
from news_common import first_attribute, first_text, keywords_json, make_row, paragraphs, parse_html

NAME = "baodautu"
DOMAIN = "baodautu.vn"
DEFAULT_DELAY = 0.5
CATEGORY = "/suc-khoe-doanh-nghiep-d53"
LIST_URL = "https://baodautu.vn/suc-khoe-doanh-nghiep-d53/p{page}"
MAX_PAGES = 2000

ARTICLE_LINK_PATTERN = re.compile(r"^https://baodautu\.vn/[a-z0-9-]+-d\d+\.html$")
POST_TIME_PATTERN = re.compile(r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2})")
# Danh sách bài của mục; cột phải (col300) và khối doanh nghiệp (long_form_home) là bài mục khác
LIST_XPATH = (
    '//div[contains(@class, "list_news_home") or contains(@class, "news_focus")'
    ' or contains(@class, "news_top_box") or contains(@class, "col235")]//a/@href'
)
MAIN_LIST_XPATH = '//div[contains(@class, "list_news_home")]//a/@href'


def list_batches(fetcher, start: date, end: date):
    seen_main_links: set[str] = set()
    for page in range(1, MAX_PAGES + 1):
        response = fetcher.request("GET", LIST_URL.format(page=page))
        if response is None or response.status_code != 200:
            print(f"  [bo qua] trang {page}: khong lay duoc danh sach")
            break
        document = parse_html(response.content)
        # Quá trang cuối, trang danh mục vẫn hiện lại danh sách cũ thay vì trang trống
        main_links = {link for link in document.xpath(MAIN_LIST_XPATH) if ARTICLE_LINK_PATTERN.match(link)}
        if not main_links - seen_main_links:
            break
        seen_main_links |= main_links
        links = [link for link in document.xpath(LIST_XPATH) if ARTICLE_LINK_PATTERN.match(link)]
        yield f"trang {page}", [(link, CATEGORY) for link in dict.fromkeys(links)]


def parse_article(content: bytes, link: str, category: str) -> dict | None:
    document = parse_html(content)
    match = POST_TIME_PATTERN.search(first_text(document, '//span[contains(@class, "post-time")]'))
    if not match:
        return None
    publication_date = datetime.strptime(match.group(1), "%d/%m/%Y %H:%M").strftime("%Y-%m-%d %H:%M:%S")

    title = first_attribute(document, '//meta[@property="og:title"]/@content') or first_text(document, "//h1")
    body = document.xpath('//div[@id="content_detail_news"]')
    return make_row(
        link=link,
        domain=DOMAIN,
        category=category,
        title=title,
        description=first_attribute(document, '//meta[@name="description"]/@content'),
        keywords=keywords_json(first_attribute(document, '//meta[@name="keywords"]/@content')),
        author=first_text(document, '//a[contains(@class, "author")]'),
        publication_date=publication_date,
        content=paragraphs(body[0] if body else None),
    )


if __name__ == "__main__":
    news_common.run(sys.modules[__name__])
