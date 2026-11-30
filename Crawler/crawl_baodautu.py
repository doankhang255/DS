"""Crawl 3 mục của baodautu.vn, xuất theo format của news_common.py:
- "Sức khỏe doanh nghiệp" (/suc-khoe-doanh-nghiep-d53): mục của bộ thử, 99% equity; ngừng cập nhật
  từ 01/2026.
- "Đầu tư tài chính" (/dau-tu-tai-chinh-d6): tài chính, chứng khoán, ngân hàng; vẫn cập nhật, ~45%
  bài có mã công ty ở tiêu đề/sapo.
- "Thông tin doanh nghiệp" (/thong-tin-doanh-nghiep-d36): tin sản phẩm, dịch vụ của doanh nghiệp.
category ghi theo đường dẫn mục như bộ thử ("/suc-khoe-doanh-nghiep-d53").

Cách lấy danh sách bài: trang danh mục /{mục}/p{trang}, quét lần lượt từng mục đến trang không
còn bài mới (sitemap theo tháng của trang đang lỗi "Not found act function sitemap_month"). Trang
danh mục không ghi ngày nên lần nào cũng quét hết các trang; bài đã tải thì bỏ qua. Bài nằm ở
nhiều mục thì lấy category của mục quét trước. Thông tin bài lấy từ thẻ meta, ngày đăng từ dòng
"tác giả - dd/mm/yyyy HH:MM", content từ các <p> của #content_detail_news.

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
CATEGORIES = [
    "/suc-khoe-doanh-nghiep-d53",
    "/dau-tu-tai-chinh-d6",
    "/thong-tin-doanh-nghiep-d36",
]
LIST_URL = "https://baodautu.vn{category}/p{page}"
MAX_PAGES = 5000
MAX_BAD_PAGES = 5  # trang danh sách tải lỗi liên tiếp thì coi như hết mục

ARTICLE_LINK_PATTERN = re.compile(r"^https://baodautu\.vn/[a-z0-9-]+-d\d+\.html$")
POST_TIME_PATTERN = re.compile(r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2})")
# Danh sách bài của mục; cột phải (col300) và khối doanh nghiệp (long_form_home) là bài mục khác
LIST_XPATH = (
    '//div[contains(@class, "list_news_home") or contains(@class, "news_focus")'
    ' or contains(@class, "news_top_box") or contains(@class, "col235")]//a/@href'
)
MAIN_LIST_XPATH = '//div[contains(@class, "list_news_home")]//a/@href'


def list_batches(fetcher, start: date, end: date):
    for category in CATEGORIES:
        seen_main_links: set[str] = set()
        bad_pages = 0
        for page in range(1, MAX_PAGES + 1):
            if fetcher.stop_event.is_set():
                return
            response = fetcher.request("GET", LIST_URL.format(category=category, page=page))
            if response is None or response.status_code != 200:
                # 1 trang lỗi thì bỏ qua trang đó, không bỏ cả phần còn lại của mục
                bad_pages += 1
                print(f"  [bo qua] {category} trang {page}: khong lay duoc danh sach ({bad_pages}/{MAX_BAD_PAGES})")
                if bad_pages >= MAX_BAD_PAGES:
                    break
                continue
            bad_pages = 0
            document = parse_html(response.content)
            # Quá trang cuối, trang danh mục vẫn hiện lại danh sách cũ thay vì trang trống
            main_links = {link for link in document.xpath(MAIN_LIST_XPATH) if ARTICLE_LINK_PATTERN.match(link)}
            if not main_links - seen_main_links:
                break
            seen_main_links |= main_links
            links = [link for link in document.xpath(LIST_XPATH) if ARTICLE_LINK_PATTERN.match(link)]
            yield f"{category} trang {page}", [(link, category) for link in dict.fromkeys(links)]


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