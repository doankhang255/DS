"""Crawl mục "Kinh doanh" của dantri.com.vn (category "Kinh doanh" như bộ thử), xuất theo format
của news_common.py.

Cách lấy danh sách bài: sitemap theo tháng của chính trang
(https://dantri.com.vn/sitemaps/Article-{năm}-{tháng}-01.xml, có từ 2005), giữ link trong thư mục
/kinh-doanh/. Không quét trang danh mục vì robots.txt của dantri cấm các trang /trang-N. Ngày đăng
lấy từ datePublished (JSON-LD) của trang bài, content từ các <p> của #desktop-in-article (bỏ ảnh,
chú thích ảnh); bài cũ (khoảng 2010) không có <p> thì lấy từng <div> con của khung đó.

Ví dụ (từ thư mục gốc dự án):
    python Crawler\\crawl_dantri.py --start 2024-01-01 --max-articles 20   # chạy thử
    python Crawler\\crawl_dantri.py                     # 2010-01-01 .. hôm nay, chạy tiếp được
    python Crawler\\crawl_dantri.py --export-only       # chỉ xuất lại 2 file parquet
"""

from __future__ import annotations

import re
import sys
from datetime import date, datetime

from lxml import etree

import news_common
from news_common import (
    NON_BODY_TAGS,
    first_attribute,
    first_text,
    iter_months,
    keywords_json,
    ld_json_value,
    make_row,
    normalize_datetime,
    paragraphs,
    parse_html,
)

NAME = "dantri"
DOMAIN = "dantri.com.vn"
# robots.txt của dantri đặt Crawl-delay: 1 cho các bot lớn
DEFAULT_DELAY = 1.0
CATEGORY = "Kinh doanh"
SITEMAP_URL = "https://dantri.com.vn/sitemaps/Article-{year}-{month:02d}-01.xml"
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

# /kinh-doanh/<slug>-<yyyymmddHHMMSS + ms>.htm (từ khoảng 2016); bài cũ hơn: <slug>-<10 chữ số>.htm,
# không có ngày trong link (VD ...-1265170719.htm đăng 31/01/2010)
ARTICLE_LINK_PATTERN = re.compile(r"^https://dantri\.com\.vn/kinh-doanh/[a-z0-9-]+-(?:(\d{8})\d{9}|\d{10})\.htm$")
TITLE_SUFFIX_PATTERN = re.compile(r"\s*\|\s*Báo Dân trí\s*$", re.IGNORECASE)


def list_batches(fetcher, start: date, end: date):
    for year, month in iter_months(start, end):
        response = fetcher.request("GET", SITEMAP_URL.format(year=year, month=month))
        if response is None or response.status_code != 200:
            print(f"  [bo qua] sitemap {year}-{month:02d}: khong tai duoc")
            continue
        root = etree.fromstring(response.content, parser=etree.XMLParser(recover=True, huge_tree=True))
        items = []
        for loc in root.iterfind("sm:url/sm:loc", SITEMAP_NS) if root is not None else []:
            link = (loc.text or "").strip()
            match = ARTICLE_LINK_PATTERN.match(link)
            if not match:
                continue
            # Link cũ không có ngày: sitemap đã chia theo tháng nên giữ cả tháng
            if match.group(1) is None or start <= datetime.strptime(match.group(1), "%Y%m%d").date() <= end:
                items.append((link, CATEGORY))
        yield f"{year}-{month:02d}", items


def div_lines(container) -> str:
    """Bài cũ (khoảng 2010) không có <p>: mỗi đoạn là 1 <div> con trực tiếp của khung nội dung.
    Bỏ khối có ảnh / bảng (ảnh kèm chú thích)."""
    if container is None:
        return ""
    lines = []
    for child in container:
        if child.tag in NON_BODY_TAGS or child.xpath(".//figure | .//table | .//img"):
            continue
        text = " ".join(child.text_content().split())
        if text:
            lines.append(text)
    return "\n".join(lines)


def parse_article(content: bytes, link: str, category: str) -> dict | None:
    document = parse_html(content)
    published_raw = ld_json_value(document, "datePublished")
    if not published_raw:
        return None
    publication_date = normalize_datetime(published_raw)

    title = first_attribute(document, '//meta[@property="og:title"]/@content')
    if not title:
        title = TITLE_SUFFIX_PATTERN.sub("", first_text(document, "//title"))
    body = document.xpath('//div[@id="desktop-in-article"]')
    if not body:
        body = document.xpath('//article[@id="articleContent"]')
    return make_row(
        link=link,
        domain=DOMAIN,
        category=category,
        title=title,
        description=first_attribute(document, '//meta[@name="description"]/@content'),
        keywords=keywords_json(first_attribute(document, '//meta[@name="keywords"]/@content')),
        author=first_text(document, '//*[contains(@class, "author-name")]'),
        publication_date=publication_date,
        content=paragraphs(body[0] if body else None) or div_lines(body[0] if body else None),
    )


if __name__ == "__main__":
    news_common.run(sys.modules[__name__])