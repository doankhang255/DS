"""Crawl mục "Doanh nghiệp" của diendandoanhnghiep.vn (category "Doanh nghiệp" như bộ thử), xuất
theo format của news_common.py.

Lưu ý: hiện trang trả 403 cho User-Agent của dự án (news_common.USER_AGENT), nên crawler dừng ngay
và báo lỗi. Không đổi User-Agent để lách: cần xin phép trang trước.

Cách lấy danh sách bài: API nút "Xem thêm" của trang mục
(/api/getMoreArticle/channel_empty_{PublisherId bài cuối}_376_0, 15 bài/lần, bài mới trước, có
thời gian đăng), nên dừng khi gặp bài cũ hơn --start. Tin trên trang có từ 2018. Ngày đăng lấy từ
datePublished (JSON-LD) của trang bài, content từ các <p> của div.entry (bỏ ảnh, chú thích, khối
"Có thể bạn quan tâm").

Ví dụ (từ thư mục gốc dự án):
    python Crawler\\crawl_diendandoanhnghiep.py --max-articles 20   # chạy thử
    python Crawler\\crawl_diendandoanhnghiep.py                     # toàn bộ, chạy tiếp được
    python Crawler\\crawl_diendandoanhnghiep.py --export-only       # chỉ xuất lại 2 file parquet
"""

from __future__ import annotations

import sys
from datetime import date, datetime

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

NAME = "diendandoanhnghiep"
DOMAIN = "diendandoanhnghiep.vn"
DEFAULT_DELAY = 0.5
BASE_URL = "https://diendandoanhnghiep.vn"
CATEGORY = "Doanh nghiệp"
CHANNEL_URL = BASE_URL + "/doanh-nghiep"
MORE_API_URL = BASE_URL + "/api/getMoreArticle/channel_empty_{publisher_id}_376_0"

# Đoạn trong div.entry không thuộc thân bài
NON_BODY_CLASSES = {"image_center_wp", "image_caption", "editor-related-block", "block-heading"}
NON_BODY_BLOCK_CLASSES = {"sc-longform-header"}


def list_batches(fetcher, start: date, end: date):
    response = fetcher.request("GET", CHANNEL_URL)
    if response is None or response.status_code != 200:
        status = "khong tai duoc" if response is None else f"http {response.status_code}"
        print(f"  [dung] trang muc {CHANNEL_URL}: {status} (trang chan crawler?)")
        return
    nodes = parse_html(response.content).xpath('//ul[contains(@class, "onecms__loading")]/li[@pid]')
    publisher_id = nodes[-1].get("pid") if nodes else None
    first_items = [(node.xpath(".//a/@href")[0], CATEGORY) for node in nodes if node.xpath(".//a/@href")]
    yield "trang muc", first_items

    while publisher_id:
        response = fetcher.request(
            "GET", MORE_API_URL.format(publisher_id=publisher_id), headers={"X-Requested-With": "XMLHttpRequest"}
        )
        if response is None or response.status_code != 200:
            print(f"  [dung] API sau bai {publisher_id}: khong lay duoc danh sach")
            return
        data = [item for item in response.json() if str(item["PublisherId"]) != publisher_id]
        if not data:
            return
        published = [datetime.strptime(item["Time_yyyyMMddHHmmss"], "%Y%m%d%H%M%S").date() for item in data]
        items = [(item["LinktoMe2"], CATEGORY) for item, day in zip(data, published) if start <= day <= end]
        yield f"den {min(published)}", items
        if min(published) < start:
            return
        publisher_id = str(data[-1]["PublisherId"])


def parse_article(content: bytes, link: str, category: str) -> dict | None:
    document = parse_html(content)
    published_raw = ld_json_value(document, "datePublished")
    if published_raw:
        publication_date = normalize_datetime(published_raw)
    else:
        # VD "12/8/2022 10:45:17 AM" (tháng/ngày/năm)
        published_raw = first_attribute(document, '//meta[@property="article:published_time"]/@content')
        if not published_raw:
            return None
        publication_date = datetime.strptime(published_raw, "%m/%d/%Y %I:%M:%S %p").strftime("%Y-%m-%d %H:%M:%S")

    title = first_attribute(document, '//meta[@property="og:title"]/@content') or first_text(document, "//h1")
    body = document.xpath('//div[contains(concat(" ", normalize-space(@class), " "), " entry ")]')
    return make_row(
        link=link,
        domain=DOMAIN,
        category=category,
        title=title,
        description=first_attribute(document, '//meta[@name="description"]/@content'),
        keywords=keywords_json(first_attribute(document, '//meta[@name="keywords"]/@content')),
        author=first_text(document, '//*[contains(@class, "sc-longform-header")]//*[contains(@class, "author")]'),
        publication_date=publication_date,
        content=paragraphs(body[0] if body else None, NON_BODY_CLASSES, NON_BODY_BLOCK_CLASSES),
    )


if __name__ == "__main__":
    news_common.run(sys.modules[__name__])
