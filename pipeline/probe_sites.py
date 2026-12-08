"""Thử xem máy này có vào được 4 trang báo không (chạy trên GitHub Actions trước khi bật nút Cập nhật trên mạng).

Mỗi trang: tải 1 trang danh sách (in mã HTTP, số byte, số link đọc ra) rồi tải 1 bài (in mã HTTP, độ dài tiêu đề
và nội dung). Dùng đúng hàm đọc trang + User-Agent của crawler. Không ghi file, không cần biến bí mật.

    python -m pipeline.probe_sites                       # cả 4 trang
    python -m pipeline.probe_sites --sites vietstock dantri

Thoát 0 khi mọi trang đều đọc được 1 bài; 1 khi có trang lỗi (dòng cuối ghi trang nào).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Crawler"))

import news_common  # noqa: E402
from news_common import USER_AGENT, Fetcher, Resume  # noqa: E402

SITES = ("vietstock", "stockbiz", "baodautu", "dantri")
LOOKBACK_DAYS = 7  # danh sách: bài trong 7 ngày gần nhất
VIETSTOCK_CHANNEL = 737  # Hoạt động kinh doanh: ngày nào cũng có bài


def list_url(name: str, module, today: date) -> tuple[str, str, dict]:
    """(phương thức, URL, tham số) của trang danh sách đầu tiên, để in mã HTTP thô."""
    if name == "vietstock":
        data = {"channelID": VIETSTOCK_CHANNEL, "page": 1,
                "fromdate": (today - timedelta(days=LOOKBACK_DAYS)).isoformat(),
                "todate": (today + timedelta(days=1)).isoformat()}
        return "POST", module.LIST_ENDPOINT, {"data": data, "headers": {"X-Requested-With": "XMLHttpRequest"}}
    if name == "stockbiz":
        return "GET", f"{module.BASE_URL}/doanh-nghiep?trang=1", {}
    if name == "baodautu":
        return "GET", module.LIST_URL.format(category=module.CATEGORIES[0], page=1), {}
    return "GET", module.SITEMAP_URL.format(year=today.year, month=today.month), {}


def first_links(name: str, module, fetcher: Fetcher, today: date) -> list[tuple[str, str]]:
    """Các (link, mục) đọc được từ trang danh sách đầu tiên, bằng hàm của crawler."""
    start = today - timedelta(days=LOOKBACK_DAYS)
    if name == "vietstock":
        items, _ = module.list_channel_window(fetcher, VIETSTOCK_CHANNEL, start, today)
        return [(item["link"], item["category"]) for item in items]
    if name == "stockbiz":
        module.selected_categories.clear()
        module.selected_categories["doanh-nghiep"] = module.CATEGORIES["doanh-nghiep"]
    resume = Resume(known_links=set(), incremental=False, default_start=start)
    for _label, items in module.list_batches(fetcher, start, today, resume):
        if items:
            return items
    return []


def probe(name: str, today: date) -> tuple[bool, str]:
    module = __import__(f"crawl_{name}")
    fetcher = Fetcher(min_interval=1.0, timeout=30, retries=2, max_consecutive_errors=100)

    method, url, kwargs = list_url(name, module, today)
    began = time.monotonic()
    try:
        response = fetcher.session.request(method, url, timeout=30, **kwargs)
        print(f"  danh sách: HTTP {response.status_code}, {len(response.content):,} byte, "
              f"{time.monotonic() - began:.1f} s ({url})")
    except Exception as error:  # noqa: BLE001 - in lỗi mạng rồi thử tiếp bằng hàm crawler
        print(f"  danh sách: lỗi mạng {error.__class__.__name__}: {str(error)[:150]} ({url})")

    links = first_links(name, module, fetcher, today)
    print(f"  đọc ra {len(links)} link")
    if not links:
        return False, "không đọc ra link nào từ trang danh sách"

    link, category = links[0]
    began = time.monotonic()
    if name == "vietstock":
        channel = int(module.ARTICLE_URL_PATTERN.search(link).group(1))
        _, row, error = module.fetch_article(fetcher, link, category, channel)
    else:
        _, row, error = news_common.fetch_article(module, fetcher, link, category)
    elapsed = time.monotonic() - began
    if row is None:
        print(f"  bài: {error} ({link})")
        return False, f"không đọc được bài: {error}"
    print(f"  bài: tiêu đề {len(row.get('title') or '')} ký tự, nội dung {len(row.get('content') or ''):,} ký tự, "
          f"đăng {row.get('publication_date')}, {elapsed:.1f} s ({link})")
    if not (row.get("content") or "").strip():
        return False, "bài đọc được nhưng nội dung rỗng"
    return True, ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    args = parser.parse_args()

    today = date.today()
    print(f"User-Agent: {USER_AGENT}")
    failed = []
    for name in args.sites:
        print(f"[{name}]")
        try:
            ok, reason = probe(name, today)
        except Exception as error:  # noqa: BLE001 - một trang lỗi không dừng các trang khác
            ok, reason = False, f"{error.__class__.__name__}: {str(error)[:200]}"
        if not ok:
            print(f"  LỖI: {reason}")
            failed.append(name)
    if failed:
        print(f"Không vào được: {', '.join(failed)}")
        sys.exit(1)
    print(f"Vào được cả {len(args.sites)} trang")


if __name__ == "__main__":
    main()
