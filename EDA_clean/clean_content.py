"""Làm sạch content của kho tin, mỗi trang web 1 bộ luật.

Đầu vào: data_news/raw_news.parquet - bảng thô ghép các trang (EDA_clean/EDA_raw_news.py), 7 cột.
Đầu ra: data_news/equity_news_clean_content.parquet - 9 cột OUTPUT_COLUMNS, sắp theo ngày đăng; đây là
file Firm_extractor đọc. Mỗi lần chạy ghi đè, chỉ giữ bản mới nhất.

Chỉ làm sạch 3 cột mô hình dùng: title, description (sapo), content. Các cột còn lại (link,
publication_date, domain_norm, category) giữ nguyên như bảng thô: link là khoá bài, domain_norm để tách
theo trang, publication_date để lọc năm / tìm bài đăng lại, category cho Firm_extractor.

Mỗi bài biết mình thuộc trang nào nhờ cột domain_norm: main() tách bảng theo domain_norm, gửi mỗi nhóm
vào hàm của trang đó (CLEANERS: clean_vietstock, clean_stockbiz, clean_baodautu, clean_dantri), rồi ghép
lại. Mỗi hàm clean_<trang> là 1 danh sách bước: các bước chung theo cùng thứ tự + luật riêng của trang.
Trang chưa có hàm riêng thì chạy clean_default (chỉ các bước chung) và in cảnh báo.

Riêng dòng chữ ký (tên tác giả / nguồn) đếm trên cả bảng (find_signatures) rồi dùng chung cho mọi
trang: người viết cho nhiều trang, ở từng trang chưa tới ngưỡng nhưng cộng lại thì vượt. Đo 16/11/2026:
nếu mỗi trang chỉ đếm chữ ký của mình thì 582 bài giữ lại dòng tên tác giả ("Quỳnh Anh", "Hoài Nam").

    python EDA_clean/clean_content.py [--input data_news/raw_news.parquet] [--output ...]

Crawler/news_common.py (export_clean_parquet) import 5 hàm chung ở đây: remove_records_by_content1,
keep_content_between_dic_and_nav, keep_content_before_interest_marker,
remove_title_description_from_content, replace_short_content_with_description - giữ tên và tham số
mặc định.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Callable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from EDA_clean.EDA_raw_news import count_words_in_text  # noqa: E402

DATA_NEWS_DIR = PROJECT_ROOT / "data_news"
INPUT_PATH = DATA_NEWS_DIR / "raw_news.parquet"
OUTPUT_PATH = DATA_NEWS_DIR / "equity_news_clean_content.parquet"
RAW_COLUMNS = ["link", "publication_date", "domain_norm", "category", "title", "description", "content"]
OUTPUT_COLUMNS = ["source_row_id", *RAW_COLUMNS, "content_from_description"]

# ---------------------------------------------------------------------------
# Luật chung
# ---------------------------------------------------------------------------

MIN_YEAR = 2010
# Lọc sapo < 5 chữ như crawler đã làm khi xuất (stockbiz, baodautu). Không áp cho vietstock: 5.586 bài
# vietstock có content mà không có sapo. dantri chỉ bỏ bài sapo ngắn khi content cũng < SHORT_CONTENT_WORDS
# chữ: đo 25/11/2026, 5.741 bài dantri (chủ yếu 2015-2018) có sapo < 5 chữ (5.739 bài sapo rỗng), chỉ 22 bài
# trong đó không có nội dung (content rỗng / chỉ tên tác giả); số còn lại trung vị khoảng 735 chữ.
MIN_DESCRIPTION_WORDS = 5
# Mặc định của remove_records_by_content1 (crawler gọi không truyền phrases)
CONTENT_REMOVE_PHRASES = ("Khóa học online - Phân tích Ngành",)
# Khoảng DIC / Nam Việt: không còn bài nào khớp (đo 16/11/2026) nên không trang nào gọi; giữ vì crawler
# còn import keep_content_between_dic_and_nav.
CONTENT_KEEP_START = "DIC Corp hoàn tất mua thêm để nâng sở hữu công ty con DIC Hospitality lên 99,36% vốn"
CONTENT_KEEP_END = "Chủ tịch Nam Việt đăng ký thoái toàn bộ 900.000 cổ phiếu -"
RELATED_CONTENT_MARKER = (
    "Có thể bạn quan tâm",
    "Xem đáp án tại đây",
    "Xem thêm tại đây",
)
# Dòng tên tác giả / nguồn ("Minh An", "FILI", "Như Ý (Vietstock)", "Viết Vinh tổng hợp"): dòng ngắn
# (<= SIGNATURE_MAX_WORDS chữ, không phân biệt hoa thường) là dòng cuối của >= SIGNATURE_MIN_DOCS bài trong
# cả bảng, hoặc là dòng ngay trước 1 dòng như thế ở cuối >= SIGNATURE_MIN_DOCS bài ("Giang Thanh" trước
# "đầu tư chứng khoán"), hoặc khớp SIGNATURE_PATTERN: đuôi "(Vietstock)" / "tổng hợp" / "(Theo ...)", hay
# "Theo <Nguồn viết hoa>" ("Theo TTXVN", "Theo Bloomberg"; "Theo đó" viết thường thì không). Bỏ ở mọi vị
# trí, vì bài điểm tin ghép nhiều tin mà tin nào cũng kèm tên tác giả. Tên tác giả để lại thì bộ tách công
# ty có thể khớp nhầm ("Phú Long", "Trần Anh").
SIGNATURE_MAX_WORDS = 6
SIGNATURE_MIN_DOCS = 20
SIGNATURE_PATTERN = re.compile(
    r"^.{2,40}?(?:\((?:Vietstock|[Tt]ổng hợp|Theo [^)]{2,40})\)|\s[Tt]ổng hợp)$|^Theo\s+[A-ZĐ][^,;:!?]{1,40}$"
)
# Hộp "Có thể bạn quan tâm:" (+ các dòng "* tiêu đề bài khác" ngay sau) và cụm "Xem thêm / đáp án tại đây"
# chỉ bỏ đúng phần đó: hộp hay nằm gần đầu bài, cụm "Xem thêm tại đây" nằm giữa câu (105 bài vietstock),
# cắt từ đó tới hết bài như keep_content_before_interest_marker thì mất nội dung phía sau.
RELATED_BOX_HEADER = re.compile(r"(?i)^\s*có thể bạn quan tâm\b")
RELATED_LINK_PHRASE = re.compile(r"(?i)\s*(?:>+\s*)?xem (?:thêm|đáp án) tại đây(?:\s*>+)?")
# Không bỏ tự động mọi đoạn dài lặp ở nhiều bài: đo 16/11/2026 thấy lẫn cả nội dung thật theo khuôn ("-
# Chức vụ hiện nay của NCLQ tại tổ chức niêm yết: Ủy viên HĐQT", "PVS - Tổng Công ty cổ phần Dịch vụ Kỹ
# thuật Dầu khí Việt Nam"), nên chỉ bỏ theo danh sách cụ thể trong luật của từng trang.
# Bài đăng lại: content giống hệt (>= DUPLICATE_MIN_WORDS chữ) trong cùng 1 trang, cách bản trước
# <= DUPLICATE_MAX_DAYS ngày -> giữ bản đăng sớm nhất (vietstock đăng lại cùng ngày, sửa nhẹ tiêu đề).
DUPLICATE_MIN_WORDS = 50
DUPLICATE_MAX_DAYS = 3
# Sau khi bỏ các dòng trên, content < SHORT_CONTENT_WORDS chữ là bài không crawl được nội dung (chỉ còn
# tên tác giả, khung bảng) -> thay bằng description. Từ 10 chữ trở lên là nội dung thật dù ngắn.
SHORT_CONTENT_WORDS = 10
# Chữ tiếng Việt có dấu lưu được 2 cách: dựng sẵn (NFC) và tổ hợp (NFD). Nhìn giống nhau nhưng so chuỗi /
# regex không khớp chéo, nên đưa cả 3 cột về NFC trước mọi luật; tiêu đề / sapo (không có xuống dòng)
# gộp khoảng trắng liền nhau thành 1.
TEXT_COLUMNS = ("title", "description", "content")
SINGLE_LINE_COLUMNS = ("title", "description")
# Mọi trang: tiền tố nguồn / nơi đưa tin ở đầu sapo và content - "(Dân trí) - ", "(Vietstock) – " (13.849
# sapo vietstock đo 24/11/2026, kể cả bản gõ sai "(Viestock)", "(Vietsock)", "Vietstock) -"), "(VNF) - ",
# "(NLĐO)-", "(Hà Nội) - ". Chỉ cắt ở đầu: 1 chữ cái + 1-24 ký tự không có ngoặc, đóng ngoặc, gạch nối; cắt cả
# chuỗi tiền tố liền nhau ("(Dân trí) - (Dân trí) – " ở 17 sapo dantri). Không cắt ở đầu các dòng giữa bài: ở
# đó có cả nội dung thật ("(Tiền lương + Thưởng Tết) - ", "(BSR) – ").
SOURCE_PREFIX = re.compile(r"^\s*(?:\(?[^\W\d_][^()\n]{1,24}\)\s*[-–—]\s*)+")

# ---------------------------------------------------------------------------
# Luật riêng từng trang (đo trên kho 16/11/2026; luật nào chỉ khớp bài của 1 trang thì đặt ở trang đó)
# ---------------------------------------------------------------------------

# vietstock: bài quảng cáo khóa học nguyên bài ("Bí quyết đầu tư chứng khoán an toàn và hiệu quả" - 86 bài
# có "Hãy đến với khóa học"; "Tìm siêu cổ phiếu trên thị trường chứng khoán" - 38 bài có "Mẫu biểu đăng ký
# học", đo 24/11/2026).
VIETSTOCK_REMOVE_PHRASES = (*CONTENT_REMOVE_PHRASES, "Hãy đến với khóa học", "Mẫu biểu đăng ký học")
# vietstock: tiêu đề có "khóa học" ("Vietstock khai giảng khóa học ...", "Ngày cuối ưu đãi khóa học Online
# ...") - đo 24/11/2026 cả 60 tiêu đề khác nhau đều là quảng cáo khóa học -> bỏ cả bài.
VIETSTOCK_AD_TITLE = re.compile(r"(?i)\bkh(?:óa|oá) học\b")
# vietstock: khối quảng cáo khóa học cuối bài (lịch khai giảng, học phí, liên hệ) - cắt từ dấu này tới
# hết bài, không phân biệt hoa thường ("Thông tin chi tiết về khóa học" viết thường có ở 127 bài mà bản
# viết HOA cũ không bắt; "khoá" và "Hotline :" là cách viết khác còn sót, đo 24/11/2026). "Làm thế nào để có
# thể tận dụng cơ hội tìm kiếm lợi nhuận" (212 bài mục Cổ phiếu) luôn kéo tới hết bài.
VIETSTOCK_AD_MARKERS = (
    "Thông tin chi tiết về khóa học",
    "Thông tin chi tiết về khoá học",
    "Thông tin về khóa học",
    "Thông tin về khoá học",
    "Mọi thông tin chi tiết liên hệ",
    "Hotline:",
    "Hotline :",
    "Làm thế nào để có thể tận dụng cơ hội tìm kiếm lợi nhuận",
)
# vietstock: dòng mở đầu khối quảng cáo cuối bài -> cắt từ đây tới hết bài: đúng bằng "IR AWARDS 2020";
# "LỊCH KHAI GIẢNG CÁC KHÓA HỌC ONLINE TẠI VIETSTOCK" / "CÁC KHÓA HỌC ONLINE SẮP KHAI GIẢNG TẠI VIETSTOCK"
# (sau đó là danh sách khóa, link đăng ký); "Tất cả kiến thức cần thiết về ... sẽ được trang bị tại khóa học
# online ...".
VIETSTOCK_AD_LINE = re.compile(
    r"(?i)ir awards 20\d\d"
    r"|(?:lịch khai giảng )?các kh(?:óa|oá) học online (?:sắp khai giảng )?tại vietstock[\W_]*"
    r"|tất cả kiến thức cần thiết về .*kh(?:óa|oá) học online.*"
)
# vietstock: dòng bỏ ở mọi vị trí (fullmatch trên dòng đã gộp khoảng trắng, không phân biệt hoa thường).
# Lấy từ danh sách dòng dài lặp ở >= 20 bài (đo 16/11/2026), chỉ giữ loại chắc chắn là rác.
VIETSTOCK_LINE = re.compile(
    "(?i)"
    + "|".join(
        (
            # Khung bảng không crawl được; tiêu đề "* Top cổ phiếu đáng chú ý đầu phiên dd/mm" trong bài điểm
            # tin; dấu "[Bài cập nhật]"
            r"(?:\d\s*phiên:?\s*)+",
            r"giao dịch nhiều(?::| trong \d+ phiên gần nhất)?",
            r"\*?\s*danh sách các mã tăng,? giảm (?:giá|thanh khoản) nhiều nhất.*",
            r"danh sách các mã cổ phiếu tăng và giảm mạnh nhất.*",
            r"\*?\s*dữ liệu sàn \w+ tính đến phiên giao dịch.*",
            r"\*?\s*top cổ phiếu đáng chú ý.*",
            r"\[?bài cập nhật\]?",
            r"giá trị giao dịch nđtnn của hose, hnx và upcom theo ngày\.? đvt: tỷ đồng\.?",
            # Lưu ý / miễn trừ lặp ở hàng trăm - hàng nghìn bài (có chữ "rủi ro", làm lệch phép đếm từ tiêu cực)
            r"lưu ý: chi phí cơ hội trong mô hình định giá.*",
            r"các cổ phiếu này được chọn lọc theo.*",
            r"\(\*\)\s*lưu ý:.*realtime.*",
            r"khuyến nghị mua bán cổ phiếu của các công ty chứng khoán được trích dẫn lại.*",
            r"cần lưu ý rằng mô hình này được thiết lập để sử dụng cho trading ngắn hạn.*",
            # Quảng cáo khóa học / phần mềm chèn vào bài: mọi dòng có "khóa học online" ("KHÓA HỌC ONLINE - ĐẦU
            # TƯ CHỨNG KHOÁN", "* Ưu đãi 50%++ khóa học online ...", dòng "* Hôm nay Vietstock khai giảng khóa
            # học Online ..." trong bài điểm tin) - đo 24/11/2026 mọi dòng như thế còn sót đều là quảng cáo
            r".*\bkh(?:óa|oá) học online\b.*",
            r"(?:>+\s*)?đăng ký ngay\b.*",
            r".*(?:ưu đãi học phí|đóng học phí|ban giáo vụ|học viên đã học|ngày khai giảng|học viên điền mẫu).*",
            r"(?:chiết khấu|ưu đãi|giảm) \d+%.*(?:học phí|học viên|sinh viên).*",
            r"địa điểm (?:đăng ký và )?học:.*",
            r"kể từ năm 2008 đến nay, vietstock đã thực hiện đào tạo.*",
            r"bất kể thiết bị di động của bạn.*",
            r"việc cài đặt phần mềm vào máy tính và lưu trữ dữ liệu.*",
            # Đoạn mở đầu của khối quảng cáo khóa học (đứng ngay trước "Làm thế nào để có thể tận dụng cơ hội...")
            r"làm thế nào để có thể đọc được sự vận hành của thị trường.*",
            r"vn-index đã liên tục giằng co và rung lắc mạnh trong những phiên gần đây.*",
            r"vì vậy, chưa bao giờ việc chọn thời điểm giao dịch.*",
            r"các chỉ số thị trường đã hồi phục khá mạnh sau một giai đoạn điều chỉnh kéo dài.*",
            r"thị trường chứng khoán đang đón nhận đợt hồi phục tích cực\. tuy vậy.*",
            r"mặt khác, phương pháp phản ứng với tin đồn và breaking news.*",
            r"khối lượng giao dịch được hiểu đơn giản là.*",
            r"kể từ khi được hình thành từ những năm đầu thế kỷ 21.*",
            # Quảng bá IR Awards
            r"ir awards (?:là chương trình|công nhận|20\d\d sẽ vinh danh).*",
            r".*\bvafe\b.*\bfili\b.*đồng tổ chức.*",
            r"để lọt vào vòng bình chọn ir.*",
            r"hoạt động công bố thông tin trên thị trường chứng khoán kịp thời và đúng hạn là trách nhiệm.*",
            r"top 3 (?:doanh nghiệp niêm yết|large cap).*(?:đánh giá cao nhất|yêu thích nhất) 20\d\d\.?",
        )
    )
)
VIETSTOCK_JUNK_LINES = ((VIETSTOCK_LINE, None),)

# stockbiz: dòng tác giả kèm báo nguồn ("Thu Trang/Báo Tin tức và Dân tộc", "Uyên Hương/BNEWS/TTXVN",
# "Đức Dũng (TTXVN)", "BBT Tạp chí Năng lượng Việt Nam") - dài hơn SIGNATURE_MAX_WORDS nên luật chữ ký
# chung không bắt.
_NAME = r"[^\W\d_][\w.'-]*(?:\s+[^\W\d_][\w.'-]*){0,4}"
STOCKBIZ_BYLINE = re.compile(
    rf"(?i){_NAME}(?:\s*/\s*(?:báo|tạp chí|bnews|ttxvn|vietnam\+|vov|vtv|vtc)[^/]{{0,40}})+"
    rf"|{_NAME}\s*\((?:ttxvn|vietnam\+|bnews)\)|bbt\s.{{2,60}}"
)
# stockbiz: dòng chỉ là chú thích / nguồn ảnh ("(Ảnh minh họa)" 238 bài, "Ảnh minh họa: TTXVN", "Ảnh:
# VGP/Nhật Bắc", "Quang cảnh hội nghị.", "Ảnh chỉ mang tính minh họa. Nguồn internet", "(Chi tiết báo cáo
# tài chính đình kèm)"). "Ảnh hưởng..." không khớp vì sau "ảnh" phải là ":" / ")".
STOCKBIZ_CAPTION = re.compile(
    "(?i)"
    + "|".join(
        (
            r"\(?ảnh(?:\s+minh\s+h(?:ọa|oạ))?\s*[:)].{0,120}",
            r"\(?ảnh\s+minh\s+h(?:ọa|oạ)\)?\.?",
            r"ảnh chỉ mang tính (?:chất )?minh h(?:ọa|oạ).*",
            r"(?:quang|toàn) cảnh (?:hội nghị|hội thảo|buổi|lễ|phiên|đại hội|cuộc|diễn đàn|sự kiện|chương trình)\b.{0,100}",
            r"\(chi tiết báo cáo tài chính đ[íì]nh kèm\)",
        )
    )
)
STOCKBIZ_JUNK_LINES = ((STOCKBIZ_BYLINE, 12), (STOCKBIZ_CAPTION, 25))
# stockbiz: "Link gốc" của bài lấy lại từ báo khác. Có khi là dòng riêng ("Link gốc", "Link gốc: https://...",
# "(TTXVN/Vietnam+) Link gốc", "Kiến Văn - LINK GỐChttps://...", "Nguồn: Công ty ... - Link gốc"), có khi dính
# ở cuối đoạn ("... đạt 7%. Hà Linh-Link gốc", "... không gian chung Link gốc") hoặc đầu đoạn ("Link gốcCTCP
# Đầu tư LDG ..."). Đo 24/11/2026, luật cũ (chỉ bắt dòng riêng không có URL) để sót 83 bài. Thứ tự: bỏ cả dòng
# nếu trước "link gốc" chỉ có <= 80 ký tự không có dấu hết câu; tên tác giả ngắn sau dấu hết câu; rồi riêng
# cụm "link gốc" (+ URL) ở cuối / đầu dòng. Tên tác giả có < 20 bài thì luật chữ ký không bắt.
# Ký tự của tên / nguồn: không có dấu hết câu, trừ dấu chấm sau chữ viết tắt 1 chữ cái ("L.T") hoặc trước
# chữ thường / số ("Baoquangngai.vn"); "giá trị.Tuệ Giang" là hết câu rồi mới tới tên.
_SOURCE_CHAR = r"(?:[^.!?…\n]|(?<=\b\w)\.(?=\S)|\.(?-i:(?=[a-z0-9])))"
_LINK_TAIL = r"link gốc\s*:?\s*(?:https?://\S*)?[\W_]*"
STOCKBIZ_SOURCE_LINK_REWRITES = (
    (re.compile(rf"(?i)^\s*{_SOURCE_CHAR}{{0,80}}?[-–\s]*{_LINK_TAIL}$"), ""),
    (re.compile(rf"(?i)(?<=[.!?…”\"»])\s*{_SOURCE_CHAR}{{0,40}}?[-–\s]*{_LINK_TAIL}$"), ""),
    (re.compile(rf"(?i)[-–\s]*{_LINK_TAIL}$"), ""),
    (re.compile(rf"(?i)^\s*{_LINK_TAIL}"), ""),
)
# stockbiz: chú thích mô tả ảnh có nguồn ở cuối ("Ngư dân đan lại lưới... (Ảnh: Thanh Vân/TTXVN)") - ở bài
# phóng sự ảnh đây chính là nội dung, nên chỉ cắt phần nguồn, giữ câu mô tả.
# Phần nguồn phải đứng đầu dòng, sau dấu câu, sau " - " hoặc trong ngoặc: "Một số hình ảnh: ..." không bị cắt.
STOCKBIZ_LINE_REWRITES = (
    (re.compile(r"(?i)(?:^|(?<=[.!?)])\s*|\s+[-–]\s+|\s*(?=\())\(?\s*(?:ảnh|bảng)\s*:\s*[^()\n]{1,50}?\)?\s*$"), ""),
    # Email bị trang che thành "[email protected]" khi crawl: không còn thông tin gì
    (re.compile(r"\[email\s*protected\]"), ""),
)

# baodautu (đo 29/11/2026 trên 47.628 bài sau lần làm sạch 25/11, gồm 43 nghìn bài mục d6 / d36 mới crawl):
# tiền tố tên báo không có gạch nối nên SOURCE_PREFIX không bắt - "(Baodautu.vn) ", "(baodautu.vn)" ở đầu 674
# sapo và 59 content, cả bản gõ sai "(baodatu.vn)", "(badautu.vn)", "(baodutu.vn)", "(baodautu)", và "(ĐTCK) "
# (báo Đầu tư Chứng khoán, 20 sapo). Là tên báo nên cắt cả ở đầu dòng giữa bài ("(baodatu.vn) Tại Hội nghị ..."
# sau dòng chú thích ảnh). "(BIDV)" không khớp: sau "b" phải có "d" rồi "t".
BAODAUTU_PREFIX = re.compile(r"(?i)^\s*\(\s*(?:b[a-z]{0,3}d[a-z]{0,3}t[a-z]{0,2}(?:\s*\.\s*vn)?|đtck)\s*\)\s*[-–—:]?\s*")
# baodautu: thẻ HTML sót trong sapo ("... Hà Đông, Hà Nội.</p>", 18 sapo). Content không có thẻ; "M&A;", "F&B;"
# trong content là chữ thật nên không bỏ entity.
BAODAUTU_HTML_TAG = re.compile(r"(?i)</?(?:p|br|div|span|strong|b|i|em)\b[^<>]*/?>")
# baodautu: dòng bỏ ở mọi vị trí (<= 40 chữ): link bài khác / quảng cáo dịch vụ mở đầu bằng ">>" (">> Tham khảo
# dịch vụ: ...", ">> Ngân hàng không thể quá kỳ vọng vào VAMC", ">>> Quét QR để đăng ký tham dự Workshop ...");
# dòng chỉ có "Ảnh minh họa" (+ nguồn).
BAODAUTU_LINE = re.compile(
    r"(?i)>{2,}.*"
    r"|\(?ảnh\s+minh\s+h(?:ọa|oạ)\)?\.?(?:\s*\(?nguồn\s*:[^()]{1,40}\)?\.?)?"
)
BAODAUTU_JUNK_LINES = ((BAODAUTU_LINE, 40),)
BAODAUTU_LINE_REWRITES = (
    (BAODAUTU_PREFIX, ""),
    # Nguồn ảnh: dòng riêng ("Ảnh: NVCC", "Ảnh:Kleo Beauté") hoặc cuối câu chú thích ("... tại ĐHCĐ thường niên
    # 2021. Ảnh: T.H", "Toàn cảnh hội nghị - Ảnh: TC") - 172 dòng. Chỉ cắt phần nguồn, giữ câu mô tả; "hình ảnh:"
    # giữa câu không khớp (trước "ảnh" phải là đầu dòng, dấu câu, " - " hoặc ngoặc). Không bắt "Bảng: ..." như
    # stockbiz: ở baodautu đó là tên bảng ("Bảng: Kế hoạch Chứng khoán KS điều chỉnh").
    (re.compile(
        r"(?i)(?:^|(?<=[.!?)])\s*|\s+[-–]\s+|\s*(?=\())\(?\s*ảnh(?:\s+minh\s+h(?:ọa|oạ))?\s*:\s*[^()\n]{1,50}?\)?\s*$"
    ), ""),
    # "(ảnh minh họa - Lê Anh Dũng)" cuối câu chú thích: cắt cụm này, giữ câu
    (re.compile(r"(?i)\s*\(ảnh\s+minh\s+h(?:ọa|oạ)\s*[-–:]\s*[^()\n]{1,40}\)"), ""),
    # "[email protected]" (606 chỗ ở 458 bài, chủ yếu thông báo mời thầu / tuyển dụng / chăm sóc khách hàng) cùng
    # nhãn và dấu phẩy / chấm phẩy đứng trước: "Email: [email protected]" thành dòng rỗng và bị bỏ, "...(miễn phí
    # 24/7); Email: [email protected]" chỉ còn phần số điện thoại; "(Email: [email protected])" bỏ cả ngoặc rỗng.
    (re.compile(
        r"(?i)[ \t]*[;,]?[ \t]*(?:\b(?:địa chỉ\s+)?(?:e-?mail?|hòm mail|hộp thư)\s*:?\s*)?\[email\s*protected\]"
        r"(?:\s*(?:,|;|/|và|hoặc)\s*\[email\s*protected\])*"
    ), ""),
    (re.compile(r"[ \t]*\([ \t]*\)"), ""),
)
# baodautu: dòng cuối bài là tên tác giả - tác giả viết cho baodautu ít bài nên luật chữ ký chung (>= 20 bài)
# không bắt: "Hải Bằng" (18 bài), "Duy Hữu", "Tường Vi - Hồng Châu" (484 bài, 215 tên khác nhau), hoặc tên kèm
# báo nguồn "N. Tùng (ĐTCK)", "Phong Lan (Tinnhanhchungkhoan.vn)" (318 bài, đều ở dòng cuối). Tên thuần: 1-3
# tên nối bằng gạch, mỗi tên 2-4 chữ viết hoa chữ đầu, mỗi chữ là 1 âm tiết tiếng Việt - nên "Vietnam
# Airlines", "Pacific Airlines", "UOB Việt Nam.", "CTCK IVS", tên viết HOA của người ký thông báo ("LÊ QUỐC
# VĂN") và câu có dấu chấm không khớp. Chỉ xét dòng cuối (tối đa 2 dòng), bài 1 dòng giữ nguyên.
BAODAUTU_BYLINE_SOURCE = re.compile(
    r"(?i).{2,60}?\((?:đtck|tinnhanhchungkhoan(?:\.vn)?|baodautu(?:\.vn)?|bđt)\)"
)
_VI_VOWEL = "aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ"
VI_SYLLABLE = re.compile(rf"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?[{_VI_VOWEL}]{{1,3}}(?:ng|nh|ch|[cmnpt])?")
ORG_NAME_START = re.compile(r"(?i)^(?:công ty|ngân hàng|tập đoàn|tổng công ty|quỹ|ban|hội đồng|ủy ban|uỷ ban|bộ|sở|cục)\b")

# Mọi trang: "(Ảnh minh họa)" ở cuối câu chú thích / cuối đoạn ("Thị trường ô tô vẫn chưa thoát khỏi suy
# thoái. (Ảnh minh họa)") - cắt cụm này, giữ câu.
COMMON_LINE_REWRITES = ((re.compile(r"(?i)\s*\(ảnh\s+minh\s+h(?:ọa|oạ)\)\.?"), ""),)

# find_signatures cắt khối quảng cáo của từng trang trước khi đếm dòng cuối
AD_MARKERS_BY_DOMAIN = {"vietstock.vn": VIETSTOCK_AD_MARKERS}

Step = Callable[[pd.DataFrame], "tuple[pd.DataFrame, int]"]

# ---------------------------------------------------------------------------
# Bước chung
# ---------------------------------------------------------------------------


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _count_words(raw: object) -> int:
    if pd.isna(raw):
        return 0
    return len(re.sub(r"[^\w\s]", " ", str(raw), flags=re.UNICODE).split())


def _first_marker_index(text: str, markers: tuple[str, ...]) -> int:
    """Vị trí sớm nhất của 1 trong các dấu (không phân biệt hoa thường), -1 nếu không có."""
    search_text = text.casefold()
    indexes = [index for marker in markers if (index := search_text.find(marker.casefold())) != -1]
    return min(indexes) if indexes else -1


def filter_records(
    df: pd.DataFrame,
    min_description_words: int | None = None,
    keep_if_content_words: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Bỏ bài không có ngày đăng / đăng trước MIN_YEAR; nếu có min_description_words thì bỏ cả bài sapo
    ít hơn N chữ và bài không có cả content lẫn sapo (như crawler đã lọc khi xuất). keep_if_content_words:
    bài sapo ngắn vẫn giữ nếu content có từ ngần ấy chữ trở lên."""
    keep = df["publication_date"].notna() & df["publication_date"].dt.year.ge(MIN_YEAR)
    if min_description_words is not None:
        enough_text = df["description"].apply(count_words_in_text).ge(min_description_words)
        if keep_if_content_words is not None:
            enough_text |= df["content"].apply(count_words_in_text).ge(keep_if_content_words)
        keep &= enough_text
        keep &= df["content"].notna() | df["description"].notna()
    return df.loc[keep].copy(), int((~keep).sum())


def normalize_text(df: pd.DataFrame, prefix: re.Pattern | None = SOURCE_PREFIX) -> tuple[pd.DataFrame, int]:
    """Đưa title / description / content về Unicode NFC; title, description gộp khoảng trắng. prefix: cắt
    ở đầu description và content (mặc định SOURCE_PREFIX, vd "(Dân trí) - "). Các cột khác giữ nguyên."""
    out = df.copy()
    changed = pd.Series(False, index=out.index)
    for column in TEXT_COLUMNS:

        def normalize(raw: object) -> object:
            if pd.isna(raw):
                return raw
            text = unicodedata.normalize("NFC", str(raw))
            if column in SINGLE_LINE_COLUMNS:
                text = re.sub(r"\s+", " ", text).strip()
            if prefix is not None and column in ("description", "content"):
                text = prefix.sub("", text, count=1)
            return text

        normalized = out[column].map(normalize)
        changed |= normalized.astype("string").fillna("") != out[column].astype("string").fillna("")
        out[column] = normalized
    return out, int(changed.sum())


def rewrite_text(
    df: pd.DataFrame, column: str, rewrites: tuple[tuple[re.Pattern, str], ...]
) -> tuple[pd.DataFrame, int]:
    """Áp lần lượt các (regex, chuỗi thay) lên cả ô của 1 cột, rồi bỏ khoảng trắng 2 đầu; trả về số bài đổi."""

    def rewrite(raw: object) -> object:
        if pd.isna(raw):
            return raw
        text = str(raw)
        for pattern, replacement in rewrites:
            text = pattern.sub(replacement, text)
        return text.strip()

    out = df.copy()
    rewritten = out[column].map(rewrite)
    changed = rewritten.astype("string").fillna("") != out[column].astype("string").fillna("").str.strip()
    out[column] = rewritten
    return out, int(changed.sum())


def remove_records_by_content1(
    df: pd.DataFrame, phrases: tuple[str, ...] = CONTENT_REMOVE_PHRASES
) -> tuple[pd.DataFrame, int]:
    """Bỏ cả bài có content chứa 1 trong các cụm từ (không phân biệt hoa thường)."""
    content = df["content"].astype("string")
    remove_mask = pd.Series(False, index=df.index)
    for phrase in phrases:
        remove_mask |= content.str.contains(phrase, case=False, na=False, regex=False)
    return df.loc[~remove_mask].copy(), int(remove_mask.sum())


def remove_records_by_title(df: pd.DataFrame, pattern: re.Pattern) -> tuple[pd.DataFrame, int]:
    """Bỏ cả bài có tiêu đề khớp pattern (regex search)."""
    remove_mask = pd.Series(
        [not pd.isna(title) and pattern.search(str(title)) is not None for title in df["title"]], index=df.index
    )
    return df.loc[~remove_mask].copy(), int(remove_mask.sum())


def keep_content_between_dic_and_nav(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Giữ đoạn giữa 2 mốc của bài DIC / Nam Việt (không còn bài nào khớp; giữ cho crawler)."""

    def keep_between_markers(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False
        text = str(raw)
        search_text = text.casefold()
        start_index = search_text.find(CONTENT_KEEP_START.casefold())
        if start_index == -1:
            return raw, False
        content_start_index = start_index + len(CONTENT_KEEP_START)
        end_index = search_text.find(CONTENT_KEEP_END.casefold(), content_start_index)
        if end_index == -1:
            return raw, False
        return text[content_start_index:end_index].strip(), True

    out = df.copy()
    cleaned = [keep_between_markers(value) for value in out["content"]]
    out["content"] = [value for value, _ in cleaned]
    return out, sum(changed for _, changed in cleaned)


def keep_content_before_interest_marker(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Cắt content từ "Có thể bạn quan tâm" / "Xem đáp án tại đây" / "Xem thêm tại đây" tới hết bài."""

    def keep_before_marker(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False
        text = str(raw)
        marker_index = _first_marker_index(text, RELATED_CONTENT_MARKER)
        if marker_index == -1:
            return raw, False
        return text[:marker_index].strip(), True

    out = df.copy()
    cleaned = [keep_before_marker(value) for value in out["content"]]
    out["content"] = [value for value, _ in cleaned]
    return out, sum(changed for _, changed in cleaned)


def remove_title_description_from_content(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Bỏ tiêu đề / sapo bị lặp lại trong content (so khớp không phân biệt hoa thường, khoảng trắng mềm)."""
    required_columns = {"content", "title", "description"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Input data must contain columns: {sorted(missing_columns)}")

    def build_flexible_pattern(value: object) -> str | None:
        if pd.isna(value):
            return None
        text = str(value).strip()
        if text == "":
            return None
        return r"\s+".join(re.escape(part) for part in re.split(r"\s+", text))

    def clean_row_content(content: object, title: object, description: object) -> tuple[object, bool]:
        if pd.isna(content):
            return content, False
        original = str(content)
        cleaned = original
        patterns = [p for p in (build_flexible_pattern(description), build_flexible_pattern(title)) if p is not None]
        for pattern in sorted(set(patterns), key=len, reverse=True):
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned, cleaned != original

    out = df.copy()
    cleaned = [clean_row_content(*values) for values in zip(out["content"], out["title"], out["description"])]
    out["content"] = [value for value, _ in cleaned]
    return out, sum(changed for _, changed in cleaned)


def find_signatures(df: pd.DataFrame) -> set[str]:
    """Dòng chữ ký (đã casefold) tính trên cả bảng: content NFC, cắt mốc bài liên quan và khối quảng cáo
    của trang, rồi đếm dòng cuối / dòng áp cuối (xem SIGNATURE_MIN_DOCS)."""
    short = lambda line: len(line.split()) <= SIGNATURE_MAX_WORDS  # noqa: E731
    all_lines = []
    for raw, domain in zip(df["content"], df["domain_norm"]):
        if pd.isna(raw):
            continue
        text = unicodedata.normalize("NFC", str(raw))
        for markers in (RELATED_CONTENT_MARKER, AD_MARKERS_BY_DOMAIN.get(domain, ())):
            if (index := _first_marker_index(text, markers)) != -1:
                text = text[:index]
        lines = [_normalize_line(line).casefold() for line in text.split("\n") if line.strip()]
        if lines:
            all_lines.append(lines)
    last_lines = Counter(lines[-1] for lines in all_lines)
    signatures = {line for line, n in last_lines.items() if n >= SIGNATURE_MIN_DOCS and short(line)}
    before_last = Counter(lines[-2] for lines in all_lines if len(lines) > 1 and lines[-1] in signatures)
    signatures |= {line for line, n in before_last.items() if n >= SIGNATURE_MIN_DOCS and short(line)}
    return signatures


def remove_boilerplate_lines(
    df: pd.DataFrame,
    signatures: set[str] | None = None,
    ad_markers: tuple[str, ...] = (),
    ad_line: re.Pattern | None = None,
    junk_lines: tuple[tuple[re.Pattern, int | None], ...] = (),
    line_rewrites: tuple[tuple[re.Pattern, str], ...] = (),
    strip_update_tag: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Bỏ khối quảng cáo (cắt từ dấu trong ad_markers / dòng khớp ad_line tới hết bài), dòng rác (junk_lines:
    (regex fullmatch, số chữ tối đa)) và dòng chữ ký (signatures + SIGNATURE_PATTERN) ở mọi vị trí.
    line_rewrites: (regex, chuỗi thay) áp lên từng dòng trước khi xét; dòng thành rỗng thì bỏ.
    signatures=None: tự đếm trên df."""
    if signatures is None:
        signatures = find_signatures(df)
    short = lambda line: len(line.split()) <= SIGNATURE_MAX_WORDS  # noqa: E731

    def is_junk(line: str) -> bool:
        if not line:
            return False
        if line.casefold() in signatures or (short(line) and SIGNATURE_PATTERN.match(line) is not None):
            return True
        words = len(line.split())
        return any(
            pattern.fullmatch(line) is not None and (max_words is None or words <= max_words)
            for pattern, max_words in junk_lines
        )

    def clean(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False
        text = str(raw)
        if strip_update_tag:
            text = re.sub(r"(?i)^\s*\[?bài cập nhật\]?\s*", "", text)
        if ad_markers and (index := _first_marker_index(text, ad_markers)) != -1:
            text = text[:index]
        lines = text.split("\n")
        if ad_line is not None:
            for index, line in enumerate(lines):
                if ad_line.fullmatch(_normalize_line(line)):
                    lines = lines[:index]
                    break
        kept = []
        for line in lines:
            was_blank = not line.strip()
            for pattern, replacement in line_rewrites:
                line = pattern.sub(replacement, line)
            normalized = _normalize_line(line)
            if not normalized:
                if was_blank:
                    kept.append(line)  # dòng trống vốn có (ngắt đoạn); dòng chỉ có nguồn ảnh thì bỏ
                continue
            if re.search(r"\w", normalized) and not is_junk(normalized):
                kept.append(line)
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        return text, text != str(raw).strip()

    out = df.copy()
    cleaned = [clean(value) for value in out["content"]]
    out["content"] = [value for value, _ in cleaned]
    return out, sum(changed for _, changed in cleaned)


def is_person_name_line(line: str) -> bool:
    """Dòng chỉ là tên người (xem BAODAUTU_BYLINE_SOURCE): 1-3 tên nối bằng gạch, mỗi tên 2-4 chữ, chữ đầu
    viết hoa, phần sau viết thường, mỗi chữ là 1 âm tiết tiếng Việt; không mở đầu bằng loại hình tổ chức."""
    if ORG_NAME_START.match(line):
        return False
    names = re.split(r"\s*[-–]\s*", line)
    if not 1 <= len(names) <= 3:
        return False
    for name in names:
        words = name.split()
        if not 2 <= len(words) <= 4:
            return False
        for word in words:
            if not (word[0].isupper() and (len(word) == 1 or word[1:].islower())):
                return False
            if VI_SYLLABLE.fullmatch(word.casefold()) is None:
                return False
    return True


def is_baodautu_byline(line: str) -> bool:
    """Dòng tên tác giả cuối bài baodautu: tên kèm báo nguồn ("N. Tùng (ĐTCK)", <= 8 chữ) hoặc tên thuần."""
    return (
        BAODAUTU_BYLINE_SOURCE.fullmatch(line) is not None and len(line.split()) <= 8
    ) or is_person_name_line(line)


def remove_trailing_byline(
    df: pd.DataFrame, is_byline: Callable[[str], bool], max_lines: int = 2
) -> tuple[pd.DataFrame, int]:
    """Bỏ tối đa max_lines dòng cuối content nếu is_byline(dòng đã gộp khoảng trắng); luôn chừa ít nhất 1
    dòng không phải tên tác giả (bài chỉ có 1 dòng giữ nguyên)."""

    def clean(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False
        lines = str(raw).rstrip().split("\n")
        removed = 0
        while removed < max_lines:
            nonblank = [index for index, line in enumerate(lines) if line.strip()]
            if len(nonblank) < 2 or not is_byline(_normalize_line(lines[nonblank[-1]])):
                break
            lines = lines[: nonblank[-1]]
            removed += 1
        if not removed:
            return raw, False
        return "\n".join(lines).strip(), True

    out = df.copy()
    cleaned = [clean(value) for value in out["content"]]
    out["content"] = [value for value, _ in cleaned]
    return out, sum(changed for _, changed in cleaned)


def remove_related_links(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Bỏ hộp "Có thể bạn quan tâm:" cùng các dòng "* tiêu đề bài khác" ngay sau, và cụm "Xem thêm /
    đáp án tại đây" (chỉ bỏ cụm chữ, phần còn lại của câu và của bài giữ nguyên)."""

    def clean(raw: object) -> tuple[object, bool]:
        if pd.isna(raw):
            return raw, False
        kept, in_box = [], False
        for line in str(raw).split("\n"):
            if RELATED_BOX_HEADER.match(line):
                in_box = True
                continue
            if in_box and line.strip().startswith(("*", "•")):
                continue
            in_box = False
            if RELATED_LINK_PHRASE.search(line):
                line = RELATED_LINK_PHRASE.sub("", line)
                if not line.strip():
                    continue
            kept.append(line)
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        return text, text != str(raw).strip()

    out = df.copy()
    cleaned = [clean(value) for value in out["content"]]
    out["content"] = [value for value, _ in cleaned]
    return out, sum(changed for _, changed in cleaned)


def replace_short_content_with_description(
    df: pd.DataFrame,
    min_word_count: int = SHORT_CONTENT_WORDS,
) -> tuple[pd.DataFrame, int]:
    """content < min_word_count chữ (bài không crawl được nội dung) -> description, đánh dấu ở cột
    content_from_description để bước sau không đếm sapo 2 lần."""
    required_columns = {"content", "description"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Input data must contain columns: {sorted(missing_columns)}")

    def clean_description(raw: object) -> object:
        if pd.isna(raw):
            return raw
        description = str(raw).strip()
        if (index := _first_marker_index(description, RELATED_CONTENT_MARKER)) != -1:
            description = description[:index]
        return description.strip()

    out = df.copy()
    short_content_mask = out["content"].apply(_count_words).lt(min_word_count)
    out.loc[short_content_mask, "content"] = out.loc[short_content_mask, "description"].apply(clean_description)
    # Kể cả bài đã được thay từ lần làm sạch trước (content trùng y description)
    same_as_description = out["content"].fillna("").str.strip() == out["description"].fillna("").str.strip()
    out["content_from_description"] = short_content_mask | same_as_description
    return out, int(short_content_mask.sum())


def drop_duplicate_content(
    df: pd.DataFrame, min_words: int = DUPLICATE_MIN_WORDS, max_days: int = DUPLICATE_MAX_DAYS
) -> tuple[pd.DataFrame, int]:
    """Bài đăng lại: content giống hệt (>= min_words chữ, không tính bài lấy sapo) cách bản giữ lại trước đó
    <= max_days ngày -> bỏ, giữ bản đăng sớm nhất. Gọi theo từng trang."""
    content = df["content"].fillna("").str.strip()
    eligible = ~df["content_from_description"] & content.map(_count_words).ge(min_words)
    candidates = df.loc[eligible & content.duplicated(keep=False)]
    drop_index = []
    window = pd.Timedelta(days=max_days)
    for _, group in candidates.sort_values("publication_date", kind="mergesort").groupby(content[candidates.index]):
        anchor = None
        for index, published in group["publication_date"].items():
            if anchor is not None and published - anchor <= window:
                drop_index.append(index)
            else:
                anchor = published
    return df.drop(index=drop_index), len(drop_index)


def run_steps(df: pd.DataFrame, domain: str, steps: list[tuple[str, Step]]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Chạy lần lượt các bước, in và trả về số bài bị bỏ / bị đổi ở từng bước."""
    report = {"Bai vao": len(df)}
    for label, step in steps:
        print(f"[{domain}] {label}...", flush=True)
        df, changed = step(df)
        report[label] = changed
        print(f"[{domain}] {label}: {changed}")
    report["Bai ra"] = len(df)
    return df, report


# ---------------------------------------------------------------------------
# Làm sạch từng trang: mỗi hàm là danh sách bước với luật của trang đó
# ---------------------------------------------------------------------------

STEP_FILTER = "Loc nam < 2010 / sapo ngan"
STEP_NORMALIZE = "Chuan hoa NFC, khoang trang"
STEP_REMOVE_ADS = "Bo bai quang cao"
STEP_REMOVE_AD_TITLES = "Bo bai quang cao (theo tieu de)"
STEP_RELATED = "Bo hop bai lien quan / Xem them tai day"
STEP_SAPO_LINK = "Bo 'Link goc' cuoi sapo"
STEP_TITLE = "Bo tieu de / sapo lap trong content"
STEP_PREFIX_AGAIN = "Cat tien to nguon lo ra o dau content"
STEP_BOILERPLATE = "Bo khoi quang cao, dong mau, chu ky"
STEP_SAPO_PREFIX = "Cat tien to ten bao / the HTML o sapo"
STEP_BYLINE = "Bo dong ten tac gia cuoi bai"
STEP_SHORT = "Content ngan -> sapo"
STEP_DUPLICATE = "Bo content trung (dang lai)"


def clean_vietstock(df: pd.DataFrame, signatures: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """vietstock: bản thô. Giữ bài chỉ có tiêu đề (tin đính kèm file BCTC / NQ), không lọc sapo. Bỏ bài
    quảng cáo khóa học (theo cụm từ trong content và theo tiêu đề)."""
    return run_steps(df, "vietstock.vn", [
        (STEP_FILTER, filter_records),
        (STEP_NORMALIZE, normalize_text),
        (STEP_REMOVE_ADS, partial(remove_records_by_content1, phrases=VIETSTOCK_REMOVE_PHRASES)),
        (STEP_REMOVE_AD_TITLES, partial(remove_records_by_title, pattern=VIETSTOCK_AD_TITLE)),
        (STEP_RELATED, remove_related_links),
        (STEP_TITLE, remove_title_description_from_content),
        (STEP_BOILERPLATE, partial(
            remove_boilerplate_lines, signatures=signatures, ad_markers=VIETSTOCK_AD_MARKERS,
            ad_line=VIETSTOCK_AD_LINE, junk_lines=VIETSTOCK_JUNK_LINES, line_rewrites=COMMON_LINE_REWRITES,
            strip_update_tag=True,
        )),
        (STEP_SHORT, replace_short_content_with_description),
        (STEP_DUPLICATE, drop_duplicate_content),
    ])


def clean_stockbiz(df: pd.DataFrame, signatures: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """stockbiz: file đã xuất (đã qua 5 bước lúc crawl) + phần crawl bù thô. Thêm dòng tác giả kèm báo
    nguồn, dòng chỉ là chú thích ảnh, cụm "Link gốc" (+ tên tác giả, URL), và cắt phần nguồn "(Ảnh: ...)" ở
    cuối câu mô tả ảnh."""
    return run_steps(df, "stockbiz.vn", [
        (STEP_FILTER, partial(filter_records, min_description_words=MIN_DESCRIPTION_WORDS)),
        (STEP_NORMALIZE, normalize_text),
        # 3 bài có "Link gốc" cuối sapo, content quá ngắn nên sau đó content lấy sapo (đo 25/11/2026). Không
        # dùng luật bỏ cả dòng: sapo ngắn không dấu chấm ("Vietbank thông báo chào bán cổ phiếu ra công chúng
        # Link gốc") là nội dung thật.
        (STEP_SAPO_LINK, partial(rewrite_text, column="description", rewrites=STOCKBIZ_SOURCE_LINK_REWRITES[1:])),
        (STEP_RELATED, remove_related_links),
        (STEP_TITLE, remove_title_description_from_content),
        (STEP_BOILERPLATE, partial(
            remove_boilerplate_lines, signatures=signatures, junk_lines=STOCKBIZ_JUNK_LINES,
            line_rewrites=STOCKBIZ_SOURCE_LINK_REWRITES + COMMON_LINE_REWRITES + STOCKBIZ_LINE_REWRITES,
        )),
        (STEP_SHORT, replace_short_content_with_description),
        (STEP_DUPLICATE, drop_duplicate_content),
    ])


def clean_baodautu(df: pd.DataFrame, signatures: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """baodautu: file đã xuất (đã qua 5 bước lúc crawl). Cắt tiền tố "(Baodautu.vn)" / "(ĐTCK)" (sapo và đầu
    dòng content), thẻ HTML ở sapo, nguồn ảnh, "[email protected]", dòng ">>", và dòng tên tác giả cuối bài.
    Giữ dòng tên công ty chứng khoán trong bài góc nhìn CTCK ("CTCK BIDV (BSC)" ở 442 bài): đó là nội dung
    (ai nhận định), Firm_extractor đã không nhận nhầm thành mã ngân hàng."""
    return run_steps(df, "baodautu.vn", [
        (STEP_FILTER, partial(filter_records, min_description_words=MIN_DESCRIPTION_WORDS)),
        (STEP_NORMALIZE, normalize_text),
        (STEP_SAPO_PREFIX, partial(
            rewrite_text, column="description", rewrites=((BAODAUTU_PREFIX, ""), (BAODAUTU_HTML_TAG, "")),
        )),
        (STEP_RELATED, remove_related_links),
        (STEP_TITLE, remove_title_description_from_content),
        (STEP_BOILERPLATE, partial(
            remove_boilerplate_lines, signatures=signatures, junk_lines=BAODAUTU_JUNK_LINES,
            line_rewrites=BAODAUTU_LINE_REWRITES + COMMON_LINE_REWRITES,
        )),
        (STEP_BYLINE, partial(remove_trailing_byline, is_byline=is_baodautu_byline)),
        (STEP_SHORT, replace_short_content_with_description),
        (STEP_DUPLICATE, drop_duplicate_content),
    ])


def clean_dantri(df: pd.DataFrame, signatures: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """dantri: bản thô (jsonl của crawler). Bài sapo ngắn / rỗng vẫn giữ nếu content có từ
    SHORT_CONTENT_WORDS chữ; dòng tên tác giả cuối bài ("An Hạ", "Phương Mai - Quốc Thắng") do bước chữ
    ký bỏ."""
    return run_steps(df, "dantri.com.vn", [
        (STEP_FILTER, partial(
            filter_records, min_description_words=MIN_DESCRIPTION_WORDS, keep_if_content_words=SHORT_CONTENT_WORDS,
        )),
        (STEP_NORMALIZE, normalize_text),
        (STEP_RELATED, remove_related_links),
        (STEP_TITLE, remove_title_description_from_content),
        # Dòng đầu content là chú thích video / tiêu đề, dòng sau mới là "(Dân trí) - <sapo>": bỏ dòng tiêu đề
        # và sapo xong thì tiền tố lộ ra ở đầu content (2 bài, đo 25/11/2026)
        (STEP_PREFIX_AGAIN, partial(rewrite_text, column="content", rewrites=((SOURCE_PREFIX, ""),))),
        (STEP_BOILERPLATE, partial(remove_boilerplate_lines, signatures=signatures, line_rewrites=COMMON_LINE_REWRITES)),
        (STEP_SHORT, replace_short_content_with_description),
        (STEP_DUPLICATE, drop_duplicate_content),
    ])


def clean_default(df: pd.DataFrame, signatures: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Trang chưa có hàm riêng: chỉ các bước chung."""
    domain = str(df["domain_norm"].iloc[0]) if len(df) else "?"
    return run_steps(df, domain, [
        (STEP_FILTER, partial(filter_records, min_description_words=MIN_DESCRIPTION_WORDS)),
        (STEP_NORMALIZE, normalize_text),
        (STEP_RELATED, remove_related_links),
        (STEP_TITLE, remove_title_description_from_content),
        (STEP_BOILERPLATE, partial(remove_boilerplate_lines, signatures=signatures, line_rewrites=COMMON_LINE_REWRITES)),
        (STEP_SHORT, replace_short_content_with_description),
        (STEP_DUPLICATE, drop_duplicate_content),
    ])


CLEANERS = {
    "vietstock.vn": clean_vietstock,
    "stockbiz.vn": clean_stockbiz,
    "baodautu.vn": clean_baodautu,
    "dantri.com.vn": clean_dantri,
}


def clean_by_domain(df: pd.DataFrame, signatures: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách theo domain_norm, mỗi nhóm chạy hàm của trang đó, rồi ghép lại (thứ tự nhóm như bảng vào).
    Trả về bảng đã làm sạch và bảng số bài theo bước x trang."""
    parts, reports = [], {}
    for domain, group in df.groupby("domain_norm", sort=False):
        cleaner = CLEANERS.get(domain)
        if cleaner is None:
            print(f"[canh bao] {domain}: {len(group)} bai chua co ham lam sach rieng -> chi chay buoc chung")
            cleaner = clean_default
        part, reports[domain] = cleaner(group.copy(), signatures)
        parts.append(part)
    report = pd.DataFrame(reports).fillna(0).astype(int)
    return pd.concat(parts, ignore_index=True), report


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=INPUT_PATH, help="bang tho (co cot domain_norm)")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Khong thay {args.input}. Chay python EDA_clean/EDA_raw_news.py de ghep bang tho truoc.")
    raw = pd.read_parquet(args.input)
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise SystemExit(f"{args.input} thieu cot: {sorted(missing)}")
    raw = raw[RAW_COLUMNS]
    print(f"Bai vao: {len(raw)} ({args.input})")

    signatures = find_signatures(raw)
    print(f"Dong chu ky dem tren ca bang: {len(signatures)}")
    clean, report = clean_by_domain(raw, signatures)

    # Sắp theo ngày đăng (trùng giờ thì giữ thứ tự gốc); source_row_id = số thứ tự dòng sau khi sắp.
    # Khoá bền của bài là link / article_id = sha1(link)[:16], không phải source_row_id.
    clean = clean.sort_values("publication_date", kind="mergesort").reset_index(drop=True)
    clean.insert(0, "source_row_id", range(len(clean)))
    clean = clean[OUTPUT_COLUMNS]
    if not clean["link"].is_unique:
        raise SystemExit("Loi: link bi trung sau khi lam sach")
    write_parquet_atomic(clean, args.output)

    print("\nSo bai theo buoc x trang:")
    print(report.to_string())
    print("\nSo bai ra theo nam x trang:")
    year = clean["publication_date"].dt.year
    print(pd.crosstab(year, clean["domain_norm"], margins=True, margins_name="Tong").to_string())
    print(f"\ncontent_from_description: {int(clean['content_from_description'].sum())} bai")
    print(f"Ghi {len(clean)} bai -> {args.output}")


if __name__ == "__main__":
    main()
