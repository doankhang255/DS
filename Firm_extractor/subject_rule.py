"""Luật chọn 1 công ty chủ thể cho bài đang có đúng 2 mã chủ thể (bước 2 của extract_firm.ipynb).

Mỗi bài chỉ gắn cho 1 công ty chủ thể. Bài 2 chủ thể thật ra gồm nhiều loại: giao dịch giữa 2 công ty ("A mua cp
B"), thông báo chung cho 2 mã (chốt cổ tức, niêm yết bổ sung), báo cáo phân tích của công ty chứng khoán, bài thị
trường, và bài chỉ có 1 công ty nhưng bị gắn thêm mã nhầm do tên viết tắt trùng mã khác (VNG/VNZ, MIC/MIG,
FPT Online/FOC, TNS Holdings/TNS...). Luật dưới đây thử trên 210 bài đọc tay (2 mẫu, 110 + 100 bài): giữ đúng
công ty ở ~70% bài, chọn nhầm công ty 1-3%, bỏ sót ~10% (bài có 1 chủ thể mà luật bỏ cả hai); xem
claude_cham/review_chu_the/ nếu còn.

Thứ tự, dừng ở bước đầu khớp:
1. Tiêu đề dạng "MÃ: ..." (kiểu Stockbiz / Vietstock) và MÃ là 1 trong 2 mã, không phải công ty chứng khoán:
   giữ MÃ. Với công ty chứng khoán, tiền tố có khi chỉ là nguồn nhận định ("SSI: HSG có thể bị loại khỏi VNM ETF",
   "MBS: ... VietinBank có thể lãi") có khi là chủ thể ("VCI: Lãi lớn từ mảng IB..."): bỏ qua tiền tố, xét bước sau.
2. Cả 2 mã cùng nằm ở tiêu đề (lần nhắc đầu tiên): bài về cả hai ("SHS và FLC gia nhập HNX 30"), bỏ cả hai.
3. Một mã được nhắc nhiều hơn rõ rệt (chênh >= MIN_MENTION_GAP lần và gấp >= MIN_MENTION_RATIO lần): giữ mã đó.
   Chênh 1 lần coi như ngang nhau: 26% bài có bên thắng chỉ hơn đúng 1 lần nhắc, chọn theo đó gần như ngẫu nhiên.
4. Còn lại bỏ cả hai: bài thành "tin tổng hợp và thị trường" (không có công ty chủ thể).
Không dùng "mã nằm ở tiêu đề" làm tiêu chí riêng để chọn 1 trong 2: mã nhận nhầm do tên viết tắt trùng cũng nằm ở tiêu
đề ("FPT Online: ..." khớp cả FPT lẫn FOC).
Hai mã cùng 1 công ty (SIC = ANI, SAME_COMPANY_SYMBOLS) không phải 2 chủ thể: giữ nguyên.
"""

from __future__ import annotations

import re

# Chênh lệch số lần nhắc tối thiểu để chọn 1 trong 2 mã (không dùng tiền tố): hơn >= GAP lần và gấp >= RATIO lần.
MIN_MENTION_GAP = 2
MIN_MENTION_RATIO = 1.5
TITLE_PREFIX = re.compile(r"^\s*([A-Z0-9]{3,4})\s*:")
TITLE_POSITION = "tiêu đề"


def pick_subject(title: str, subjects: dict[str, tuple[int, str]], securities: frozenset[str],
                 company_group_of: dict[str, tuple[str, ...]] | None = None) -> list[str]:
    """Các mã chủ thể còn giữ của bài có đúng 2 mã chủ thể.

    title: tiêu đề bài. subjects: đúng 2 mã -> (số lần công ty được nhắc trong cả bài, vị trí lần nhắc đầu: "tiêu đề" /
    "sapo" / "nội dung"). securities: mã các công ty chứng khoán (tiền tố của họ không dùng để chọn).
    company_group_of: mã -> nhóm các mã cùng 1 công ty (SIC/ANI), hai mã cùng nhóm thì giữ cả hai.
    Trả [mã] (giữ 1 công ty), [] (bỏ cả hai) hoặc cả 2 mã nếu cùng 1 công ty."""
    if len(subjects) != 2:
        raise ValueError(f"pick_subject cần đúng 2 mã chủ thể, nhận {sorted(subjects)}")
    (a, (mentions_a, position_a)), (b, (mentions_b, position_b)) = sorted(subjects.items())
    group = (company_group_of or {}).get(a)
    if group is not None and group == (company_group_of or {}).get(b):
        return [a, b]
    prefix = TITLE_PREFIX.match(title or "")
    if prefix and prefix.group(1) in subjects and prefix.group(1) not in securities:
        return [prefix.group(1)]
    if position_a == TITLE_POSITION and position_b == TITLE_POSITION:
        return []
    high, low = max(mentions_a, mentions_b), min(mentions_a, mentions_b)
    if high - low >= MIN_MENTION_GAP and high >= MIN_MENTION_RATIO * max(low, 1):
        return [a if mentions_a > mentions_b else b]
    return []
