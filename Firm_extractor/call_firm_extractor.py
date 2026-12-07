"""Tách mã chứng khoán cho từng bài tin (offline, theo vn_stock_symbols.csv).

Cấu trúc file:
  PHẦN 0 - Danh sách mã và tên công ty (đọc vn_stock_symbols.csv, nhóm cùng công ty)
  PHẦN 1 - Luật cho MÃ chứng khoán viết trong bài       -> find_symbol_spans (kèm vị trí ký tự)
  PHẦN 2 - Luật cho TÊN công ty viết trong bài           -> _match_name_spans, find_short_name_spans
  PHẦN 3 - Ghép mã và tên theo vị trí thành kết quả 1 bài -> extract_symbols_offline
  PHẦN 4 - Khoá bài (article_id) và gắn mã cho 1 nhóm bài  -> tag_articles (worker của extract_firm.ipynb)
Bài được đọc 1 lần; 2 kênh mã / tên cùng trả vị trí ký tự, PHẦN 3 gỡ chỗ chồng nhau (mã nằm trong tên)
và đếm "Tên (HOSE: MÃ)" là 1 lần nhắc.
"""
import hashlib
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import pandas as pd

# ===========================================================================
# PHẦN 0 - DANH SÁCH MÃ VÀ TÊN CÔNG TY
# ===========================================================================

SYMBOLS_PATH = Path(__file__).resolve().parent.parent / "data_news" / "vn_stock_symbols.csv"

# Cùng 1 công ty mang nhiều mã (đổi mã khi chuyển sàn): tin về công ty được gán cho tất cả
# các mã trong nhóm, và tên nào trong nhóm cũng khớp ra cả nhóm. vn_stock_symbols.csv mỗi
# mã chỉ có 1 tên (tên hiện tại), nên tên cũ của nhóm khai báo ở đây.
SAME_COMPANY_SYMBOLS = [
    (("ANI", "SIC"), ("CTCP Đầu tư - Phát triển Sông Đà", "Công ty Cổ phần ANI")),
]
# Mã trong nhóm luôn xếp theo thứ tự chữ cái, để so được với tuple mã của tên dùng chung
# (load_symbols cũng xếp) dù khai báo ở trên theo thứ tự nào
SAME_COMPANY_GROUPS = {tuple(sorted(symbols)) for symbols, _ in SAME_COMPANY_SYMBOLS}
COMPANY_GROUP_OF = {symbol: group for group in SAME_COMPANY_GROUPS for symbol in group}


def read_symbol_names() -> pd.DataFrame:
    """vn_stock_symbols.csv, mỗi tên 1 dòng: tên chính thức (organ_name) và tên cũ trước khi đổi
    tên (old_names, tìm từ kho tin; nguồn và ngày đổi tên của từng tên ở name_history.csv); mỗi cột có
    thể nhiều tên, cách nhau " | "."""
    raw = pd.read_csv(SYMBOLS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    names = raw["organ_name"] + "|" + raw["old_names"]
    sym = raw.assign(organ_name=names.str.split("|")).explode("organ_name")
    sym["organ_name"] = sym["organ_name"].str.strip()
    # Mã rời sàn không có tên vẫn giữ 1 dòng tên rỗng (bị bỏ ở load_symbols); bỏ ô old_names trống
    return sym[(sym["organ_name"] != "") | ~sym.duplicated("symbol")]


@lru_cache(maxsize=1)
def load_symbols() -> tuple[frozenset, dict, dict, dict]:
    """(tập mã cổ phiếu, tên chuẩn hoá -> mã, lõi tên -> mã, tên phụ -> mã); mỗi tên -> tuple mã.

    Tên chuẩn hoá và lõi tên theo luật ở PHẦN 2 (normalize_name, name_core).
    Tên phụ: lõi bỏ chữ "tổng" ("Tổng công ty IDICO" -> "idico"), chỉ dùng khi không trùng
    lõi của công ty khác. Không bỏ chữ "ngân hàng": ngân hàng không được viết là "CTCP/Cty/
    Tập đoàn" + tên ("Cty Hàng hải" không phải Ngân hàng TMCP Hàng Hải - MSB). Nhiều công ty khác nhau có đúng cùng tên chính thức
    ("CTCP Nam Việt" = ANV và NAV, "CTCP Xây dựng Số 5" = SC5 và VC5) thì tên đó giữ đủ các
    mã - tên đó không tự ra mã được, xem extract_symbols_offline; lõi/tên phụ trùng giữa các
    công ty tên khác nhau thì bỏ, không đoán. Nhóm trong SAME_COMPANY_SYMBOLS: mọi tên của
    nhóm khớp ra cả nhóm.
    """
    sym = read_symbol_names()
    full = sym["organ_name"].map(normalize_name)  # mã rời sàn không có tên -> "", bị bỏ ở build_index
    core = full.map(name_core)
    alias = core.where(core.str.startswith("tổng ")).str[len("tổng "):]

    def build_index(keys: pd.Series) -> dict[str, tuple[str, ...]]:
        """Tên -> các mã. Giữ khi tên chỉ thuộc 1 mã (kể cả nhiều tên của cùng mã trùng lõi),
        hoặc nhiều mã có đúng cùng tên chính thức; trùng lõi giữa các tên khác nhau của
        nhiều mã thì bỏ."""
        groups: dict[str, list[tuple[str, str]]] = {}
        for key, symbol, full_name in zip(keys, sym["symbol"], full):
            if isinstance(key, str) and len(key) >= 4:
                groups.setdefault(key, []).append((symbol, full_name))
        index = {}
        for key, items in groups.items():
            symbols = tuple(sorted({s for s, _ in items}))
            if len(symbols) == 1 or len({f for _, f in items}) == 1:
                index[key] = symbols
        return index

    by_full = build_index(full)
    by_core = build_index(core)
    core_keys = set(core)
    by_alias = {k: s for k, s in build_index(alias).items() if k not in core_keys}
    for symbols, names in SAME_COMPANY_SYMBOLS:
        group = tuple(sorted(symbols))
        for name in names:
            key = normalize_name(name)
            by_full[key] = group
            if len(name_core(key)) >= 4:
                by_core[name_core(key)] = group
    return frozenset(sym["symbol"]), by_full, by_core, by_alias


@lru_cache(maxsize=1)
def securities_symbols() -> frozenset:
    """Mã của các công ty chứng khoán (tên trong danh sách có chữ "chứng khoán")."""
    return sector_symbols("chứng khoán")


@lru_cache(maxsize=None)
def sector_symbols(sector: str) -> frozenset:
    """Mã của các công ty có tên chứa cụm chữ `sector` ("chứng khoán", "bảo hiểm")."""
    sym = read_symbol_names()
    return frozenset(sym.loc[sym["organ_name"].map(normalize_name).str.contains(rf"\b{sector}\b"), "symbol"])


# Hiệu lực theo ngày (các dòng loai = "luật ngày - mã" / "luật ngày - tên" trong name_history.csv):
# mã / tên chỉ thuộc công ty trong khoảng [tu, den] - mã được cấp lại cho công ty khác, tên đổi chủ.
# Ngoài khoảng thì là công ty ở cột truoc / sau (trống: bỏ). Ví dụ: trước 2017 mã MSC là Chứng khoán
# Mê Kông (nay HFT), sau 2020 MSC đã huỷ niêm yết; trước 2022 "Camimex" là Camimex Group (CMX), không
# phải CTCP Camimex (CMM). Khoảng ngày lấy từ kho tin (các chỗ báo viết "Tên (MÃ)" kèm ngày đăng).
# "luật ngày - mã" áp cho mã viết trong bài, "luật ngày - tên" cho tên công ty / thương hiệu khớp ra
# mã đó. Các dòng khác của name_history.csv (tên cũ / tên hiện tại kèm ngày đổi tên) chỉ để tra cứu:
# tên cũ của 1 công ty dù ở thời điểm nào vẫn là công ty đó, không có tên nào thuộc 2 mã.
NAME_HISTORY_PATH = SYMBOLS_PATH.parent / "name_history.csv"
PERIOD_PREFIX = "luật ngày - "


@lru_cache(maxsize=1)
def load_periods() -> dict[tuple[str, str], tuple]:
    """(mã, "mã" / "tên") -> (từ ngày, đến ngày, mã trước khoảng, mã sau khoảng)."""
    raw = pd.read_csv(NAME_HISTORY_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    raw = raw[raw["loai"].str.startswith(PERIOD_PREFIX)]
    day = lambda s: pd.Timestamp(s) if s else None
    return {(r.symbol, r.loai[len(PERIOD_PREFIX):]): (day(r.tu), day(r.den), r.truoc, r.sau) for r in raw.itertuples()}


def dated_symbol(symbol: str, kind: str, date) -> str | None:
    """Mã đúng của 1 lần khớp (kind "mã" / "tên") theo ngày đăng bài; None = bỏ lần khớp này."""
    rule = load_periods().get((symbol, kind))
    if rule is None or date is None:
        return symbol
    start, end, before, after = rule
    if start is not None and date < start:
        return before or None
    if end is not None and date > end + pd.Timedelta(days=1):
        return after or None
    return symbol


# ===========================================================================
# PHẦN 1 - LUẬT CHO MÃ CHỨNG KHOÁN VIẾT TRONG BÀI
# ===========================================================================

# Luật 1.1 - Mã dễ nhầm: mã đứng trơn chỉ được nhận khi bài có thêm bằng chứng - mã đó kèm tên
# sàn hoặc ngay sau chữ "Chứng khoán" (luật 1.3), hoặc có tên công ty của mã (PHẦN 2).
# Đưa vào danh sách khi mã viết hoa trùng với:
# - từ viết tắt / thuật ngữ thông dụng: tiền tệ, chức danh, loại hình doanh nghiệp, chỉ số
#   kinh tế, xếp hạng...;
# - viết tắt cơ quan nhà nước: bộ, ủy ban, ngân hàng nhà nước...;
# - tên, thương hiệu của công ty / quỹ / sản phẩm khác, hoặc tên cũ của công ty khác.
# Tiêu chí trên toàn kho tin: mã đứng trơn >= 25 lần nhưng có tên sàn đi kèm < 5% số lần;
# mã có tỉ lệ cao hơn chỉ đưa vào khi đã xem ngữ cảnh và phần đứng trơn chủ yếu là nghĩa khác.
# Không đưa vào mã đứng trơn vẫn đúng là công ty đó (kể cả khi công ty chưa niêm yết trong
# giai đoạn của kho tin).
# Đã xem ngữ cảnh: SMA (đường trung bình động "SMA 50", "SMA(20)" trong bài phân tích kỹ thuật),
# LAI (chữ viết hoa "TƯƠNG LAI", "CAT LAI PORT").
AMBIGUOUS_SYMBOLS = {
    "AVG", "BCA", "BCR", "BIG", "BOT", "BSC", "BSL", "BWA", "CAR", "CCP", "CDH", "CEO",
    "CGV", "CHC", "CIP", "CMC", "CNC", "CNN", "CPH", "CPI", "CSI", "DAS", "DCF", "DCG",
    "DIC", "DMS", "DNA", "DNT", "DOC", "DWS", "EPC", "FCC", "FSO", "GIC", "HAC", "HDS",
    "HSV", "ICT", "MDF", "MEF", "MTA", "MTV", "NAV", "NDT", "NJC", "NO1", "PLE", "QNP",
    "SBG", "SCG", "SGI", "SPC", "SPV", "THM", "TIN", "TPS", "TTC", "USD", "VDB", "VEC",
    "VFS", "VNX", "VPA", "VPS", "VRG", "VTM", "ALC", "ANI", "AUM", "BQP", "HPA", "SCA",
    "TCX", "TEC", "UPS", "BTC", "SBV", "SSC", "TCT", "TOP", "IFC", "SMA", "LAI",
}

# Mã dễ nhầm theo bài: mã trùng mã/viết tắt của một tổ chức khác, nhưng ngoài các bài nói về tổ
# chức đó thì mã đứng trơn vẫn đúng là công ty. Bài có cụm chữ khớp mẫu thì mã đứng trơn cũng cần
# bằng chứng như mã dễ nhầm (luật 1.1). Quỹ ETF / quỹ đầu tư niêm yết ở nước ngoài, công ty tư vấn,
# công ty con trùng mã.
AMBIGUOUS_IN_ARTICLE = {
    "VNM": re.compile(r"VNM ETF|Vietnam ETF|Market Vectors"),
    "VNL": re.compile(r"(?i)vinaland|vinacapital"),
    "VNI": re.compile(r"(?i)vinaland|vinacapital"),
    "BCG": re.compile(r"(?i)boston consulting|tư vấn boston"),
    "MSB": re.compile(r"Masan Beverage"),
    # Mã chứng khoán của công ty khác dùng cùng chữ, xem luật ngày trong name_history.csv: VinCommerce viết tắt VCM,
    # Chứng khoán Mê Kông (MSC tới 2017), Chứng khoán An Bình (mã thành viên ABS)
    "VCM": re.compile(r"(?i)vincommerce|wincommerce|vinmart"),
    "MSC": re.compile(r"(?i)mê kông|mekong"),
    "ABS": re.compile(r"(?i)an bình"),
}

# Luật 1.2 - Mã đứng trơn: 3 ký tự viết hoa có trong danh sách mã, không dính chữ/dấu chấm hai
# bên. Mỗi mã tìm được xét tiếp ngữ cảnh ngay trước/sau nó (luật 1.3, 1.4) - chỉ cần xem vài ký
# tự quanh mã, không cắt cả đoạn từ đầu bài.
BARE_SYMBOL = re.compile(r"(?<![\w.])([A-Z][A-Z0-9]{2})(?![\w])")
CONTEXT_CHARS = 20

# Luật 1.3 - Ngữ cảnh xác nhận mã: bằng chứng chắc chắn là mã, dùng để xác nhận mã dễ nhầm (luật 1.1).
# - Tên sàn ngay trước ("HOSE: CEO"): tên sàn không phân biệt hoa/thường ("HoSE", "UpCoM"...).
#   Không có "OTC": thị trường tự do không phải sàn niêm yết, mã sau "OTC:" là mã đứng trơn.
# - "Chứng khoán"/"CTCK" ngay trước ("Chứng khoán VFS", "CTCK FPT"): chỉ nhận khi mã là của một
#   công ty chứng khoán; mã khác sau các chữ này thì bỏ. "CTCK FPT (FPTS)" là Chứng khoán FPT
#   (FTS), không phải mã FPT; "Công ty chứng khoán SJC" không phải Sông Đà 1.01 (SJC); "sàn
#   chứng khoán SSI" vẫn là SSI. Không áp dụng cho "mã chứng khoán BID" (đó là cách gọi mã).
EXCHANGE_BEFORE = re.compile(r"\b(?i:hose|hsx|hnx|upcom)\s*:\s*\Z")
SECURITIES_BEFORE = re.compile(r"(?<!\w)(?<!mã )(?:chứng khoán|ctck)\s*$", re.IGNORECASE)

# Luật 1.4 - Ngữ cảnh không phải mã: bỏ mã khi chữ ngay trước/sau cho thấy chắc chắn là nghĩa
# khác. Mỗi dòng: (mẫu khớp ở cuối đoạn ngay trước mã, mẫu khớp ở đầu đoạn ngay sau mã, chỉ áp
# dụng cho các mã này - None là mọi mã). Thêm trường hợp mới bằng 1 dòng ở đây.
NOT_SYMBOL_CONTEXTS = [
    # Thành phố: "TP. HCM"
    (re.compile(r"(?:TP|Tp|tp)\.?\s*$"), None, None),
    # Đơn vị tiền: "2,1 tỷ VND", tỷ giá "VND/USD"
    (re.compile(r"(?:\d|tỷ|triệu|nghìn|ngàn)\s*$"), None, {"VND"}),
    (None, re.compile(r"/"), {"VND"}),
    # Số hiệu văn bản: "Thông tư 64/2010/TT-BTC", "Văn bản 8058/BTC-CST", "TT-BTC" - mã dính liền
    # sau cụm bắt đầu bằng số và "/", hoặc sau tiền tố loại văn bản + gạch nối. Không bỏ mọi mã
    # dính gạch nối: "Sacombank-SBS", "cặp STB-EIB" vẫn là công ty. Dùng \Z chứ không dùng $: $
    # khớp cả trước "\n" cuối, khiến ngày cuối dòng "30/9/2011\nSSC" bị coi là số hiệu.
    (re.compile(r"(?:(?<!\S)\d+/\S*|(?<![\w-])(?:TT|TTLT|QĐ|NĐ|NQ|CT|CV|TB)-)\Z"), None, None),
    # Học vị: "PGS.TS", "PGS. TS", "PGS-TS", "PGS.TSKH" là Phó giáo sư.
    (None, re.compile(r"\s*[.\-–]?\s*TS(?:KH)?\b"), None),
    # Quỹ ETF trên sàn Mỹ trùng mã Vinamilk: "VNM ETF", "Market Vectors Vietnam ETF (VNM)". AMBIGUOUS_IN_ARTICLE
    # chỉ bắt VNM cần bằng chứng; bài có cả Vinamilk thì 2 dòng này giữ cho "VNM ETF" không bị đếm là
    # lần nhắc Vinamilk.
    (None, re.compile(r"\s+ETF\b"), {"VNM"}),
    (re.compile(r"ETF\s*\(\s*\Z"), None, {"VNM"}),
    # Không cần dòng riêng cho "PV GAS D" / "PV Gas South" (PGD / PGS, chứa mã GAS): luật 1.6 đã chặn qua
    # thương hiệu.
]


def not_a_symbol(token: str, before: str, after: str) -> bool:
    """Luật 1.4: ngữ cảnh quanh mã cho thấy đây không phải mã chứng khoán."""
    return any((only is None or token in only)
               and (before_pattern is None or before_pattern.search(before))
               and (after_pattern is None or after_pattern.match(after))
               for before_pattern, after_pattern, only in NOT_SYMBOL_CONTEXTS)


# Luật 1.5 - Mã / thương hiệu + chữ loại hình công ty con, quỹ: tên của công ty con hay quỹ (chưa
# niêm yết) mang mã hoặc thương hiệu công ty mẹ, không phải công ty mẹ: "FPT Capital", "PAN Farm",
# "SHB Finance", "FLC Land", "PVI AM", "VietinBank Capital", "PVFC Capital", "Bảo Việt Life". Chữ
# phải đứng liền sau (chỉ cách khoảng trắng). "Securities" sau mã / thương hiệu của chính một công
# ty chứng khoán vẫn là công ty đó ("SSI Securities"). Thương hiệu đã có cả cụm trong brand_name thì
# khớp dài nhất trước, không bị luật này: "TTC Land" (SCR), "Cen Land" (CRE), "EVN Finance" (EVF).
SUBSIDIARY_SUFFIX = re.compile(
    r"[ \t\xa0]+((?i:capital|securities|finance|credit|fund|leasing|life|farm|land|asset\s+management)|AMC?)\b")
SUBSIDIARY_SUFFIX_WORDS = {"capital", "securities", "finance", "credit", "fund", "leasing", "life", "farm", "land",
                           "asset", "am", "amc"}


def subsidiary_suffix(symbols, after: str) -> bool:
    """Luật 1.5 cho mã: chữ ngay sau mã là chữ loại hình công ty con / quỹ."""
    m = SUBSIDIARY_SUFFIX.match(after)
    return m is not None and not (m.group(1).lower() == "securities" and set(symbols) <= securities_symbols())


def _inside(start: int, end: int, spans) -> bool:
    return any(a <= start and end <= b for a, b in spans)


def find_symbol_spans(text: str) -> list[tuple[int, int, str, str, str]]:
    """Kênh mã (luật 1.1-1.5) kèm vị trí ký tự: [(đầu, cuối, mã, đoạn văn bản khớp, kiểu)].

    Kiểu: "sàn" / "chứng khoán" (luật 1.3, "HOSE: CEO", "Chứng khoán VFS"), "trơn" (luật 1.2,
    mã đứng một mình), "mơ hồ" (mã trong AMBIGUOUS_SYMBOLS, hoặc AMBIGUOUS_IN_ARTICLE khi bài có
    cụm chữ tương ứng, đứng một mình - extract_symbols_offline chỉ nhận khi bài có mã đó kiểu
    "sàn"/"chứng khoán" hoặc có tên công ty của mã).
    Chưa bỏ mã nằm trong tên - việc gỡ chồng nhau giữa mã và tên làm ở extract_symbols_offline.
    """
    symbols = load_symbols()[0]
    ambiguous = AMBIGUOUS_SYMBOLS | {s for s, pattern in AMBIGUOUS_IN_ARTICLE.items() if pattern.search(text)}
    found = []
    for m in BARE_SYMBOL.finditer(text):
        token = m.group(1)
        if token not in symbols:
            continue
        before = text[max(0, m.start() - CONTEXT_CHARS):m.start()]
        after = text[m.end():m.end() + CONTEXT_CHARS]
        if not_a_symbol(token, before, after) or subsidiary_suffix({token}, after):
            continue
        exchange = EXCHANGE_BEFORE.search(before)
        if exchange:
            found.append((m.start(), m.end(), token, exchange.group(0) + token, "sàn"))
            continue
        securities = SECURITIES_BEFORE.search(before)
        if securities:
            if token in securities_symbols():
                found.append((m.start(), m.end(), token, securities.group(0).strip() + " " + token, "chứng khoán"))
            continue
        found.append((m.start(), m.end(), token, token, "mơ hồ" if token in ambiguous else "trơn"))
    return found


# ===========================================================================
# PHẦN 2 - LUẬT CHO TÊN CÔNG TY VIẾT TRONG BÀI
# ===========================================================================

# --- 2.1 Chuẩn hoá tên (áp dụng cho cả tên trong danh sách lẫn nội dung bài) --------------

# Dấu thanh kiểu cũ/mới ở cuối âm tiết: "thuỷ" = "thủy", "hoà" = "hòa" -> đưa về 1 kiểu
# (có phụ âm cuối như "đoàn", "hoạt" thì chỉ có 1 cách viết, không đổi)
TONE_PLACEMENT = {
    old: new
    for vowel_pair, marked in [("oa", "òóỏõọ"), ("oe", "òóỏõọ"), ("uy", "ùúủũụ")]
    for old, new in zip(
        (vowel_pair[0] + ch for ch in {"oa": "àáảãạ", "oe": "èéẻẽẹ", "uy": "ỳýỷỹỵ"}[vowel_pair]),
        (ch + vowel_pair[1] for ch in marked),
    )
}
TONE_PLACEMENT_RE = re.compile("(?:" + "|".join(TONE_PLACEMENT) + r")(?!\w)")

# Viết tắt trong tên công ty -> viết đầy đủ như tên trong vn_stock_symbols.csv. Chỉ thay khi
# đứng thành 1 chữ riêng ("tmcp", "đtck" không bị đụng tới).
# - Ngành nghề: "CTCP TV-TM-DV Địa ốc Hoàng Quân" = "CTCP Tư vấn - Thương mại - Dịch vụ Địa ốc
#   Hoàng Quân" (HQC).
# - "CTCK Rồng Việt" = "Công ty Chứng khoán Rồng Việt" (VDS).
BUSINESS_ABBREVIATIONS = {
    "tv": "tư vấn",
    "tm": "thương mại",
    "dv": "dịch vụ",
    "sx": "sản xuất",
    "xnk": "xuất nhập khẩu",
    "xk": "xuất khẩu",
    "xd": "xây dựng",
    "vlxd": "vật liệu xây dựng",
    "đt": "đầu tư",
    "pt": "phát triển",
    "kd": "kinh doanh",
    "bđs": "bất động sản",
    "ctck": "cty chứng khoán",
    "cn": "công nghiệp",
    "tb": "thiết bị",
    "tct": "tổng công ty",
    "bh": "bảo hiểm",
    "nh": "ngân hàng",
    "ck": "chứng khoán",
    # Địa danh, tên tập đoàn và chính tả viết khác nhau giữa bài báo và tên trong danh sách:
    # "CTCP Kim khí TP.HCM" = "... Thành phố Hồ Chí Minh", "Than Hà Tu - TKV" = "... - Vinacomin"
    "tp": "thành phố",
    "hcm": "hồ chí minh",
    "tphcm": "thành phố hồ chí minh",
    "vn": "việt nam",
    "tkv": "vinacomin",
    "mĩ": "mỹ",
    "ôtô": "ô tô",
}

# Viết tắt loại hình doanh nghiệp về 1 dạng, rồi bỏ khi so "phần lõi" của tên
LEGAL_ALIASES = [
    (r"tổng công ty cổ phần", "tổng ctcp"),
    (r"công ty cổ phần", "ctcp"),
    (r"(?:công ty|cty) cp", "ctcp"),
    (r"ngân hàng thương mại cổ phần", "ngân hàng tmcp"),
    (r"tổng công ty", "tổng cty"),
    (r"công ty", "cty"),
]
LEGAL_PREFIX = re.compile(r"^(?:(?:tổng ctcp|tổng cty|ctcp|cty|tập đoàn|ngân hàng tmcp|ngân hàng)\s+)+")
LEGAL_SUFFIX = re.compile(r"(?:\s+(?:ctcp|jsc))+$")
CORE_MARKERS = ("tổng", "ngân hàng")


def normalize_name(name: str) -> str:
    s = unicodedata.normalize("NFC", name).lower().replace("&", " và ")
    s = TONE_PLACEMENT_RE.sub(lambda m: TONE_PLACEMENT[m.group(0)], s)
    s = " ".join(BUSINESS_ABBREVIATIONS.get(w, w) for w in re.sub(r"[^\w\s]", " ", s).split())
    for pattern, short in LEGAL_ALIASES:
        s = re.sub(rf"\b{pattern}\b", short, s)
    return s


def _alias_sequences() -> list[tuple[list[tuple[str, ...]], list[str]]]:
    """LEGAL_ALIASES dạng dãy chữ: "(?:công ty|cty) cp" -> [("công","ty","cp"), ("cty","cp")]."""
    sequences = []
    for pattern, short in LEGAL_ALIASES:
        m = re.fullmatch(r"\(\?:([^)]*)\)\s*(.*)", pattern)
        alternatives = [a.split() + m.group(2).split() for a in m.group(1).split("|")] if m else [pattern.split()]
        sequences.append(([tuple(a) for a in alternatives], short.split()))
    return sequences


LEGAL_ALIAS_SEQUENCES = _alias_sequences()
NAME_SPACE = re.compile(r"[ \t\xa0]+")
# Chữ viết hoa đứng sau tên nhưng không làm thành tên công ty khác ("CTCP Gelex Group", "... JSC")
NAME_TAIL_WORDS = {"jsc", "corp", "corporation", "group", "holding", "holdings", "co", "company"}


class WordInfo(NamedTuple):
    """Thông tin chữ gốc của 1 chữ đã chuẩn hoá (name_words)."""
    cap: bool  # chữ gốc viết hoa chữ đầu
    joined: bool  # đứng liền chữ trước: chỉ cách bằng khoảng trắng, không xuống dòng, không dấu câu
    code: bool  # chữ gốc là mã CK
    inner: bool  # chữ thứ 2 trở đi của 1 chữ gốc được viết ra nhiều chữ ("TPHCM", "CTCP")
    paren: bool = False  # có dấu "(" giữa chữ trước và chữ này
    glued: bool = False  # dính chữ trước qua dấu câu, không có khoảng trắng: "5.05", "14.6"
    start: int = -1  # vị trí ký tự của chữ gốc trong bài (đã NFC) - để ghép với kênh mã (PHẦN 3)
    end: int = -1
    newline: bool = False  # giữa chữ trước và chữ này có xuống dòng (sang câu / phần khác của bài)

    @property
    def continues_name(self) -> bool:
        """Chữ viết hoa nối liền chữ trước, không phải mã CK: vẫn thuộc cùng một tên riêng."""
        return self.cap and self.joined and not self.code and not self.inner


def name_words(text: str) -> tuple[list[str], list[WordInfo]]:
    """(các chữ của bài sau chuẩn hoá - giống normalize_name(text).split(), WordInfo từng chữ).

    WordInfo.start / end là vị trí ký tự của chữ gốc trong unicodedata.normalize("NFC", text). "&" là
    chữ "và" (như normalize_name), "A&B" vẫn tính là liền nhau.
    """
    s = unicodedata.normalize("NFC", text)
    codes = load_symbols()[0]
    words, info, prev_end, prev_raw = [], [], None, ""
    for m in re.finditer(r"\w+|&", s):
        raw = m.group(0)
        gap = s[prev_end:m.start()] if prev_end is not None else ""
        joined = prev_end is not None and (NAME_SPACE.fullmatch(gap) is not None
                                          or (gap == "" and "&" in (raw, prev_raw)))
        glued = prev_end is not None and gap != "" and not any(ch.isspace() for ch in gap)
        newline = "\n" in gap
        prev_end, prev_raw = m.end(), raw
        low = "và" if raw == "&" else TONE_PLACEMENT_RE.sub(lambda t: TONE_PLACEMENT[t.group(0)], raw.lower())
        for k, word in enumerate(BUSINESS_ABBREVIATIONS.get(low, low).split()):
            words.append(word)
            info.append(WordInfo(raw[0].isupper(), joined or k > 0, raw in codes, k > 0, "(" in gap and k == 0,
                                 glued and k == 0, m.start(), m.end(), newline and k == 0))
    for alternatives, short in LEGAL_ALIAS_SEQUENCES:  # như re.sub từng mẫu, trái sang phải
        out_words, out_info, i = [], [], 0
        while i < len(words):
            alt = next((a for a in alternatives if tuple(words[i:i + len(a)]) == a), None)
            if alt:
                head = info[i]._replace(end=info[i + len(alt) - 1].end)  # chữ gộp: từ chữ đầu tới chữ cuối
                out_words += short
                out_info += [head] + [head._replace(joined=True, inner=True, paren=False, newline=False)] * (len(short) - 1)
                i += len(alt)
            else:
                out_words.append(words[i])
                out_info.append(info[i])
                i += 1
        words, info = out_words, out_info
    return words, info


EXCHANGE_WORDS = {"hose", "hsx", "hnx", "upcom"}


def tagged_code(words: list[str], info: list[WordInfo], end: int) -> str | None:
    """Mã CK kèm tên sàn trong ngoặc ngay sau tên kết thúc ở vị trí end: "CTCP X (HNX: ABC)" -> "ABC".

    Ngoặc không có tên sàn thường là tên viết tắt, có thể trùng mã khác: "Công ty Chứng khoán
    BIDV (BSC)" là BSI, "Tập đoàn Công nghiệp Cao su Việt Nam (VRG)" là GVR - không tính.
    """
    if end + 1 >= len(words) or not info[end].paren or words[end] not in EXCHANGE_WORDS:
        return None
    k = end + 1
    if info[k].code and re.fullmatch(r"[a-z0-9]{3}", words[k]):
        return words[k].upper()
    return None


def name_core(normalized: str) -> str:
    """Tên bỏ loại hình doanh nghiệp: 'ctcp tập đoàn hòa phát' -> 'hòa phát'.

    Giữ chữ "tổng" / "ngân hàng": "Tổng CTCP Đầu tư Phát triển Xây dựng" (DIG) khác
    "CTCP Đầu tư và Phát triển Xây dựng" (ING); "Ngân hàng TMCP Hàng Hải" (MSB) khác
    "Tổng Công ty Hàng hải" (MVN).
    """
    prefix = LEGAL_PREFIX.match(normalized)
    prefix = prefix.group(0) if prefix else ""
    core = LEGAL_SUFFIX.sub("", normalized[len(prefix):]).strip()
    marker = next((m for m in CORE_MARKERS if m in prefix), None)
    return f"{marker} {core}" if marker else core


# --- 2.2 Các dạng tên được nhận ----------------------------------------------------------
# Tên đầy đủ; lõi tên có loại hình đứng trước ("CTCP/Cty/Tập đoàn" + lõi); tên phụ; thương
# hiệu 1 chữ (luật dưới); tên ngắn của công ty chứng khoán (luật dưới).

BRAND_CORE = re.compile(r"^[a-z][a-z0-9]{4,}$")  # 1 chữ không dấu, >= 5 ký tự: idico, viglacera...
# Thương hiệu 1 chữ trùng chữ thông dụng / tên khác: "trang" (TFC), "green" (GPC),
# "sunshine" (KSF, lẫn Sunshine Homes), "mirae" (KMR, lẫn Chứng khoán Mirae Asset),
# "hanel" (HNE, lẫn Hanel Xốp Nhựa HNP và các công ty khác trong nhóm Hanel),
# "alphanam" (ALP, lẫn Alphanam E&C, Alphanam Cơ điện)
BRAND_STOPWORDS = {"trang", "green", "sunshine", "mirae", "hanel", "alphanam"}

# Tên ngắn của công ty chứng khoán: "Chứng khoán Nhất Việt" = CTCP Chứng khoán Nhất Việt (VFS),
# không cần "CTCP"/"Cty" đứng trước. Không nhận khi chữ ngay trước thuộc cơ quan/thị trường:
# "Sở Giao dịch Chứng khoán TP.HCM" không phải Chứng khoán TP.HCM (HCM), "Trung tâm Lưu ký
# Chứng khoán", "Ủy ban Chứng khoán", "thị trường chứng khoán", "sàn chứng khoán", "quỹ đầu tư
# chứng khoán".
SECURITIES_SHORT_NAME_BLOCKED_AFTER = {"dịch", "ký", "ban", "trường", "sàn", "tư"}

# Tên thương hiệu (cột brand_name của vn_stock_symbols.csv, nhiều tên cách nhau " | "): tên báo
# hay dùng thay cho tên pháp lý - "Techcombank" (TCB), "Thế giới Di động" (MWG), "Sabeco" (SAB).
# Gồm danh sách tuyển tay và tên thương hiệu tra trên web cho từng mã, đã đo trên kho tin: bỏ
# tên khớp từ 5 bài trở lên mà dưới 50% số bài đó có ghi mã của công ty. Không đưa vào:
# - tên tập đoàn có nhiều công ty con niêm yết mang cùng tên: Petrolimex, Vinaconex,
#   Viglacera, Vinatex ("Viglacera Tiên Sơn" là VIT, không phải VGC);
# - thương hiệu công ty chứng khoán (HSC, VCSC, FPTS, VNDirect...): trong bài thường là
#   nguồn phân tích ("Theo HSC, ...") chứ không phải công ty được nói tới;
# - tên trùng địa danh / chữ thường: Hoa Sen, Kinh Bắc, Bình Minh, Hùng Vương, Sao Mai; tên
#   tra trên web đúng 2 chữ tiếng Việt có dấu (hay trùng tên đường, tên người: Thái Hòa).
# Thương hiệu ngay sau "chứng khoán"/"bảo hiểm" là công ty con, không phải công ty mẹ:
# "Chứng khoán BIDV" (BSI), "Bảo hiểm BIDV" (BIC) không phải BID - trừ khi chính công ty của
# thương hiệu cùng ngành đó ("Bảo hiểm PJICO" vẫn là PGI). Chữ đứng trước -> ngành.
BRAND_BLOCKED_AFTER = {"khoán": "chứng khoán", "hiểm": "bảo hiểm"}

# Tên công ty con / quỹ chứa trọn tên pháp lý của ngân hàng mẹ: "Công ty Tài chính TNHH MTV Ngân
# hàng Việt Nam Thịnh Vượng" (FE Credit), "Công ty TNHH MTV Quản lý Quỹ Ngân hàng TMCP Công Thương
# Việt Nam" (VietinBank Capital), "Công ty TNHH Chứng khoán Ngân hàng TMCP Ngoại thương Việt Nam"
# (VCBS) không phải ngân hàng. Tên ngân hàng đứng liền sau các chữ này thì không khớp.
BANK_SUBSIDIARY_BEFORE = {"mtv", "viên", "qũy", "quỹ", "khoán", "hiểm", "chính"}

# Tên công ty con / đơn vị thành viên mang thương hiệu công ty mẹ mà luật chung không nhận ra
# (data_news/subsidiary_names.csv, cột ten): khớp như tên công ty để chiếm chỗ, nhưng không ra mã -
# "Nội thất Hòa Phát" không phải HPG, "CTCP Nguyên liệu Viglacera" không phải VGC.
SUBSIDIARY_NAMES_PATH = SYMBOLS_PATH.parent / "subsidiary_names.csv"


@lru_cache(maxsize=1)
def _subsidiary_raw_names() -> tuple[str, ...]:
    if not SUBSIDIARY_NAMES_PATH.exists():
        return ()
    raw = pd.read_csv(SUBSIDIARY_NAMES_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return tuple(name.strip() for name in raw["ten"] if name.strip())


@lru_cache(maxsize=1)
def load_subsidiary_names() -> frozenset:
    """Dãy chữ (đã chuẩn hoá) của các tên công ty con trong subsidiary_names.csv."""
    return frozenset(tuple(normalize_name(name).split()) for name in _subsidiary_raw_names())


# Tên công ty con mở đầu bằng chữ chung ("Đầu tư FPT", "Kinh doanh F88", "Chứng khoán ACB") chỉ chiếm chỗ khi
# được viết như tên riêng: chữ đầu viết hoa, hoặc đứng ngay sau chữ loại hình ("công ty chứng khoán ACB"). Viết
# thường giữa câu là câu văn nói về công ty mẹ: "kết quả kinh doanh F88", "khối ngoại đầu tư FPT", "mã chứng
# khoán ACB". Tên mở đầu bằng chữ riêng ("tháp BIDV", "Gemadept Vũng Tàu") thì không xét chữ hoa.
SUBSIDIARY_LEGAL_BEFORE = {"ty", "cty", "ctcp", "cp", "tnhh", "mtv", "phần", "viên", "hạn"}


def _subsidiary_written_as_name(first_word: str, cap: bool, previous: str) -> bool:
    return cap or previous in SUBSIDIARY_LEGAL_BEFORE or first_word not in short_name_index()[2]


def _tone_lower(text: str) -> str:
    """Chữ thường + 1 kiểu dấu thanh ("hoà" = "hòa"); giữ nguyên độ dài để dùng lại vị trí."""
    return TONE_PLACEMENT_RE.sub(lambda m: TONE_PLACEMENT[m.group(0)], text.lower())


def _names_regex(names: list[list[str]]) -> re.Pattern | None:
    parts = sorted({r"[\s\-–]+".join(map(re.escape, words)) for words in names if words}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)") if parts else None


@lru_cache(maxsize=1)
def subsidiary_regex() -> re.Pattern | None:
    """Mẫu tìm tên công ty con (subsidiary_names.csv) trong bài đã qua _tone_lower: các chữ của tên
    cách nhau bằng khoảng trắng / gạch nối ("Masan Nutri-Science")."""
    return _names_regex([re.findall(r"\w+", _tone_lower(unicodedata.normalize("NFC", n)))
                         for n in _subsidiary_raw_names()])


# Luật 1.6 - Mã nằm trong tên của 1 công ty niêm yết khác: "DHC Suối Đôi" là DSD (không phải DHC),
# "BCG Energy" là BGE (không phải BCG), "Viễn thông FPT" / "Bán lẻ Kỹ thuật số FPT" / "Chứng khoán
# FPT" là FOX / FRT / FTS (không phải FPT), "TTC Land" là SCR. Tên lấy từ tên chính thức (bỏ loại
# hình "Công ty Cổ phần"...) và thương hiệu trong vn_stock_symbols.csv, có >= 2 chữ và có 1 chữ viết
# hoa là mã của công ty khác. Mã trong cụm tên đó không đếm; công ty của tên vẫn khớp qua bước tên.
LEGAL_FORM_PREFIX = re.compile(r"(?i)^(?:tổng\s+)?(?:công\s+ty|ctcp|cty)(?:\s+(?:cổ\s+phần|cp|tnhh))*\s+")


@lru_cache(maxsize=1)
def other_symbol_names_regex() -> re.Pattern | None:
    raw = pd.read_csv(SYMBOLS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    codes = set(raw["symbol"])
    names = []
    for symbol, organ, brands in zip(raw["symbol"], raw["organ_name"], raw["brand_name"]):
        own = {symbol, *COMPANY_GROUP_OF.get(symbol, ())}
        for name in organ.split("|") + brands.split("|"):
            name = LEGAL_FORM_PREFIX.sub("", unicodedata.normalize("NFC", name.strip()))
            tokens = re.findall(r"\w+", name)
            if len(tokens) >= 2 and any(t in codes and t not in own for t in tokens):
                names.append(re.findall(r"\w+", _tone_lower(name)))
    return _names_regex(names)


def blocked_spans(text: str) -> list[tuple[int, int]]:
    """Khoảng ký tự của các cụm tên mà mã nằm trong đó không phải công ty được nói tới: tên công ty
    con (subsidiary_names.csv: "FLC Travel", "TTP Phú Yên") và tên công ty niêm yết chứa mã công ty
    khác (luật 1.6: "Viễn thông FPT" khi bài không viết "CTCP" trước). Mã nằm trong các khoảng này
    không được đếm (extract_symbols_offline). Tên công ty con mở đầu bằng chữ chung mà viết thường giữa
    câu thì không chặn (_subsidiary_written_as_name)."""
    low = _tone_lower(text)
    if len(low) != len(text):
        return []
    spans = []
    if (pattern := subsidiary_regex()) is not None:
        for m in pattern.finditer(low):
            first = re.match(r"\w+", low[m.start():]).group(0)
            before = re.findall(r"\w+", low[max(0, m.start() - 25):m.start()])
            if _subsidiary_written_as_name(first, text[m.start()].isupper(), before[-1] if before else ""):
                spans.append(m.span())
    if (pattern := other_symbol_names_regex()) is not None:
        spans += [m.span() for m in pattern.finditer(low)]
    return spans


@lru_cache(maxsize=1)
def load_brands() -> dict[tuple[str, ...], tuple[str, ...]]:
    """Dãy chữ (đã chuẩn hoá như tên công ty) của thương hiệu -> các mã mang thương hiệu đó
    (nhiều mã khi 1 công ty có 2 mã)."""
    raw = pd.read_csv(SYMBOLS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    brands = raw.assign(brand_name=raw["brand_name"].str.split("|")).explode("brand_name")
    brands = brands[brands["brand_name"].str.strip() != ""]
    symbols: dict[tuple[str, ...], set[str]] = {}
    for symbol, brand in zip(brands["symbol"], brands["brand_name"]):
        symbols.setdefault(tuple(normalize_name(brand).split()), set()).add(symbol)
    return {words: tuple(sorted(s)) for words, s in symbols.items()}


@lru_cache(maxsize=1)
def name_patterns() -> tuple[dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]], frozenset]:
    """(chữ đầu -> [(dãy chữ cần khớp, các mã)], tập dãy chữ là tên ngắn công ty chứng khoán).

    Dãy dài xếp trước để ưu tiên khớp dài nhất.
    """
    _, by_full, by_core, by_alias = load_symbols()
    patterns: dict[tuple[str, ...], tuple[str, ...]] = {}
    for name, symbol in by_full.items():
        patterns[tuple(name.split())] = symbol
    for core, symbol in by_core.items():
        if core.startswith("tổng "):
            forms = [f"tổng ctcp {core[5:]}", f"tổng cty {core[5:]}"]
        elif core.startswith("ngân hàng "):
            forms = [core, f"ngân hàng tmcp {core[10:]}"]
        else:
            forms = [f"ctcp {core}", f"cty {core}", f"tập đoàn {core}"]
        for form in forms:
            patterns.setdefault(tuple(form.split()), symbol)
    for alias, symbol in by_alias.items():
        for form in (f"ctcp {alias}", f"cty {alias}", f"tập đoàn {alias}"):
            patterns.setdefault(tuple(form.split()), symbol)
    # Thương hiệu 1 chữ chỉ lấy từ tên hiện tại: tên cũ 1 chữ có thể đã thành thương hiệu của
    # công ty khác ("CTCP Vincom" là VIC trước 2013, nay "Vincom" là TTTM của Vincom Retail - VRE)
    raw = pd.read_csv(SYMBOLS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    current = {name_core(normalize_name(n)) for n in raw["organ_name"].str.split("|").explode()}
    current |= {c[len("tổng "):] for c in current if c.startswith("tổng ")}  # "Tổng công ty IDICO" -> idico
    for core, symbol in {**by_core, **by_alias}.items():
        if BRAND_CORE.match(core) and core not in BRAND_STOPWORDS and core in current:
            patterns.setdefault((core,), symbol)
    securities_short = set()
    for core, symbol in by_core.items():
        words = tuple(core.split())
        if words[:2] == ("chứng", "khoán") and len(words) > 2 and words not in patterns:
            patterns[words] = symbol
            securities_short.add(words)
    for words, symbol in load_brands().items():
        patterns.setdefault(words, symbol)
    for words in load_subsidiary_names():
        patterns[words] = ()

    by_first: dict[str, list] = {}
    for words, symbol in sorted(patterns.items(), key=lambda p: -len(p[0])):
        by_first.setdefault(words[0], []).append((words, symbol))
    return by_first, frozenset(securities_short)


def _match_name_spans(words: list[str], info: list[WordInfo]) -> tuple[list, list, list[bool]]:
    """Tên công ty (theo vn_stock_symbols.csv) xuất hiện trong bài, kèm chỉ số chữ: ([(các mã, tên đã khớp,
    chữ đầu, chữ cuối + 1)], [(chữ đầu, chữ cuối + 1) của tên công ty con - subsidiary_names.csv, không ra
    mã], chữ nào đã thuộc 1 tên).

    Thường mỗi tên 1 mã; tên dùng chung cho nhiều mã (load_symbols) trả về đủ các mã đó.
    Khớp dài nhất tại mỗi vị trí; bỏ khi tên còn tiếp tục, vì đó là tên dài hơn không có trong
    file: chữ ngay sau là số đứng liền tên ("CTCP Sông Đà 25" không được tính là "CTCP Sông Đà"),
    hoặc số dính liền số cuối tên qua dấu chấm ("Sông Đà 5.05" không phải Sông Đà 5, "Licogi
    14.6" không phải Licogi 14); số ở dòng sau hoặc sau dấu câu + khoảng trắng thì không - tiêu đề
    "...rút khỏi Sabeco" + sapo "1 phút..." vẫn là SAB; hoặc là chữ
    viết hoa nối liền tên (name_words) - "CTCP Thủy sản Cửu Long An Giang" (ACL) không phải
    "CTCP Thủy sản Cửu Long" (CLP), "CTCP Viglacera Đông Anh" (DAC) không phải Viglacera (VGC).
    Không áp dụng cho thương hiệu ("Techcombank Hà Nội" vẫn là TCB) và chữ đuôi trong
    NAME_TAIL_WORDS ("CTCP X Group"); không
    khớp tên công ty thường ngay sau chữ "tổng" ("Tổng CTCP Đầu tư và Phát triển Xây
    dựng" không phải ING); tên ngắn công ty chứng khoán không khớp sau các chữ trong
    SECURITIES_SHORT_NAME_BLOCKED_AFTER; thương hiệu không khớp sau các chữ trong
    BRAND_BLOCKED_AFTER; tên ngay sau có mã trong ngoặc của công ty khác thì bỏ, bài đã ghi rõ
    công ty nào ("CTCP Chứng khoán Sài Gòn (HNX: SHS)" không phải SSI). Cụm tên không khớp chính xác tên nào thì
    extract_symbols_offline thử tên rút gọn (find_short_name_spans), tên đã khớp ghi "rút gọn: ...".

    Tên không được vắt qua dòng (tiêu đề / sapo / nội dung nối nhau bằng xuống dòng): cụm chữ khớp
    mẫu mà có chữ ở dòng khác thì thử mẫu ngắn hơn.
    """
    by_first, securities_short = name_patterns()
    brands = load_brands()
    found, blocked, covered, i = [], [], [False] * len(words), 0
    while i < len(words):
        previous = words[i - 1] if i > 0 else ""
        for pattern, symbols in by_first.get(words[i], ()):
            end = i + len(pattern)
            if previous == "tổng" and pattern[0] != "tổng":
                continue
            if not symbols and not _subsidiary_written_as_name(words[i], info[i].cap, previous):
                continue  # tên công ty con mở đầu bằng chữ chung viết thường giữa câu: câu văn, không phải tên
            if pattern in securities_short and previous in SECURITIES_SHORT_NAME_BLOCKED_AFTER:
                continue
            if (pattern in brands and previous in BRAND_BLOCKED_AFTER
                    and not set(symbols) <= sector_symbols(BRAND_BLOCKED_AFTER[previous])):
                continue
            if pattern[0] == "ngân" and previous in BANK_SUBSIDIARY_BEFORE and info[i].joined:
                if tuple(words[i:end]) == pattern:  # tên công ty con của ngân hàng: chiếm chỗ, không ra mã
                    blocked.append((i, end))
                    covered[i:end] = [True] * (end - i)
                    i = end - 1
                    break
                continue
            if tuple(words[i:end]) == pattern:
                if any(info[k].newline for k in range(i + 1, end)):
                    continue
                longer = end < len(words) and (
                    (words[end].isdigit() and (info[end].joined or (info[end].glued and words[end - 1].isdigit())))
                    or (info[end].continues_name and pattern not in brands and words[end] not in NAME_TAIL_WORDS)
                    or (pattern in brands and info[end].joined and words[end] in SUBSIDIARY_SUFFIX_WORDS
                        and not (words[end] == "securities" and set(symbols) <= securities_symbols())))
                tag = tagged_code(words, info, end)
                if not longer and (tag is None or tag in symbols):
                    if symbols:
                        found.append((symbols, " ".join(pattern), i, end))
                    else:  # tên công ty con (subsidiary_names.csv): chỉ chiếm chỗ, không ra mã
                        blocked.append((i, end))
                    covered[i:end] = [True] * (end - i)
                i = end - 1
                break
        i += 1
    return found, blocked, covered


# --- 2.3 Tên rút gọn ----------------------------------------------------------------------
# Báo hay bỏ bớt chữ của tên chính thức: "CTCP Thủy sản Cửu Long An Giang" = CTCP Xuất nhập khẩu
# Thủy sản Cửu Long An Giang (ACL), "CTCP Than Hà Tu" = CTCP Than Hà Tu - Vinacomin (THT). Thay vì
# thêm từng cách viết vào danh sách, cắt cụm tên trong bài (chữ loại hình + các chữ viết hoa liền
# nhau, chữ thường chỉ được kẹp giữa 2 chữ viết hoa) rồi nhận khi cụm là tên chính thức bỏ bớt
# chữ, giữ đúng thứ tự, của đúng 1 công ty. Cụm phải >= SHORT_NAME_MIN_WORDS chữ và có chữ riêng
# (không thuộc chữ chung - có trong > SHORT_NAME_COMMON_RATE số tên công ty). Chữ được bỏ theo
# vị trí, đúng cách báo rút gọn tên:
# - đầu tên: chữ chung về ngành nghề ("Xuất nhập khẩu Thủy sản Cửu Long An Giang");
# - cuối tên: đuôi tập đoàn / quốc gia SHORT_NAME_TAIL_WORDS ("Than Hà Tu - Vinacomin");
# - giữa tên: tên tập đoàn SHORT_NAME_GROUP_WORDS ("Xi măng Vicem Hoàng Mai").
# Bỏ chữ khác ở cuối là tên bị cắt cụt ("Đại lý Hàng" của "Đại lý Hàng hải"), bỏ số là công ty
# khác (Nhơn Trạch 2). Cụm nằm trong tên của >= 2 công ty (bỏ chữ kiểu gì) thì không đoán ("Á
# Châu", "Hàng không Việt Nam"). Không nhận cụm có TNHH/MTV (không phải CTCP).
NAME_MARKERS = [("tổng", "ctcp"), ("tổng", "cty"), ("ngân", "hàng", "tmcp"), ("ngân", "hàng"), ("ctcp",),
                ("cty",), ("tập", "đoàn")]
SHORT_NAME_MIN_WORDS = 2
SHORT_NAME_COMMON_RATE = 0.005
SHORT_NAME_GROUP_WORDS = {"vinacomin", "vicem", "vnsteel", "petrolimex"}
SHORT_NAME_TAIL_WORDS = SHORT_NAME_GROUP_WORDS | {"việt", "nam"}


@lru_cache(maxsize=1)
def short_name_index() -> tuple[list[tuple[tuple[str, ...], tuple[str, ...]]], dict[str, list[int]], frozenset]:
    """([(dãy chữ lõi tên, các mã)], chữ -> vị trí các lõi có chữ đó, tập chữ chung)."""
    sym = read_symbol_names()
    entries: dict[tuple[str, ...], set] = {}
    for symbol, name in zip(sym["symbol"], sym["organ_name"]):
        core = name_core(normalize_name(name)).split()
        while core and core[0] in {"tổng", "ngân", "hàng", "tmcp", "tập", "đoàn"}:  # chữ loại hình đầu lõi
            core = core[1:]
        if core:
            entries.setdefault(tuple(core), set()).add(COMPANY_GROUP_OF.get(symbol, (symbol,)))
    entries_list = [(core, groups) for core, groups in entries.items()]
    df = Counter(w for core, _ in entries_list for w in set(core))
    common = frozenset(w for w, n in df.items() if n > SHORT_NAME_COMMON_RATE * len(entries_list))
    by_word: dict[str, list[int]] = {}
    for k, (core, _) in enumerate(entries_list):
        for w in set(core):
            by_word.setdefault(w, []).append(k)
    return [(core, tuple(sorted(groups))) for core, groups in entries_list], by_word, common


def find_short_name_spans(words: list[str], info: list[WordInfo], covered: list[bool]) -> list:
    """Tên rút gọn trong các cụm tên chưa khớp chính xác (xem 2.3), kèm chỉ số chữ (từ chữ loại hình đầu
    cụm): [(các mã, "rút gọn: <cụm>", đầu, cuối + 1)]."""
    entries, by_word, common = short_name_index()
    found, i, n = [], 0, len(words)
    while i < n:
        marker = next((m for m in NAME_MARKERS if tuple(words[i:i + len(m)]) == m), None)
        if not marker or covered[i]:
            i += 1
            continue
        start = end = i + len(marker)
        while end < n and not covered[end] and not info[end].code and (end == start or info[end].joined):
            if any(tuple(words[end:end + len(m)]) == m for m in NAME_MARKERS):
                break
            if info[end].inner or info[end].cap or words[end].isdigit():
                end += 1
            elif end > start and end + 1 < n and info[end + 1].joined and info[end + 1].cap and not info[end + 1].code:
                end += 1  # chữ thường kẹp giữa tên: "Thủy sản Cửu Long"
            else:
                break
        span = words[start:end]
        # Cụm dừng trước 1 tên khác đã khớp mà vẫn viết liền ("CTCP Giám định Vinacontrol" dừng
        # trước thương hiệu Vinacontrol) thì không phải tên rút gọn
        continued = end < n and info[end].continues_name and words[end] not in NAME_TAIL_WORDS
        tag = tagged_code(words, info, end)
        if (end > start and info[start].cap and len(span) >= SHORT_NAME_MIN_WORDS
                and not continued and not {"tnhh", "mtv"} & set(span)
                and not any(info[k].newline for k in range(i + 1, end))):
            distinct = [w for w in span if w not in common and not w.isdigit()]
            if distinct:
                rare = min(distinct, key=lambda w: len(by_word.get(w, ())))
                containing = [k for k in by_word.get(rare, ()) if _dropped_words(span, entries[k][0]) is not None]
                groups = {g for k in containing for g in entries[k][1]}
                if (len(groups) == 1 and (tag is None or tag in next(iter(groups)))
                        and any(_short_name_ok(span, entries[k][0], common) for k in containing)):
                    found.append((next(iter(groups)), "rút gọn: " + " ".join(span), i, end))
        i = max(end, i + 1)
    return found


def _dropped_words(span: list[str], core: tuple[str, ...]) -> tuple[list[str], list[str], list[str]] | None:
    """Chữ của core bị bỏ để còn span (giữ thứ tự): (đầu, giữa, cuối); None nếu span không nằm trong core."""
    positions, j = [], 0
    for k, word in enumerate(core):
        if j < len(span) and word == span[j]:
            positions.append(k)
            j += 1
    if j < len(span):
        return None
    first, last = positions[0], positions[-1]
    middle = [core[k] for k in range(first, last + 1) if k not in positions]
    return list(core[:first]), middle, list(core[last + 1:])


def _short_name_ok(span: list[str], core: tuple[str, ...], common: frozenset) -> bool:
    """span là tên rút gọn hợp lệ của core: chữ bị bỏ đúng vị trí, đúng loại (xem 2.3)."""
    head, middle, tail = _dropped_words(span, core)
    return (bool(head or middle or tail)
            and all(w in common and not w.isdigit() for w in head)
            and all(w in SHORT_NAME_GROUP_WORDS for w in middle)
            and all(w in SHORT_NAME_TAIL_WORDS for w in tail))


# --- 2.4 Tên thường gọi -------------------------------------------------------------------
# Cột popular_names: tên báo hay dùng cho công ty, dò trên kho tin ở chỗ báo tự gắn tên với mã
# ("Hoa Sen (HSG)", "(Bianfishco - BAF)", "Ngân hàng Nam Á (NamABank)"), gặp >= 5 lần với cùng 1
# mã - bước 2 (tên thường gọi) của Tetlock et al. (2008). Nhiều tên trùng địa danh / chữ thường
# ("hoa sen", "tài nguyên", "quân đội") nên tên thường gọi không tự ra mã: chỉ thêm vào vị trí và
# số lần nhắc của công ty bài đã có qua mã / tên công ty / thương hiệu ("Hoa Sen làm gì..." ở
# tiêu đề, HSG trong thân bài -> HSG ở tiêu đề). Không tính chỗ đã nằm trong 1 tên công ty đã khớp
# ("Tập đoàn Hoa Sen") và tên vắt qua dấu câu. Không có tên thường gọi cho: công ty chứng khoán
# (như thương hiệu - "Theo VNDirect, ..." là nguồn phân tích), tên công ty con gắn cho công ty mẹ
# (VCBS, VietinBank Capital), tên trùng mã của công ty khác ("cii"), tên của công ty từng giữ mã
# trước khi mã được cấp lại ("vincommerce" ở VCM).

@lru_cache(maxsize=1)
def load_popular_names() -> dict[str, list[tuple[str, ...]]]:
    """Mã -> [dãy chữ (đã chuẩn hoá) của các tên thường gọi], tên dài trước."""
    raw = pd.read_csv(SYMBOLS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    names: dict[str, list[tuple[str, ...]]] = {}
    for symbol, cell in zip(raw["symbol"], raw["popular_names"]):
        for name in cell.split("|"):
            words = tuple(normalize_name(name).split())
            if words and symbol.lower() not in words:  # "vinatex vgt": mã đã được đếm riêng
                names.setdefault(symbol, []).append(words)
    return {symbol: sorted(seqs, key=len, reverse=True) for symbol, seqs in names.items()}


def popular_name_spans(words: list[str], info: list[WordInfo], used: list[bool], symbols) -> list[tuple[str, int, int]]:
    """Các lần tên thường gọi (2.4) của các mã trong symbols xuất hiện ở chữ chưa thuộc tên nào (used):
    [(mã, chữ đầu, chữ cuối + 1)]. Chữ của tên phải liền nhau (không qua dấu câu, xuống dòng); used được
    đánh dấu thêm các chữ vừa khớp."""
    popular = load_popular_names()
    wanted = sorted(((seq, symbol) for symbol in symbols for seq in popular.get(symbol, ())),
                    key=lambda p: -len(p[0]))
    found = []
    for seq, symbol in wanted:
        n = len(seq)
        for i in range(len(words) - n + 1):
            if (tuple(words[i:i + n]) == seq and not any(used[i:i + n])
                    and all(info[k].joined for k in range(i + 1, i + n))):
                found.append((symbol, i, i + n))
                used[i:i + n] = [True] * n
    return found


# ===========================================================================
# PHẦN 3 - GHÉP 2 KÊNH MÃ VÀ TÊN THEO VỊ TRÍ THÀNH KẾT QUẢ CỦA 1 BÀI
# ===========================================================================
# Bài được đọc 1 lần; mỗi lần khớp mã (PHẦN 1), tên (PHẦN 2) hay tên thường gọi (2.4) là 1 đoạn có
# vị trí ký tự. Kết quả ghép theo vị trí, không cộng 2 danh sách:
# 1. Gỡ chồng nhau: đoạn mã nằm trong 1 đoạn tên thì thuộc về tên đó - tên công ty khác thì bỏ mã
#    ("CTCP Viễn thông FPT" là FOX, không đếm FPT), tên của chính công ty đó thì cùng 1 lần nhắc
#    ("Tập đoàn FLC"); đoạn mã nằm trong tên công ty con / tên chứa mã công ty khác (blocked_spans)
#    thì bỏ.
# 2. Đếm lần nhắc theo cụm: các đoạn của cùng 1 mã đứng liền nhau, ở giữa chỉ có ngoặc / dấu phẩy /
#    gạch nối / tên sàn (ADJACENT_GAP), là 1 lần nhắc: "CTCP Nhiệt điện Bà Rịa (HOSE: BTP)",
#    "Vinamilk (VNM)", "CTCP Sữa Việt Nam (Vinamilk, HOSE: VNM)".
# 3. Vị trí của mã = phần (tiêu đề / sapo / nội dung) chứa lần nhắc đầu tiên.
# Luật nhận diện của PHẦN 1, PHẦN 2 và luật ngày giữ nguyên.

SHARED_NAME_EXCLUDED = "loại: tên dùng chung nhiều mã, bài không ghi mã"
WORD_RE = re.compile(r"\w+")  # 1 chữ khi đếm first_word ("HOSE: HPG" là 2 chữ, "5.05" là 2 chữ)
_WS = r"[ \t\xa0]*"  # khoảng trắng trên cùng 1 dòng
ADJACENT_GAP = re.compile(
    rf"^{_WS}(?:[(,\-–]{_WS})?(?:(?i:hose|hsx|hnx|upcom|otc|mã ck|mã chứng khoán|mã cổ phiếu|mã){_WS}:?{_WS})?$")


def extract_symbols_offline(title, description, content, publication_date=None, with_spans=False) -> list[dict]:
    """Mã chứng khoán của các công ty được nhắc trong bài (title + sapo + content).

    Kiểm tra cả mã viết trực tiếp trong bài (PHẦN 1) lẫn tên công ty (PHẦN 2), ghép theo vị trí
    (xem đầu PHẦN 3); với mỗi công ty, ưu tiên mã: bài có ghi mã thì ghi nhận theo mã ("mã CK"),
    chỉ nhắc tên thì lấy mã qua tên ("tên công ty"). Mã mơ hồ đứng trơn chỉ được nhận khi bài cũng
    có mã đó kèm tên sàn, có mã đó ngay sau chữ "Chứng khoán", hoặc có tên công ty của mã. Trả về
    [{"symbol", "matched_by", "evidence", "position", "mentions", "body_mentions", "first_word"}], mỗi mã 1 lần:
    matched_by "mã CK" / "tên công ty" / "tên rút gọn" / "thương hiệu" / "cùng công ty"; position là chỗ
    đầu tiên mã/tên xuất hiện ("tiêu đề", "sapo" = description, "nội dung"); mentions là số
    lần công ty được nhắc trong cả bài (tên + mã trong ngoặc liền sau là 1 lần) - để bước lọc equity
    news biết công ty là chủ thể của bài hay chỉ được nhắc qua. Vị trí và số lần nhắc tính cả tên
    thường gọi (2.4) của công ty đã có trong bài. body_mentions là số lần nhắc riêng trong phần nội dung
    (không tính tiêu đề, sapo). first_word là số chữ đứng trước lần nhắc đầu tiên,
    đếm từ chữ đầu tiêu đề (0 = mở đầu tiêu đề), để áp luật "tên trong 25 chữ đầu" của Tetlock.
    with_spans=True: mỗi mã thêm "spans" = [(phần, đầu, cuối)] - vị trí ký tự (trong phần đó, đã
    NFC) của từng đoạn khớp, để tô sáng trên web hay cắt đoạn theo công ty (cách 2).

    Tên dùng chung cho nhiều công ty ("CTCP Nam Việt" = ANV và NAV) không tự ra mã: bài có
    ghi một trong các mã đó thì đã khớp qua mã; bài nhắc tên mà không ghi mã nào trong số đó
    thì chỉ bỏ tên đó, các mã khác của bài vẫn giữ ("VHC ... so với CTCP Nam Việt" -> VHC).
    Chỉ khi bài không còn mã nào thì loại cả bài - trả về đúng 1 dòng {"symbol": "",
    "matched_by": SHARED_NAME_EXCLUDED, "evidence": "ctcp nam việt (ANV/NAV)"} để
    bước 1 của extract_firm.ipynb in ra.

    Nhóm cùng công ty trong SAME_COMPANY_SYMBOLS (SIC = ANI): khớp ra 1 mã thì thêm các mã
    còn lại của nhóm, matched_by "cùng công ty".

    publication_date: ngày đăng bài, để áp hiệu lực theo ngày của mã / tên (luật ngày trong name_history.csv);
    không có thì không áp.
    """
    date = None if publication_date is None or pd.isna(publication_date) else pd.Timestamp(publication_date)
    parts = [(label, unicodedata.normalize("NFC", x))
             for label, x in (("tiêu đề", title), ("sapo", description), ("nội dung", content))
             if isinstance(x, str) and x.strip()]
    text = "\n".join(x for _, x in parts)
    part_bounds, pos = [], 0  # (đầu, cuối, phần) của từng phần trong text
    for label, x in parts:
        part_bounds.append((pos, pos + len(x), label))
        pos += len(x) + 1

    def part_of(start: int) -> tuple[str, int]:
        return next(((label, begin) for begin, end, label in part_bounds if start < end), ("nội dung", 0))

    # Kênh tên (PHẦN 2): đoạn tên kèm vị trí ký tự
    words, info = name_words(text)
    name_hits, subsidiary_hits, covered = _match_name_spans(words, info)
    name_hits += find_short_name_spans(words, info, covered)
    chars = lambda i, end: (info[i].start, info[end - 1].end)
    blocked = blocked_spans(text) + [chars(i, end) for i, end in subsidiary_hits]
    name_ranges = []  # (đầu, cuối, các mã trước luật ngày) - để gỡ chồng nhau với mã
    names = []  # (đầu, cuối, các mã sau luật ngày, tên đã khớp)
    for symbols, evidence, i, end in name_hits:
        start, stop = chars(i, end)
        name_ranges.append((start, stop, symbols))
        new = tuple(sorted({s for symbol in symbols if (s := dated_symbol(symbol, "tên", date))}))
        if new:
            names.append((start, stop, new, evidence))

    # Kênh mã (PHẦN 1) + gỡ chồng nhau: mã trong tên công ty khác / khoảng bị chặn thì bỏ; mã trong
    # tên của chính công ty đó thì giữ để ghi nhận "mã CK" nhưng không đếm thêm lần nhắc
    direct = []  # (đầu, cuối, mã, bằng chứng, kiểu, nằm trong tên của chính nó)
    for start, stop, token, evidence, kind in find_symbol_spans(text):
        if _inside(start, stop, blocked):
            continue
        owner = next((symbols for a, b, symbols in name_ranges if a <= start and stop <= b), None)
        if owner is not None and token not in owner:
            continue
        if new := dated_symbol(token, "mã", date):
            direct.append((start, stop, new, evidence, kind, owner is not None))

    company_names = [(symbols, evidence) for _, _, symbols, evidence in names
                     if len(symbols) == 1 or symbols in SAME_COMPANY_GROUPS]
    shared_names = [(symbols, evidence) for _, _, symbols, evidence in names
                    if len(symbols) > 1 and symbols not in SAME_COMPANY_GROUPS]
    # Mã mơ hồ được xác nhận bởi: mã kèm tên sàn, mã ngay sau "Chứng khoán", tên công ty của mã.
    # Tên dùng chung cũng xác nhận mã mơ hồ thuộc nhóm của nó: "CTCP Nam Việt (NAV)" -> NAV
    confirmed = ({symbol for _, _, symbol, _, kind, _ in direct if kind in ("sàn", "chứng khoán")}
                 | {symbol for symbols, _ in company_names + shared_names for symbol in symbols})

    found: dict[str, dict] = {}
    # Mã ghi trong bài trước (kể cả mã mơ hồ đã xác nhận), rồi mới đến tên công ty: công ty
    # có cả mã lẫn tên thì được ghi nhận theo mã. Bằng chứng ưu tiên mã kèm tên sàn ("HOSE: AGF").
    for _, _, symbol, evidence, kind, _ in sorted(direct, key=lambda d: d[4] != "sàn"):
        if kind != "mơ hồ" or symbol in confirmed:
            found.setdefault(symbol, {"symbol": symbol, "matched_by": "mã CK", "evidence": evidence})
    brands = load_brands()
    for symbols, evidence in company_names:
        matched_by = ("thương hiệu" if tuple(evidence.split()) in brands
                      else "tên rút gọn" if evidence.startswith("rút gọn: ") else "tên công ty")
        for symbol in symbols:
            found.setdefault(symbol, {"symbol": symbol, "matched_by": matched_by, "evidence": evidence})
    for symbol in list(found):
        for other in COMPANY_GROUP_OF.get(symbol, ()):
            found.setdefault(other, {"symbol": other, "matched_by": "cùng công ty", "evidence": symbol})
    if not found:
        # Không còn mã nào: nếu bài có nhắc tên dùng chung thì đưa sang review kèm tên đó
        for symbols, evidence in shared_names:
            return [{"symbol": "", "matched_by": SHARED_NAME_EXCLUDED,
                     "evidence": f"{evidence} ({'/'.join(symbols)})"}]

    # Các đoạn nhắc tới từng mã: mã (trừ mã nằm trong tên của chính nó), tên (cả tên dùng chung),
    # tên thường gọi của mã đã có - ở chữ chưa thuộc tên nào / khoảng bị chặn
    events = [(start, stop, (symbol,)) for start, stop, symbol, _, _, inner in direct if not inner]
    events += [(start, stop, symbols) for start, stop, symbols, _ in names]
    sources = {item["evidence"] if item["matched_by"] == "cùng công ty" else symbol for symbol, item in found.items()}
    used = [covered[k] or _inside(w.start, w.end, blocked) for k, w in enumerate(info)]
    events += [(*chars(i, end), (symbol,)) for symbol, i, end in popular_name_spans(words, info, used, sources)]
    spans_of: dict[str, list[tuple[int, int]]] = {}
    for start, stop, symbols in events:
        for symbol in symbols:
            spans_of.setdefault(symbol, []).append((start, stop))
    mentions, body_mentions, first = Counter(), Counter(), {}
    for symbol, spans in spans_of.items():
        spans.sort()
        first[symbol], last = spans[0][0], None
        for start, stop in spans:
            if last is not None and (start < last or ADJACENT_GAP.match(text[last:start])):
                last = max(last, stop)  # cùng 1 lần nhắc: "Tên (HOSE: MÃ)"
                continue
            mentions[symbol] += 1
            if part_of(start)[0] == "nội dung":
                body_mentions[symbol] += 1
            last = stop

    for symbol, item in found.items():
        # "cùng công ty" (ANI thêm từ SIC): lấy vị trí và số lần nhắc của mã đã khớp
        source = item["evidence"] if item["matched_by"] == "cùng công ty" else symbol
        item["position"] = part_of(first[source])[0] if source in first else "nội dung"
        item["mentions"] = mentions[source]
        item["body_mentions"] = body_mentions[source]
        # Số chữ đứng trước lần nhắc đầu tiên, đếm từ đầu tiêu đề (tiêu đề + sapo + nội dung nối nhau):
        # 0 = chữ đầu tiên của tiêu đề - cho luật Tetlock "tên trong 25 chữ đầu, tính cả tiêu đề"
        item["first_word"] = len(WORD_RE.findall(text, 0, first[source])) if source in first else None
        if with_spans:
            item["spans"] = [(label, start - begin, stop - begin)
                             for start, stop in spans_of.get(source, ())
                             for label, begin in [part_of(start)]]
    return list(found.values())



# ===========================================================================
# PHẦN 4 - KHOÁ BÀI VÀ GẮN MÃ CHO 1 NHÓM BÀI
# ===========================================================================
# tag_articles nằm ở file .py (không ở notebook) để ProcessPoolExecutor của extract_firm.ipynb gọi được:
# trên macOS worker khởi động bằng spawn, chỉ import được hàm từ module, không lấy được hàm viết trong notebook.

# Cột của firm_symbols.csv / file chunk
SYMBOL_COLUMNS = ["article_id", "matched_by", "evidence", "symbol", "position", "mentions", "body_mentions",
                  "first_word"]
# Cột của corpus cần để gắn mã
TAG_COLUMNS = ["article_id", "title", "description", "content", "publication_date"]


def article_id(link: str) -> str:
    """Khoá của bài: 16 ký tự đầu sha1(link). Link là duy nhất trong corpus; không đổi khi corpus được gộp /
    sắp lại (khác source_row_id)."""
    return hashlib.sha1(link.encode("utf-8")).hexdigest()[:16]


def tag_articles(articles: pd.DataFrame) -> pd.DataFrame:
    """Gắn mã cho từng bài (cột TAG_COLUMNS) -> các dòng SYMBOL_COLUMNS; bài không có mã: 1 dòng chỉ có
    article_id."""
    records = []
    for key, title, description, content, publication_date in articles[TAG_COLUMNS].itertuples(index=False, name=None):
        found = extract_symbols_offline(title, description, content, publication_date)
        if not found:
            records.append({"article_id": key})
        for item in found:
            records.append({"article_id": key, **item})
    df = pd.DataFrame(records, columns=SYMBOL_COLUMNS)
    for column in ("mentions", "body_mentions", "first_word"):  # bài không có mã để trống, không thành "6.0"
        df[column] = df[column].astype("Int64")
    return df
