"""Lọc equity news sau bước gắn công ty: phân loại từng bài theo profile của báo + chuyên mục.

Đọc corpus (equity_news_clean_content.parquet) và firm_symbols.csv (run_firm_extractor.py, có
cột position/mentions/body_mentions), ghi data_news/firm_extract/equity_news_articles.csv (bảng gốc), 1 bài
1 dòng: article_id, publication_date, domain_norm, category, section, article_type, is_equity,
subject_symbols, symbols, title, link, run_id. article_id = 16 ký tự đầu sha1(link): khoá của bài, không đổi
khi corpus được gộp / sắp lại (source_row_id thì đổi). run_id = lần cập nhật tin đầu tiên đưa bài vào;
bài có từ lần dựng cả kho để trống; chạy lại file này giữ run_id cũ theo article_id.
Sau bảng gốc ghi lại toàn bộ theo_loai/<loại>.csv (TYPE_FILES): mỗi loại bài 1 file, tách từ bảng gốc.

Equity news = tin về thị trường cổ phiếu, gồm cả tin của từng công ty lẫn tin tổng hợp và thị trường;
bước tách tin của từng công ty là subject_symbols (tin tổng hợp và thị trường không có mã chủ thể).

Chuyên mục chia 2 loại (SECTION_PROFILES):
- "hẹp": mục chỉ đăng tin doanh nghiệp/chứng khoán (vietstock "Cổ tức", "Giao dịch nội bộ",
  baodautu "Sức khỏe doanh nghiệp"...) - bài có mã là equity news.
- "rộng": mục kinh doanh chung, phần lớn bài không về công ty niêm yết nào (diendandoanhnghiep
  "Doanh nghiệp", dantri "Kinh doanh"...) - bài "tin tức khác" (mã chỉ được nhắc qua) không phải equity news.

article_type (classify): hỏi lần lượt 5 bước, mỗi bước chỉ xét 1 loại bằng chứng, bài dừng ở bước đầu
tiên khớp - mỗi bài đúng 1 loại, mỗi loại có bộ luật riêng:
1. Bài có dùng được không (chỉ xét nội dung / tiêu đề):
   - "nội dung rỗng": nội dung chỉ là câu dẫn của bảng không crawl được (EMPTY_CONTENT, "Top cổ phiếu
     đáng chú ý...").
   - "quảng cáo": tiêu đề quảng cáo khóa học (AD_TITLE).
2. Bài có mã nào không:
   - không mã: "tin tổng hợp và thị trường" nếu tiêu đề/sapo có từ ngữ thị trường cổ phiếu (MARKET:
     VN-Index, khối ngoại, cổ phiếu, chứng khoán...), không thì "không có công ty niêm yết".
3. Bài có dạng cố định không (chỉ xét tiêu đề/sapo):
   - "tin tổng hợp và thị trường": bài nhận định thị trường của công ty chứng khoán (MARKET_VIEW_TITLE),
     bài điểm tin có tiêu đề cố định (DIGEST_TITLE: "Đọc gì trước giờ giao dịch"...) hay sapo cố định
     (DIGEST_SAPO: "1 phút chuyện thương trường...").
4. Bài có chủ thể không (chỉ xét vị trí và số lần nhắc của các mã, xem subject_symbols):
   - "tin công ty": 1 - MAX_SUBJECTS chủ thể.
   - "tin tổng hợp và thị trường": > MAX_SUBJECTS chủ thể, hoặc > MAX_SUBJECTS mã ở tiêu đề/sapo mà không
     mã nào được nội dung nhắc >= LEAD_SUBJECT_MENTIONS lần.
5. Không có chủ thể, không mã nào ở tiêu đề/sapo - bài về nhiều công ty / cả thị trường hay tin tức khác:
   - "tin tổng hợp và thị trường": >= MANY_SYMBOLS mã (danh sách giao dịch nội bộ, bài ngành, tin khối
     ngoại...), hoặc ít mã hơn mà tiêu đề/sapo có từ ngữ thị trường (MARKET).
   - "tin tức khác": còn lại - công ty chỉ được nhắc qua trong thân bài (ví dụ, đối tác, nguồn số liệu),
     bài nói về chuyện khác.
"tin tổng hợp và thị trường" gộp bài về nhiều công ty (tổng hợp) và bài về cả thị trường: cả hai đều không
có công ty chủ thể, và khó tách nhau (tin khối ngoại, dòng tiền cũng liệt kê nhiều mã; danh sách giao dịch
nội bộ cũng có chữ "cổ phiếu").
is_equity: tin công ty / tổng hợp và thị trường ở mọi mục; "tin tức khác" chỉ ở mục hẹp.

subject_symbols: các công ty là chủ thể - mã ở tiêu đề hoặc sapo; bài có > MAX_SUBJECTS mã ở tiêu
đề/sapo thì chỉ giữ mã mà phần nội dung còn nhắc >= LEAD_SUBJECT_MENTIONS lần (> MAX_SUBJECTS mã được nội
dung nhắc >= LEAD_BODY_MENTIONS lần thì là bài liệt kê, không có chủ thể); bài không có mã nào ở tiêu
đề/sapo và ít hơn MANY_SYMBOLS mã thì các mã nội dung nhắc >= BODY_MENTIONS lần. Công ty chỉ có trong
thân bài của bài đã có chủ thể thì không tính, dù nhắc nhiều (Tetlock et al. 2008: tên phải ở phần đầu
bài). Bài "Pomina: Cú trượt dài..." (POM 29 lần, HPG 3 lần) chỉ ra POM; bài cả ngành "lợi nhuận ngành
thép" (HPG 16, NKG 16, HSG 12, không mã nào ở tiêu đề/sapo) ra 3 chủ thể > MAX_SUBJECTS -> tổng hợp và thị trường.

Việc còn để review sau:
- Bài 2 chủ thể (tin công ty có dấu phẩy trong subject_symbols; 8.716 bài ở lần chạy 10/11/2026): đang giữ
  cả 2 mã, chưa chốt giữ cả 2 hay chỉ chọn 1. Lọc lại từ equity_news_articles.csv khi cần review.
- Điều kiện bài dài của Tetlock et al. (2008): bài phải có >= 50 chữ - chưa áp dụng.

    python Firm_extractor/filter_equity_news.py
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data_news" / "equity_news_clean_content.parquet"
FIRM_DIR = ROOT / "data_news" / "firm_extract"
SYMBOLS_PATH = FIRM_DIR / "firm_symbols.csv"
OUTPUT_PATH = FIRM_DIR / "equity_news_articles.csv"
BY_TYPE_DIR = FIRM_DIR / "theo_loai"

OUTPUT_COLUMNS = [
    "article_id", "publication_date", "domain_norm", "category", "section", "article_type", "is_equity",
    "subject_symbols", "symbols", "title", "link", "run_id",
]
# article_type -> (tên file trong theo_loai/, cột của file); mỗi loại giữ đúng các cột có nghĩa với loại đó
_BY_TYPE_BASE = ["article_id", "publication_date", "domain_norm", "category", "section"]
TYPE_FILES = {
    "tin công ty": ("tin_cong_ty", _BY_TYPE_BASE + ["subject_symbols", "title", "link", "symbols", "run_id"]),
    "tin tổng hợp và thị trường": ("tin_tong_hop_va_thi_truong", _BY_TYPE_BASE + ["title", "link", "symbols", "run_id"]),
    "không có công ty niêm yết": ("khong_co_cong_ty_niem_yet", _BY_TYPE_BASE + ["title", "link", "run_id"]),
    "tin tức khác": ("tin_tuc_khac", _BY_TYPE_BASE + ["is_equity", "title", "link", "symbols", "run_id"]),
    "nội dung rỗng": ("noi_dung_rong", _BY_TYPE_BASE + ["title", "link", "run_id"]),
    "quảng cáo": ("quang_cao", _BY_TYPE_BASE + ["title", "link", "symbols", "run_id"]),
}

# (báo, chuyên mục) -> "rộng"; còn lại là "hẹp". Mục rộng chọn theo tỉ lệ bài gắn được mã
# trên bộ thử (< 40%) và đọc mẫu: bài chủ yếu là quản trị, khởi nghiệp, vĩ mô, chính sách.
SECTION_PROFILES = {
    ("diendandoanhnghiep.vn", "Doanh nghiệp"): "rộng",
    ("dantri.com.vn", "Kinh doanh"): "rộng",
    ("stockbiz.vn", "Kinh tế"): "rộng",
    ("vietstock.vn", "Trái phiếu"): "rộng",
    ("vietstock.vn", "Chính sách"): "rộng",
    ("vietstock.vn", "Phân tích"): "rộng",
}

# Công ty chính theo Tetlock et al. (2008), nới cho tin tiếng Việt: tên/mã ở phần đầu bài (tiêu
# đề, sapo) là đủ, không bắt nhắc 2 lần - tin Vietstock "SD2: ..." nhiều bài nội dung chỉ chép lại
# sapo, và tên thường gọi trong thân bài chưa khớp hết. Bài không có mã nào ở tiêu đề/sapo thì nội
# dung phải nhắc >= BODY_MENTIONS lần: đọc mẫu, nhắc 2-4 lần phần lớn là bài điểm tin, vĩ mô, bài
# ngành (2/20 bài đúng là tin công ty), từ 5 lần 6/10 bài đúng.
LEAD_POSITIONS = {"tiêu đề", "sapo"}
BODY_MENTIONS = 5
MANY_SYMBOLS = 5
# Mỗi bài chỉ gắn cho 1 công ty chủ thể (cách 1). Bài ra > MAX_SUBJECTS chủ thể gần như luôn là bài liệt
# kê / bài ngành / tin thị trường ("Kết quả giao dịch cổ đông lớn HOSE ngày...", "VSD cấp mã cho 4 công
# ty") -> tổng hợp và thị trường. Bài đúng 2 chủ thể (giao dịch giữa 2 công ty...) tạm giữ cả 2, chờ xem xét.
MAX_SUBJECTS = 2
# Bài có > MAX_SUBJECTS mã ở tiêu đề/sapo: mã chỉ được nhắc qua ở sapo ("KSS dẫn đầu so với các cổ phiếu
# cùng ngành là BMC, KSH, DHA") không phải chủ thể. Đếm theo phần nội dung (không tính tiêu đề, sapo):
# > MAX_SUBJECTS mã được nhắc >= LEAD_BODY_MENTIONS lần -> bài liệt kê, tổng hợp và thị trường; không thì
# chủ thể là mã được nhắc >= LEAD_SUBJECT_MENTIONS lần, không còn mã nào -> tổng hợp và thị trường. Nhắc
# đúng 2 lần thường chỉ là 1 dòng trong bảng / danh sách (tin ETF "FTSE ETF và VNM ETF sẽ bán... SHB, SSI",
# "AGM, HPX, IBC, TGG, TTB sẽ bị đình chỉ"): người dùng chấm 14 bài, giữ mã nhắc >= 2 lần đúng 4 bài,
# >= 3 lần đúng 11 bài.
LEAD_BODY_MENTIONS = 2
LEAD_SUBJECT_MENTIONS = 3
# Bài điểm tin / danh sách có tiêu đề cố định: sapo liệt kê tin của nhiều công ty, mã ở sapo không
# phải chủ thể của bài (Tetlock loại bảng biểu và danh sách tin vặt).
DIGEST_TITLE = re.compile(
    r"(?i)đọc gì trước giờ giao dịch|bản tin \d+ giờ qua|bản tin đầu tuần|phút thương trường"
    r"|doanh nghiệp (?:doanh nhân )?tuần qua|cổ phiếu [\"“]?nóng[\"”]? dưới góc nhìn|cổ phiếu khuyến nghị"
    r"|doanh nghiệp nào chốt quyền"
)
# Bài điểm tin nhận ra qua sapo: chuỗi video "1 phút chuyện thương trường" của diendandoanhnghiep
# để tên chuỗi ở sapo, tiêu đề ghép 2-3 tin ("WeFit tìm được người hỗ trợ, Vinasun giảm giá kích cầu")
DIGEST_SAPO = re.compile(r"(?i)^\s*\d+ phút (?:chuyện )?thương trường")
# Nhận định thị trường, công ty chứng khoán chỉ là nguồn: "Thị trường ngày ... và góc nhìn (từ) CTCK",
# "Thị trường ngày ... dưới góc nhìn công ty chứng khoán", "Góc nhìn 12/09: Tiến về mốc 1,000 điểm?" ("SHS dự báo...")
MARKET_VIEW_TITLE = re.compile(r"(?i)góc nhìn (?:của |từ )?(?:các )?(?:ctck|công ty chứng khoán)|^\s*góc nhìn \d{1,2}/\d{1,2}")
# Từ ngữ thị trường cổ phiếu ở tiêu đề/sapo. Không dùng từ quá chung: "chỉ số" (chỉ số PAPI),
# "thanh khoản" (ngân hàng), "nhà đầu tư nước ngoài" (FDI), "ký quỹ" (ký quỹ lữ hành).
MARKET = re.compile(
    r"(?i)vn-?index|hnx-?index|upcom-?index|\bvn30\b|\bvn100\b|\bttck\b|chứng khoán|cổ phiếu|khối ngoại|"
    r"\betfs?\b|bán ròng|mua ròng|tự doanh|\bmargin\b|phiên giao dịch|vốn hóa thị trường|niêm yết"
)
# Bài "Top cổ phiếu đáng chú ý...": nội dung chỉ có câu dẫn, bảng mã không crawl được
EMPTY_CONTENT = re.compile(r"(?i)danh sách các mã (?:cổ phiếu )?tăng")
EMPTY_CONTENT_CHARS = 300
# Quảng cáo khóa học (chủ yếu Vietstock tự quảng cáo). Xét trước chủ thể: tên khóa học hay bị khớp nhầm mã
# ("Vietstock khai giảng khóa học PRO TRADER" -> PRO, khóa học chứng chỉ PMP -> PMP)
AD_TITLE = re.compile(r"(?i)khóa học|khoá học|khai giảng|ưu đãi học phí|lớp học")


def classify(symbols: pd.DataFrame, title: str, sapo: str, content: str) -> tuple[str, list[str]]:
    """(article_type, các mã là chủ thể) của 1 bài từ các dòng firm_symbols.csv của bài đó.

    5 bước như docstring đầu file; mỗi bước chỉ xét 1 loại bằng chứng, bài dừng ở bước đầu tiên khớp.
    """
    # 1. Bài có dùng được không
    if EMPTY_CONTENT.search(content) and len(content) < EMPTY_CONTENT_CHARS:
        return "nội dung rỗng", []
    if AD_TITLE.search(title):
        return "quảng cáo", []
    # 2. Bài có mã nào không
    market = bool(MARKET.search(title + "\n" + sapo))
    if symbols.empty:
        return ("tin tổng hợp và thị trường" if market else "không có công ty niêm yết"), []
    # 3. Bài có dạng cố định không
    if MARKET_VIEW_TITLE.search(title) or DIGEST_TITLE.search(title) or DIGEST_SAPO.search(sapo):
        return "tin tổng hợp và thị trường", []
    # 4. Bài có chủ thể không
    lead = symbols["position"].isin(LEAD_POSITIONS)
    if lead.sum() > MAX_SUBJECTS:
        body = symbols["body_mentions"]
        listed = lead & (body >= LEAD_BODY_MENTIONS)
        main = listed if listed.sum() > MAX_SUBJECTS else lead & (body >= LEAD_SUBJECT_MENTIONS)
    elif lead.any() or len(symbols) >= MANY_SYMBOLS:
        main = lead  # bài nhiều mã mà tất cả chỉ ở thân bài: không mã nào là chủ thể
    else:
        main = symbols["mentions"] >= BODY_MENTIONS
    subjects = sorted(symbols.loc[main, "symbol"])
    if 0 < len(subjects) <= MAX_SUBJECTS:
        return "tin công ty", subjects
    if subjects or lead.any():
        return "tin tổng hợp và thị trường", []
    # 5. Không có chủ thể, không mã nào ở tiêu đề/sapo: bài về nhiều công ty / cả thị trường hay tin tức khác
    if len(symbols) >= MANY_SYMBOLS or market:
        return "tin tổng hợp và thị trường", []
    return "tin tức khác", []


def article_id(link: str) -> str:
    """Khoá của bài: 16 ký tự đầu sha1(link). Link là duy nhất trong corpus."""
    return hashlib.sha1(link.encode("utf-8")).hexdigest()[:16]


def article_record(article: pd.Series, symbols: pd.DataFrame) -> dict:
    """1 dòng của bảng gốc (chưa có run_id). article: publication_date, domain_norm, category, title,
    description, content (chuỗi, không None), link; symbols: các dòng firm_symbols.csv của bài
    (mentions / body_mentions là số)."""
    article_type, subject = classify(symbols, article["title"], article["description"], article["content"])
    section = SECTION_PROFILES.get((article["domain_norm"], article["category"]), "hẹp")
    is_equity = (article_type in {"tin công ty", "tin tổng hợp và thị trường"}
                 or (section == "hẹp" and article_type == "tin tức khác"))
    return {
        "article_id": article_id(article["link"]),
        "publication_date": article["publication_date"],
        "domain_norm": article["domain_norm"],
        "category": article["category"],
        "section": section,
        "article_type": article_type,
        "is_equity": is_equity,
        "subject_symbols": ",".join(subject),
        "symbols": ",".join(symbols["symbol"]),
        "title": article["title"],
        "link": article["link"],
    }


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def write_articles(out: pd.DataFrame) -> None:
    """Ghi bảng gốc rồi ghi lại toàn bộ theo_loai/ từ chính bảng đó (6 file luôn khớp bảng gốc)."""
    out = out[OUTPUT_COLUMNS]
    write_csv_atomic(out, OUTPUT_PATH)
    BY_TYPE_DIR.mkdir(parents=True, exist_ok=True)
    for article_type, (name, columns) in TYPE_FILES.items():
        write_csv_atomic(out.loc[out["article_type"].eq(article_type), columns], BY_TYPE_DIR / f"{name}.csv")
    unknown = sorted(set(out["article_type"]) - set(TYPE_FILES))
    if unknown:
        print(f"[canh bao] loai bai chua co file trong theo_loai/ (them vao TYPE_FILES): {unknown}")


def read_run_ids() -> dict[str, str]:
    """{article_id: run_id} của bảng gốc hiện có, để chạy lại cả kho không mất run_id."""
    if not OUTPUT_PATH.exists():
        return {}
    old = pd.read_csv(OUTPUT_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False,
                      usecols=lambda column: column in {"article_id", "run_id"})
    if {"article_id", "run_id"} - set(old.columns):
        return {}
    return dict(zip(old["article_id"], old["run_id"]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    corpus = pd.read_parquet(CORPUS_PATH, columns=["publication_date", "domain_norm", "category", "title",
                                                   "description", "content", "link"]).reset_index(drop=True)
    pairs = pd.read_csv(SYMBOLS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "article_id" not in pairs or "body_mentions" not in pairs:
        sys.exit(f"{SYMBOLS_PATH.name} chưa có cột article_id / body_mentions - xoá {FIRM_DIR / 'chunks'} rồi "
                 "chạy lại run_firm_extractor.py")
    for column in ("mentions", "body_mentions"):
        pairs[column] = pairs[column].astype(int)
    by_article = dict(tuple(pairs.groupby("article_id", sort=False)))
    empty = pairs.iloc[0:0]

    text = ["title", "description", "content"]
    corpus[text] = corpus[text].fillna("")

    records = [article_record(article, by_article.get(article_id(article["link"]), empty))
               for _, article in corpus.iterrows()]
    out = pd.DataFrame(records, columns=OUTPUT_COLUMNS[:-1])
    out["run_id"] = out["article_id"].map(read_run_ids()).fillna("")
    write_articles(out)

    print(f"{OUTPUT_PATH.name}: {out['is_equity'].sum():,}/{len(out):,} bài là equity news "
          f"({out['is_equity'].mean():.1%})")
    print(out["article_type"].value_counts().to_string())
    summary = out.groupby("domain_norm").agg(bai=("article_id", "size"), equity=("is_equity", "mean"))
    summary["equity"] = (summary["equity"] * 100).round(1)
    print(summary.to_string())
    print(f"theo_loai/: {len(TYPE_FILES)} file -> {BY_TYPE_DIR}")


if __name__ == "__main__":
    main()
