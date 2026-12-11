# FinNews Tracker

Phân tích cảm xúc tin tức tài chính Việt Nam theo từng công ty niêm yết. Hệ thống crawl bài từ
vietstock.vn, baodautu.vn, stockbiz.vn, dantri.com.vn (backfill lịch sử + cập nhật hằng ngày), gắn mỗi bài
với các công ty được nhắc tới, rồi phân loại tích cực / tiêu cực / trung lập **đối với từng công ty**.
Web app cho phép chọn mã + khoảng ngày để xem số bài tích cực, tiêu cực kèm link.

Kế hoạch và phân công: [docs/FinNews_Tracker_Ke_hoach_trien_khai.pdf](docs/FinNews_Tracker_Ke_hoach_trien_khai.pdf).

> **Lưu ý:** bộ 126.576 bài (2010–2023) trong `data_news/` chỉ là **dữ liệu thử** để phát triển code.
> Dữ liệu chính thức sẽ được crawl lại toàn bộ.

## Cấu trúc

```
Crawler/                  mỗi trang 1 file parquet thô trong Crawler/data/ (<trang>_news.parquet)
                          crawl_vietstock.py - equity news vietstock (13 kênh con), liệt kê + tải bài 1 lượt
                          crawl_baodautu.py - baodautu.vn (Sức khỏe doanh nghiệp, Đầu tư tài chính, Thông tin DN)
                          crawl_stockbiz.py - stockbiz.vn (Doanh nghiệp, Thị trường, Tài chính), từ 09/2021;
                            robots.txt: ai-train=no - KHÔNG dùng nội dung để train / fine-tune mô hình
                          crawl_dantri.py - dantri.com.vn (giãn request >= 6 giây, nhanh hơn bị chặn IP)
                          news_common.py - phần dùng chung: tải trang, ghi part tạm, gộp vào <trang>_news.parquet
                          (diendandoanhnghiep.vn chặn mọi bot - trả 403 "Access Denied", kể cả bot Common Crawl -
                            nên đã bỏ nguồn này; bộ dữ liệu thử chỉ có bài 01/2018–12/2023 của trang)
EDA_clean/                làm sạch dữ liệu thô -> corpus tin doanh nghiệp
Firm_extractor/           gắn mã công ty vào bài, lọc equity news
  call_firm_extractor.py  luật tìm mã CK / tên công ty / thương hiệu trong 1 bài
  extract_firm.ipynb      chạy cho 4 file sạch: gắn mã (firm_symbols.csv) rồi lọc equity news
                          (equity_news_articles.csv)
sentiment_label_model/    PhoBERT (train dùng kho trên Mac: 4 file sạch + equity_news_articles.csv)
  prepare/                bước 0 - dựng kho chữ đã tách từ (underthesea) cho train
  pretrain/               E1 - domain-adaptive pretraining
  model/                  E3 (fine-tune), common.py
  improve/                repeated CV Tune/Holdout, phương sai theo seed
  inference/              chấm sentiment các bài equity (score_equity_news.py)
data_news/                dữ liệu (không đưa lên git, trừ 3 bảng tra cứu nhỏ)
docs/                     tài liệu kế hoạch
```

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Mọi lệnh bên dưới chạy **từ thư mục gốc của repo**; các script tự tìm đường dẫn theo vị trí file,
không phụ thuộc thư mục đang đứng.

## Dữ liệu

Git chỉ chứa `vn_stock_symbols.csv` (mã, tên công ty chính
thức, tên cũ trước khi đổi tên tìm từ kho tin, tên thương hiệu (tuyển tay và tra trên web, đã lọc trên kho tin), sàn, trạng thái). Các file còn lại lấy từ nơi lưu chung của nhóm rồi đặt đúng chỗ:

| File | Dùng cho |
|---|---|
| `Crawler/data/<trang>_news.parquet` | bộ dữ liệu thô của từng trang (crawler ghi) |
| `data_news/clean/<trang>_clean.parquet` | bộ đã làm sạch của từng trang, mỗi trang 1 bộ luật (`EDA_clean/clean_content.ipynb`) |
| `data_news/GT.csv`, `data_news/Đức_GT.csv` | nhãn tay của 2 người gán |
| `data_news/GT_final.csv` | nhãn tay dùng để train E3 (cột sentiment, title; có link càng tốt) |
| `data_news/sentiment/train/equity_corpus_tokenized.parquet` | kho chữ đã tách từ cho E1 / E4 (`prepare/build_train_corpus.py`), chỉ bài đăng tới 31/12/2025: bài 2026 để backtest |
| `data_news/sentiment/train/tune_holdout/*.csv` | chia Tune/Holdout cho `improve/` (tạo lần đầu, giữ cố định) |
| `sentiment_label_model/Model_Output/` | checkpoint PhoBERT (E1, model đang chạy, model ứng viên) |
| `sentiment_label_model/Model_Output/phobert-base-v2/` | PhoBERT gốc cho E1 (trên Hugging Face phải đăng nhập mới tải được: chép từ nơi lưu chung) |

## Chạy

```bash
# Crawl: mỗi trang chỉ 1 file thô (chạy tiếp được khi bị ngắt; trong lúc crawl có file tạm
# <trang>_parts/part-*.parquet, gộp vào file chính khi dừng). Mặc định crawl tiếp từ ngày đăng mới nhất trong
# file tới hôm nay: mỗi kênh / mục từ ngày mới nhất của nó (lùi 3 ngày), mục chưa có bài thì từ ngày mới nhất
# của cả file; baodautu (trang danh mục không ghi ngày) dừng mục khi gặp 2 trang liền toàn bài đã có.
# --start để crawl bù 1 khoảng cũ / lấy lịch sử mục mới.
# vietstock -> Crawler/data/vietstock_news.parquet (liệt kê + tải bài 1 lượt)
python Crawler/crawl_vietstock.py --workers 4 --delay 0.5
python Crawler/crawl_vietstock.py --start 2024-01-01 --end 2024-01-31 --max-articles 20   # chạy thử
# các trang khác -> Crawler/data/<trang>_news.parquet
python Crawler/crawl_baodautu.py --workers 4
python Crawler/crawl_stockbiz.py --workers 4
python Crawler/crawl_dantri.py --delay 6 --workers 1

# Làm sạch từng trang: mở notebook EDA_clean/clean_content.ipynb, chạy lần lượt các ô; ô tham số gần cuối
# chọn trang (SITES_TO_RUN) và đặt RUN_CLEAN = True, rồi chạy ô cuối. Crawler/data/<trang>_news.parquet -> data_news/clean/<trang>_clean.parquet
# (không ghép các trang; danh sách chữ ký chung ở data_news/clean/signatures.txt)
# Ô tham số còn có RAW_DIR / OUT_DIR / SIGNATURES_PATH (mặc định Crawler/data, data_news/clean, .../signatures.txt).
# Chế độ "chỉ các bài này" (nút Cập nhật chạy trên mạng): đặt RECENT_DIR (<trang>_recent.parquet: bài đã sạch gần
# đây, để lọc bài đăng lại), RAW_DIR = thư mục chỉ có file thô bài mới, OUT_DIR = thư mục riêng; ghi
# OUT_DIR/<trang>_clean.parquet của riêng bài mới, không đụng Crawler/data/ và data_news/clean/.
# EDA sau khi làm sạch, từng trang: notebook EDA_clean/EDA_after_clean.ipynb (đặt SITE ở ô đầu, chạy lần lượt;
# kết quả ghi ra data_news/eda/<trang>/). Đạt ngưỡng thì giao file sạch cho bước tách công ty.

# Gắn công ty vào bài và lọc equity news: mở notebook Firm_extractor/extract_firm.ipynb, chạy lần lượt các ô;
# ô tham số (tag parameters) đặt RUN_EXTRACT (bước 1: gắn mã) / RUN_FILTER (bước 2: lọc) = True. LIMIT = N: chạy thử N bài đầu
# mỗi trang vào data_news/firm_extract/chay_thu/. data_news/clean/<trang>_clean.parquet (4 trang) ->
# data_news/firm_extract/firm_symbols.csv, equity_news_articles.csv, theo_loai/. chunks/ là file tạm, bước 1
# gộp xong thì tự xoá; chỉ khi lần chạy bị ngắt mà đổi luật / danh sách mã hay chạy lại làm sạch thì chuyển
# data_news/firm_extract/chunks vào Thùng rác trước khi chạy lại bước 1.
# INCREMENTAL = True (nút Cập nhật, chạy bằng papermill): chỉ gắn mã + phân loại bài mới / bài đổi nội dung so
# với data_news/firm_extract/tagged_hashes.csv, kết quả y hệt chạy đầy đủ; chưa có file này thì chạy đầy đủ 1 lần
# hoặc ô bootstrap cuối notebook.

# PhoBERT
python sentiment_label_model/prepare/build_train_corpus.py          # bước 0: kho chữ cho train (bài tới 31/12/2025)
python sentiment_label_model/pretrain/domain_adaptive_pretrain.py   # E1
python sentiment_label_model/model/finetune_phobert.py              # E3 -> Model_Output/phobert_finetuned_candidate
python sentiment_label_model/inference/score_equity_news.py         # chấm các bài equity (model đang chạy)
```
