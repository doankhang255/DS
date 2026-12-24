# FinNews Tracker

Hệ thống thu thập tin tài chính Việt Nam và phân tích sắc thái (sentiment) của tin cho từng công ty niêm yết.
Bài tập lớn học phần IT4142E – Introduction to Data Science, nhóm 13.

Bài toán: với mỗi bài tin tài chính, xác định (a) bài có phải tin về công ty niêm yết không, (b) là công ty nào,
(c) tin tích cực hay tiêu cực, mạnh hay nhẹ, với công ty đó; rồi tổng hợp theo mã và theo ngày để người dùng tra cứu.
Đề tài không nghiên cứu tác động của tin lên giá cổ phiếu, không dự báo giá và không khuyến nghị đầu tư.

| Quy mô (bài đăng từ 01/2010 đến hết 2025) | Số lượng |
|---|---:|
| Bài trong kho, từ 4 trang | 412.114 |
| Tin liên quan doanh nghiệp (equity news), đều đã chấm sắc thái | 257.619 |
| Tin công ty: bài có đúng 1 công ty chủ thể | 194.409 |
| Cặp bài – mã | 971.432 |
| Mã trong danh mục công ty | 1.945 |
| Bài gán nhãn tay để huấn luyện mô hình (đăng từ 2010 đến 2025) | 2.031 |

Mọi số liệu trong file này lấy từ báo cáo và chỉ tính bài đăng đến hết 2025. Bài đăng từ 01/2026 và bài lấy về bằng
nút Cập nhật chỉ đi qua các bước xử lý, không dùng để huấn luyện.

## Luồng dữ liệu

```
Crawler  ->  Làm sạch  ->  Gắn mã, lọc equity news  ->  Chấm sắc thái  ->  Neon + R2  ->  API + web
                        (nút Cập nhật chạy lại cả chuỗi này cho bài mới, trên GitHub Actions)
```

| Bước | Thư mục | Chương trong báo cáo |
|---|---|---|
| 1. Thu thập | `Crawler/` | III |
| 2. Làm sạch | `EDA_clean/` | IV |
| 3. Gắn mã công ty, lọc equity news | `Firm_extractor/` | V |
| 4. Mô hình sắc thái và chấm điểm | `sentiment_label_model/` | VI |
| 5. Lưu trữ | `db/` | VII |
| 6. Cập nhật tự động | `pipeline/`, `.github/workflows/update.yml` | VIII |
| 7. Backend và web | `app/backend/`, `app/web/` | IX |

Khoá bài dùng chung ở mọi bước là 16 ký tự đầu của SHA1 đường link. SHA1 của tiêu đề, sapo và nội dung cho biết bài
có đổi hay không, nhờ đó các bước sau chỉ phải xử lý bài mới.

### 1. Thu thập

Mỗi trang có 1 crawler riêng và ghi 1 file thô; phần tải trang, xử lý lỗi và ghi file dùng chung ở `news_common.py`.

| Trang | Crawler | Bài sớm nhất | Bài thô | Bài sau làm sạch |
|---|---|---|---:|---:|
| Vietstock | `crawl_vietstock.py` | 01/2010 | 162.947 | 162.698 |
| Dân trí | `crawl_dantri.py` | 01/2010 | 104.922 | 104.897 |
| Stockbiz | `crawl_stockbiz.py` | 09/2021 | 100.386 | 100.277 |
| Báo Đầu tư | `crawl_baodautu.py` | 08/2012 | 44.273 | 44.242 |

### 2. Làm sạch

`clean_content.ipynb` xử lý riêng từng trang, không ghép các trang. Luật chung: bỏ bài không có ngày đăng, chuẩn hoá
Unicode NFC, cắt tiền tố nguồn, bỏ khung "Có thể bạn quan tâm", bỏ bài đăng lại (nội dung giống hệt trong 3 ngày). Ngoài
ra mỗi trang có luật riêng. Dòng chữ ký tác giả / nguồn được nhận ra khi lặp lại ở ít nhất 15 bài. Cả bước chỉ bỏ 414 bài
(khoảng 0,10%), chủ yếu là sửa chữ trong bài.

### 3. Gắn mã công ty và lọc equity news

- `call_firm_extractor.py`: tìm mã chứng khoán, tên công ty, tên cũ, tên thương hiệu và tên viết gọn trong bài, theo
  danh mục 1.945 mã; xử lý mã trùng từ viết tắt, công ty con và mã từng đổi chủ.
- `extract_firm.ipynb`: chạy bộ gắn mã cho 4 trang, rồi xếp mỗi bài vào đúng 1 trong 6 loại.
- `subject_rule.py`: mỗi bài chỉ gắn với 1 công ty chủ thể. Bài có 2 mã cùng đủ điều kiện thì chọn 1 hoặc bỏ cả hai.
  Nhóm thử luật này trên 210 bài do nhóm tự đọc (2 mẫu, 110 và 100 bài): giữ đúng công ty ở khoảng 70% bài, chọn
  nhầm 1–3%, bỏ sót khoảng 10%.

| Loại bài | Số bài |
|---|---:|
| Tin công ty (equity) | 194.409 |
| Tin tổng hợp và thị trường (equity) | 63.210 |
| Tin khác | 41.897 |
| Không có công ty niêm yết | 112.269 |
| Quảng cáo | 328 |
| Nội dung rỗng | 1 |

### 4. Mô hình sắc thái 5 mức

Năm mức: tích cực, hơi tích cực, trung lập, hơi tiêu cực, tiêu cực.

- **Bộ nhãn tay:** 2.031 bài lấy từ kho tin của dự án, đăng từ 2010 đến 2025. Ba người gán độc lập trên cả 2.031 bài,
  nhãn cuối theo đa số; bài có 3 nhãn khác nhau thì phân xử lại.
- **E1, huấn luyện tiếp theo miền (DAPT)** (`pretrain/`): PhoBERT-base-v2 học tiếp trên 255.508 bài equity, đã bỏ các bài
  có nhãn; 3 epoch.
- **E3, tinh chỉnh toàn phần** (`model/`): thêm đầu phân loại 5 mức, 5 epoch, batch 16, learning rate 2e-5, hàm mất mát có
  trọng số lớp. Bài dài được cắt thành các cửa sổ tối đa 256 token theo ranh giới câu.
- **Chấm điểm** (`inference/`): chấm 257.619 bài equity. Điểm liên tục từ −1 đến +1:
  `s = P(tích cực) − P(tiêu cực) + 0,5 × (P(hơi tích cực) − P(hơi tiêu cực))`.

| Phép đo (5 mức) | Kết quả |
|---|---:|
| Macro-F1, kiểm định chéo 5 phần trên 2.031 bài | 0,671 |
| Accuracy, cùng phép đo | 0,691 |
| Macro-F1 trên tập Holdout (610 bài) | 0,660 |

#### Thí nghiệm bổ sung (mục 6.9 của báo cáo)

Code ở `improve/`, các file `e3_*.py`. Mọi thí nghiệm dùng chung một cách chia cố định: tập Tune 1.421 bài để chọn cấu hình
bằng kiểm định chéo 5 phần, tập Holdout 610 bài chỉ để chấm một lần, không dùng để chọn.

| Câu hỏi | Script | Kết quả (macro-F1 5 mức) |
|---|---|---|
| Learning rate và số epoch có quan trọng không? | `e3_lr_sweep.py`, `e3_holdout_eval.py`, `e3_plot_sweep.py` | 8 cấu hình (DAPT hoặc PhoBERT gốc × 4 learning rate): kiểm định chéo 0,635–0,662, Holdout 0,646–0,683; không nhạy với siêu tham số |
| E1 (DAPT) có giúp không? | `e3_holdout_eval.py` | Hơn PhoBERT gốc ở cả 4 learning rate, từ +0,002 đến +0,027 trên Holdout; chưa có ý nghĩa thống kê |
| PhoBERT hơn mô hình cổ điển bao nhiêu? | `e3_baseline_tfidf.py` | TF-IDF + hồi quy logistic: kiểm định chéo 0,620, Holdout 0,647; luôn đoán lớp đông nhất: Holdout 0,100 |
| Gộp PhoBERT với TF-IDF? | `e3_ensemble.py` | Kiểm định chéo 0,672, Holdout 0,679 |
| Mô hình sai ở đâu? | `e3_error_analysis.py` | Trên 610 bài Holdout: cả hai đúng 352, chỉ PhoBERT đúng 63, chỉ TF-IDF đúng 56, cả hai sai 139 |
| Thêm nhãn có giúp không? | `e3_learning_curve.py` | Holdout 0,643 với 50% Tune, 0,679 với 75%, 0,665 với 100%: gần như đi ngang từ khoảng 1.000 bài |
| Bỏ ảnh hưởng của trọng số lớp? | `e3_calibration.py` | Holdout tăng từ 0,665 lên 0,681 |

Các dòng gộp mô hình, phân tích lỗi, thêm nhãn và trọng số lớp dùng cấu hình DAPT, learning rate 1e-5. Kết luận: giới hạn
chính nằm ở độ nhất quán của nhãn hơn là ở mô hình. Thứ tự chạy và script nào cho bảng nào:
[E3_THI_NGHIEM_BO_SUNG.md](sentiment_label_model/improve/E3_THI_NGHIEM_BO_SUNG.md).

### 5. Lưu trữ

- **Neon (PostgreSQL):** bài, công ty, cặp bài – mã, điểm sắc thái, trạng thái các lần chạy. Lược đồ ở `db/schema.sql`, nạp
  bằng `db/load_data.py` trong 1 giao dịch.
- **Cloudflare R2:** nội dung và sapo của bài, mỗi trang mỗi tháng 1 file parquet (`db/push_content.py`); model và trạng
  thái cho nút Cập nhật (`db/push_state.py`).

### 6. Cập nhật tự động

Nút Cập nhật trên web gọi workflow GitHub Actions, chạy `pipeline/online.py` gồm 7 bước: prepare, crawl, clean, extract,
score, r2, neon. Mỗi lần chỉ xử lý bài mới, khoảng 10–20 phút. Bước extract và score chỉ chạy khi luật và model khớp dấu
vân tay lưu trên R2, để kho không lẫn kết quả của hai bộ luật.

### 7. Backend và web

- `app/backend/`: API FastAPI, chỉ đọc Neon (và đọc sapo từ R2 khi mở 1 bài).
- `app/web/`: HTML, CSS và JavaScript thuần, gồm 4 trang chính: trang chủ, tin tức, xếp hạng, công ty.
- Điểm xếp hạng của 1 mã là trung bình Bayes của điểm các bài:
  `rank_score = (Σ s + k × m) / (n + k)`, với `k = 2`, `n` là số bài của mã, `m` là điểm trung bình của mọi bài của
  mọi mã trong cùng khoảng ngày.

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt                 # crawl, làm sạch, gắn mã, mô hình, nạp dữ liệu
pip install -r app/backend/requirements.txt     # backend và web
```

Mọi lệnh bên dưới chạy từ thư mục gốc của dự án.

Mã nguồn không kèm dữ liệu, checkpoint mô hình và khoá kết nối. Để chạy đủ các bước cần có:

| File | Dùng cho |
|---|---|
| `data_news/vn_stock_symbols.csv` | danh mục mã và tên công ty, cho bước gắn mã |
| `data_news/name_history.csv`, `data_news/subsidiary_names.csv` | lịch sử đổi tên và tên công ty con, cho bước gắn mã |
| `data_news/GT_final_ver2.csv` | bộ nhãn tay 2.031 bài, cho E3 (E1 dùng để bỏ các bài có nhãn khỏi kho) |
| `sentiment_label_model/Model_Output/phobert-base-v2/` | PhoBERT gốc, cho E1 |

File `.env` ở thư mục gốc: `DATABASE_URL` (web, chỉ đọc), `DATABASE_URL_DIRECT` (nạp dữ liệu), `R2_ACCOUNT_ID`,
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`.

## Chạy

```bash
# 1. Thu thập -> Crawler/data/<trang>_news.parquet
#    Mặc định lấy tiếp từ ngày mới nhất đã có; --start / --end để chọn khoảng ngày, --max-articles để chạy thử.
python Crawler/crawl_vietstock.py --workers 4 --delay 0.5
python Crawler/crawl_baodautu.py --workers 4
python Crawler/crawl_stockbiz.py --workers 4
python Crawler/crawl_dantri.py --delay 6 --workers 1

# 2. Làm sạch -> data_news/clean/<trang>_clean.parquet
#    Mở EDA_clean/clean_content.ipynb, đặt SITES_TO_RUN và RUN_CLEAN = True ở ô tham số, chạy lần lượt các ô.

# 3. Gắn mã và lọc equity news -> data_news/firm_extract/firm_symbols.csv, equity_news_articles.csv
#    Mở Firm_extractor/extract_firm.ipynb, đặt RUN_EXTRACT và RUN_FILTER = True ở ô tham số, chạy lần lượt các ô.

# 4. Mô hình
python sentiment_label_model/prepare/build_train_corpus.py          # tách từ kho equity cho E1
python sentiment_label_model/pretrain/domain_adaptive_pretrain.py   # E1
python sentiment_label_model/model/finetune_phobert.py              # E3
python sentiment_label_model/inference/score_equity_news.py         # chấm kho equity

# 4b. Thí nghiệm bổ sung, chạy đúng thứ tự (nên có GPU) -> sentiment_label_model/data/sweep/
python sentiment_label_model/improve/e3_lr_sweep.py
python sentiment_label_model/improve/e3_lr_sweep.py --lrs 5e-6 --epochs 20
python sentiment_label_model/improve/e3_holdout_eval.py
python sentiment_label_model/improve/e3_plot_sweep.py
python sentiment_label_model/improve/e3_baseline_tfidf.py
python sentiment_label_model/improve/e3_ensemble.py
python sentiment_label_model/improve/e3_error_analysis.py
python sentiment_label_model/improve/e3_learning_curve.py
python sentiment_label_model/improve/e3_calibration.py

# 5. Lưu trữ
python db/push_content.py            # nội dung bài lên R2
python db/load_data.py --help        # nạp Neon (xem các tuỳ chọn trước khi chạy)

# 6. Cập nhật bài mới, chạy thử không ghi R2 / Neon
python -m pipeline.online --dry-run

# 7. Web: http://localhost:8000
uvicorn app.backend.main:app
```

## Hạn chế chính

- Bộ nhãn tay còn nhỏ (2.031 bài) so với 257.619 bài được chấm; các chỉ số F1 chỉ đúng với kiểu bài trong bộ nhãn.
- Nhãn gán cho cả bài, không gán riêng cho từng công ty trong bài.
- Phân bố sắc thái giữa các trang khác nhau rõ, chưa tách được do nội dung hay do mô hình.
- Bộ gắn mã chưa có tập đánh giá chuẩn; mới đo luật chọn công ty chủ thể trên 210 bài nhóm tự đọc.
- PhoBERT chỉ hơn TF-IDF kết hợp hồi quy logistic vài điểm phần trăm, chưa có ý nghĩa thống kê trên Holdout.
