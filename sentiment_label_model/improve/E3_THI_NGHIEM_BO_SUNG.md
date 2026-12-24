# Thí nghiệm bổ sung E3 (mục "Additional experiments on Tune and Holdout" của báo cáo)

Tất cả dùng cùng cách chia Tune (1.421 bài) / Holdout (610 bài) của `common.load_ground_truth_tune_holdout`
và cùng 5 fold (`StratifiedKFold(5, shuffle=True, random_state=42)` trên Tune). Kết quả ghi vào
`sentiment_label_model/data/sweep/` (không đưa lên git). Cần GPU cho các bước PhoBERT (RTX 3060 12 GB: khoảng
20 phút cho mỗi cấu hình 10 epoch).

Thứ tự chạy (từ thư mục gốc repo):

| Bước | Lệnh | Cho phần nào của báo cáo |
|---|---|---|
| 1 | `python sentiment_label_model/improve/e3_lr_sweep.py` rồi `... e3_lr_sweep.py --lrs 5e-6 --epochs 20` | Dò lr × epoch trên CV (8 cấu hình) |
| 2 | `python sentiment_label_model/improve/e3_holdout_eval.py` | Bảng Holdout 8 cấu hình, bảng DAPT so với base (bootstrap + McNemar) |
| 3 | `python sentiment_label_model/improve/e3_plot_sweep.py` | Hình macro-F1 theo epoch, hình train/val loss |
| 4 | `python sentiment_label_model/improve/e3_baseline_tfidf.py` | Baseline đoán lớp đông nhất và TF-IDF + hồi quy logistic, so cặp với PhoBERT |
| 5 | `python sentiment_label_model/improve/e3_ensemble.py` | Gộp PhoBERT + TF-IDF |
| 6 | `python sentiment_label_model/improve/e3_error_analysis.py` | Phân tích lỗi, bảng theo nguồn nhãn |
| 7 | `python sentiment_label_model/improve/e3_learning_curve.py` | Ảnh hưởng của lượng dữ liệu nhãn (50%, 75%) |
| 8 | `python sentiment_label_model/improve/e3_calibration.py` | Thử khử trọng số lớp (macro-F1 Holdout 0,665 → 0,681) và temperature scaling |

Bước 2-3 cần bước 1; bước 4 cần bước 2 (để so cặp); bước 5-6 cần bước 2 và 4; bước 7-8 cần bước 1-2.
Các script bỏ qua phần đã có file kết quả; xoá file tương ứng để chạy lại.
