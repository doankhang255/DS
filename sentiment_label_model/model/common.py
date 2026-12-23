"""Phần dùng chung của các script train PhoBERT (E1 học tiếp, E3 fine-tune, improve/) và của bước chấm.

Dữ liệu train lấy từ kho trên máy Mac (đường dẫn tính từ gốc repo):
- 4 file sạch data_news/clean/<trang>_clean.parquet + danh sách bài equity data_news/firm_extract/equity_news_articles.csv
  -> prepare/build_train_corpus.py tách câu + tách từ bằng underthesea (như bước chấm) -> CORPUS_PATH.
- Nhãn tay: GROUND_TRUTH_PATH (data_news/GT_final_ver2.csv: 5 mức ở cột sentiment, 3 lớp ở sentiment_3). Mỗi dòng nhãn được nối vào kho
  theo link, file nhãn không có link thì theo (trang, tiêu đề). Văn bản lấy từ kho, cùng cách chọn với bước chấm (nội
  dung, không có thì sapo, không có nữa thì tiêu đề); bài không thấy trong kho thì lấy văn bản trong chính file nhãn.

inference/score_equity_news.py nạp file này theo đường dẫn và dùng MAX_LENGTH, VALID_LABELS, pack_sentences_by_length,
pool_chunks_by_weight; 2 hàm sau nằm trong dấu vân tay cách chấm, đổi chúng là phải chấm lại cả kho. Đầu file chỉ import
pandas / numpy để bước chấm nạp nhanh; underthesea, sklearn chỉ nạp khi cần.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import unicodedata
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

SENTIMENT_DIR = Path(__file__).resolve().parents[1]
ROOT = SENTIMENT_DIR.parent
DATA_NEWS = ROOT / "data_news"
CLEAN_DIR = DATA_NEWS / "clean"
CLEAN_SITES = ("vietstock", "stockbiz", "baodautu", "dantri")
EQUITY_PATH = DATA_NEWS / "firm_extract" / "equity_news_articles.csv"
# Nhãn tay. Cột bắt buộc: sentiment, title; có link (hoặc domain_norm) thì nối vào kho chắc hơn; có description /
# content thì dùng được cả khi bài không còn trong kho. GT_final_ver2.csv: cột sentiment có 5 mức (FINE_LABELS), cột
# sentiment_3 giữ nhãn 3 lớp gốc (các script 3 lớp đọc cột này, xem _read_ground_truth).
GROUND_TRUTH_PATH = DATA_NEWS / "GT_final_ver2.csv"
COARSE_LABEL_COLUMN = "sentiment_3"
TRAIN_DIR = DATA_NEWS / "sentiment" / "train"
CORPUS_PATH = TRAIN_DIR / "equity_corpus_tokenized.parquet"
TUNE_HOLDOUT_DIR = TRAIN_DIR / "tune_holdout"
TUNE_SPLIT_PATH = TUNE_HOLDOUT_DIR / "ground_truth_tune.csv"
HOLDOUT_SPLIT_PATH = TUNE_HOLDOUT_DIR / "ground_truth_holdout.csv"
DATA_DIR = SENTIMENT_DIR / "data"  # bảng kết quả train: metrics, dự đoán, ma trận nhầm lẫn
MODEL_OUTPUT_DIR = SENTIMENT_DIR / "Model_Output"
# PhoBERT gốc cho E1: bản chép sẵn trong Model_Output/phobert-base-v2 (vinai/phobert-base-v2 trên Hugging Face
# giờ phải đăng nhập + xin quyền mới tải được; bản này là snapshot e2375d26 lần train cũ dùng). Biến môi trường
# PHOBERT_BASE ghi đè; không có thư mục thì dùng tên trên Hugging Face.
LOCAL_PHOBERT_BASE = MODEL_OUTPUT_DIR / "phobert-base-v2"
PHOBERT_BASE = os.environ.get("PHOBERT_BASE") or (
    str(LOCAL_PHOBERT_BASE) if LOCAL_PHOBERT_BASE.exists() else "vinai/phobert-base-v2")
# Đầu ra E1 = điểm xuất phát của E3 (bản cũ: ~/Downloads/Model_Output/phobert_domain_adapted, chép vào đây để dùng lại)
BASE_MODEL_PATH = MODEL_OUTPUT_DIR / "phobert_domain_adapted"
# Model đang chạy thật (bước chấm + R2 models/E3-article): script train KHÔNG ghi vào đây
PRODUCTION_MODEL_DIR = MODEL_OUTPUT_DIR / "phobert_finetuned_ground_truth"
# Model train lại trên Mac: ghi vào đây, kiểm tra xong mới thay model đang chạy (kèm model_version mới)
CANDIDATE_MODEL_DIR = MODEL_OUTPUT_DIR / "phobert_finetuned_candidate"

KEY_COLUMN = "link"  # khoá bài trong kho
GT_KEY_COLUMN = "gt_key"  # khoá dòng nhãn: cột id / source_row_id của file nhãn, không có thì số dòng
SENTENCES_COLUMN = "Tokenize_content_sentences"  # list câu, mỗi câu là list từ (từ ghép nối bằng _)
TEXT_COLUMN = "text"
LABEL_COLUMN = "sentiment"
PREDICTION_ID_COLUMNS = [GT_KEY_COLUMN, KEY_COLUMN, "title", "ground_truth_label"]

# Same ordering as Traditional_ML/model/common.py so label ids line up
# across methods when results are compared side by side later.
VALID_LABELS = ["negative", "neutral", "positive"]
LABEL_ALIASES = {
    "neg": "negative",
    "negative": "negative",
    "neu": "neutral",
    "neutral": "neutral",
    "pos": "positive",
    "positive": "positive",
}
# 5 mức (finetune_phobert.py và các script improve/, --labels 5). Tách riêng khỏi VALID_LABELS: các cột
# prob_negative / neutral / positive (file dự đoán, DB) vẫn là 3 lớp, prob_neutral = tổng 3 mức trung tính. Gộp 5 -> 3: hai mức neutral_* về neutral (đúng như
# nhãn gốc trong sentiment_3), nên F1 3 lớp gộp lại so được với E3 3 lớp cũ.
FINE_LABELS = ["negative", "neutral_negative", "neutral", "neutral_positive", "positive"]
FINE_TO_COARSE = {
    "negative": "negative",
    "neutral_negative": "neutral",
    "neutral": "neutral",
    "neutral_positive": "neutral",
    "positive": "positive",
}
# Khoá 5 mức trên web / Neon (cột sentiment_predictions.level, app/backend/params.LEVELS)
FINE_TO_LEVEL = {
    "negative": "negative",
    "neutral_negative": "neutral-negative",
    "neutral": "neutral",
    "neutral_positive": "positive-neutral",
    "positive": "positive",
}
# Điểm liên tục -1..1 từ xác suất 5 mức (tổng có trọng số)
FINE_SCORE_WEIGHTS = {"negative": -1.0, "neutral_negative": -0.5, "neutral": 0.0, "neutral_positive": 0.5,
                      "positive": 1.0}
FINE_LABEL_ALIASES = {
    **LABEL_ALIASES,
    "neutral_negative": "neutral_negative",
    "neutral-negative": "neutral_negative",
    "neutral negative": "neutral_negative",
    "neutral_positive": "neutral_positive",
    "neutral-positive": "neutral_positive",
    "neutral positive": "neutral_positive",
}
RANDOM_SEED = 42
MAX_LENGTH = 256
VAL_SIZE = 0.2
HOLDOUT_FRACTION = 0.3  # chia Tune / Holdout 70 / 30 theo nhãn


def normalize_label(value: object) -> str | None:
    """Đổi nhãn viết tay về 3 lớp chuẩn."""
    if pd.isna(value):
        return None
    return LABEL_ALIASES.get(str(value).strip().casefold())


def normalize_fine_label(value: object) -> str | None:
    """Đổi nhãn viết tay về 5 mức chuẩn."""
    if pd.isna(value):
        return None
    return FINE_LABEL_ALIASES.get(str(value).strip().casefold())


# ---------------------------------------------------------------- tách từ


def segment_text(text: str) -> list[list[str]]:
    """Tách câu rồi tách từ bằng underthesea."""
    from underthesea import sent_tokenize, word_tokenize

    sentences = []
    for sentence in sent_tokenize(text or ""):
        tokens = [token for token in word_tokenize(sentence, format="text").split() if token.strip()]
        if tokens:
            sentences.append(tokens)
    return sentences


def segment_texts(texts: list[str], workers: int = 1) -> list[list[list[str]]]:
    """Tách từ cho nhiều bài, chạy song song."""
    texts = list(texts)
    if workers <= 1 or len(texts) < 100:
        return [segment_text(text) for text in texts]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(segment_text, texts, chunksize=16))


def underthesea_version() -> str:
    """Lấy phiên bản thư viện tách từ."""
    return metadata.version("underthesea")


# ---------------------------------------------------------------- kho bài


_SCORER = None


def scorer():
    """Nạp file chấm điểm để dùng chung cách chọn bài và văn bản."""
    global _SCORER
    if _SCORER is None:
        spec = importlib.util.spec_from_file_location("sentiment_scorer", SENTIMENT_DIR / "inference" / "score_equity_news.py")
        _SCORER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SCORER)
    return _SCORER


def clean_files() -> list[Path]:
    """Danh sách 4 file sạch."""
    return [CLEAN_DIR / f"{site}_clean.parquet" for site in CLEAN_SITES]


def title_key(title: object) -> str:
    """Chuẩn hóa tiêu đề để so khớp."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(title))).strip().casefold()


def read_store(columns: list[str], links: set[str] | None = None) -> pd.DataFrame:
    """Đọc các cột cần thiết từ kho sạch, mỗi link 1 dòng."""
    frames = []
    for path in clean_files():
        frame = pd.read_parquet(path, columns=columns)
        frames.append(frame[frame["link"].isin(links)] if links is not None else frame)
    return pd.concat(frames, ignore_index=True).drop_duplicates("link").reset_index(drop=True)


# ---------------------------------------------------------------- nhãn tay


def _require_ground_truth(path: Path) -> None:
    """Báo lỗi nếu chưa có file nhãn tay."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Chưa có file nhãn {path}: đặt file nhãn tay (cột sentiment, title; có link hoặc domain_norm càng tốt) "
            "vào đó rồi chạy lại."
        )


def _read_ground_truth(path: Path, fine: bool = False) -> pd.DataFrame:
    """Đọc file nhãn tay, bỏ dòng nhãn trống hoặc lạ; lấy nhãn 3 lớp hoặc 5 mức."""
    _require_ground_truth(path)
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = {LABEL_COLUMN, "title"}.difference(raw.columns)
    if missing:
        raise ValueError(f"File nhãn {path} thiếu cột {sorted(missing)}")
    coarse_column = COARSE_LABEL_COLUMN if COARSE_LABEL_COLUMN in raw.columns else LABEL_COLUMN
    if fine:
        labels = raw[LABEL_COLUMN].map(normalize_fine_label)
        allowed = FINE_LABELS
    else:
        labels = raw[coarse_column].map(normalize_label)
        allowed = VALID_LABELS
    out = raw.assign(ground_truth_label=labels)
    n_bad = int(out["ground_truth_label"].isna().sum())
    out = out[out["ground_truth_label"].isin(allowed)].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"File nhãn {path} không có dòng nào nhãn {' / '.join(allowed)}")
    out["ground_truth_label_3"] = (out["ground_truth_label"].map(FINE_TO_COARSE) if fine
                                   else out["ground_truth_label"])
    keys = None
    for column in ("id", "source_row_id"):
        if column in out.columns and out[column].ne("").all() and out[column].is_unique:
            keys = out[column].astype(str)
            break
    out[GT_KEY_COLUMN] = keys if keys is not None else [f"row{i}" for i in range(len(out))]
    if n_bad:
        print(f"(file nhãn: bỏ {n_bad} dòng nhãn trống / lạ)")
    return out


def match_ground_truth(gt: pd.DataFrame) -> pd.Series:
    """Nối từng bài có nhãn với bài trong kho, theo link rồi theo tiêu đề."""
    store = read_store(["link", "domain_norm", "title"])
    link = pd.Series("", index=gt.index, dtype=object)
    if "link" in gt.columns:
        known = gt["link"].isin(set(store["link"]))
        link[known] = gt.loc[known, "link"]
    todo = link.eq("")
    if todo.any():
        store["tkey"] = store["title"].map(title_key)
        on = ["domain_norm", "tkey"] if "domain_norm" in gt.columns else ["tkey"]
        lookup = store.drop_duplicates(on)[[*on, "link"]].rename(columns={"link": "store_link"})
        left = gt.loc[todo, [c for c in on if c != "tkey"]].assign(tkey=gt.loc[todo, "title"].map(title_key))
        found = left.merge(lookup, on=on, how="left")["store_link"].fillna("").to_numpy()
        link[todo] = found
    return link


def _ground_truth_cache_path(path: Path) -> Path:
    """Đặt tên file đệm theo nội dung nhãn và kho, để đổi dữ liệu thì tách từ lại."""
    digest = hashlib.sha1(Path(path).read_bytes())
    digest.update(underthesea_version().encode())
    for clean in clean_files():
        stat = clean.stat()
        digest.update(f"{clean.name}:{stat.st_size}:{int(stat.st_mtime)}".encode())
    return TRAIN_DIR / f"ground_truth_segmented_{digest.hexdigest()[:12]}.parquet"


def load_ground_truth(path: Path = GROUND_TRUTH_PATH, workers: int = 4, fine: bool = False) -> pd.DataFrame:
    """Trả bài có nhãn kèm văn bản đã tách từ; lưu đệm để lần sau nhanh hơn."""
    gt = _read_ground_truth(path, fine=fine)
    gt[KEY_COLUMN] = match_ground_truth(gt)
    matched = gt[KEY_COLUMN].ne("")

    cache = _ground_truth_cache_path(path)
    if cache.exists():
        segmented = pd.read_parquet(cache)
    else:
        store = read_store(["link", "title", "description", "content"], set(gt.loc[matched, KEY_COLUMN]))
        from_store = gt.loc[matched, [GT_KEY_COLUMN, KEY_COLUMN]].merge(store, on=KEY_COLUMN, how="left")
        own = gt.loc[~matched, [GT_KEY_COLUMN]].copy()
        for column in ("title", "description", "content"):
            own[column] = gt.loc[~matched, column] if column in gt.columns else ""
        texts = pd.concat([from_store.drop(columns=KEY_COLUMN), own], ignore_index=True)
        scorer().choose_text(texts)
        texts["text_source"] = np.where(texts[GT_KEY_COLUMN].isin(set(gt.loc[matched, GT_KEY_COLUMN])),
                                        texts["text_source"], "gt_" + texts["text_source"])
        print(f"Tách từ {len(texts):,} bài có nhãn (underthesea {underthesea_version()}) ...", flush=True)
        texts[SENTENCES_COLUMN] = segment_texts(texts["text"].tolist(), workers)
        segmented = texts[[GT_KEY_COLUMN, "text_source", SENTENCES_COLUMN]]
        TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        segmented.to_parquet(cache, index=False)

    out = gt.merge(segmented, on=GT_KEY_COLUMN, how="left", validate="one_to_one")
    out[SENTENCES_COLUMN] = [list(map(list, s)) if s is not None else [] for s in out[SENTENCES_COLUMN]]
    out[TEXT_COLUMN] = [" ".join(" ".join(sentence) for sentence in s) for s in out[SENTENCES_COLUMN]]
    empty = out[TEXT_COLUMN].str.len().eq(0)
    out = out[~empty].reset_index(drop=True)
    counts = out["ground_truth_label"].value_counts().reindex(FINE_LABELS if fine else VALID_LABELS,
                                                               fill_value=0).to_dict()
    print(f"Nhãn: {len(out):,} bài {counts} | nối vào kho {int(out[KEY_COLUMN].ne('').sum()):,}, "
          f"văn bản trong file nhãn {int(out[KEY_COLUMN].eq('').sum()):,}"
          + (f", bỏ {int(empty.sum())} bài không có chữ" if empty.any() else ""))
    return out


def ground_truth_links(path: Path = GROUND_TRUTH_PATH) -> set[str]:
    """Lấy link các bài có nhãn, để loại khỏi dữ liệu học tiếp (tránh rò rỉ)."""
    if not Path(path).exists():
        print(f"(chưa có file nhãn {path}: không loại được bài có nhãn)")
        return set()
    gt = _read_ground_truth(path)
    links = match_ground_truth(gt)
    return set(links[links.ne("")])


def load_ground_truth_tune_holdout(path: Path = GROUND_TRUTH_PATH,
                                   fine: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia cố định 70% Tune / 30% Holdout, phân tầng theo nhãn."""
    full = load_ground_truth(path, fine=fine)
    if not TUNE_SPLIT_PATH.exists() or not HOLDOUT_SPLIT_PATH.exists():
        from sklearn.model_selection import train_test_split

        tune_keys, holdout_keys = train_test_split(
            full[GT_KEY_COLUMN], test_size=HOLDOUT_FRACTION, stratify=full["ground_truth_label_3"],
            random_state=RANDOM_SEED,
        )
        TUNE_HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
        split = full[[GT_KEY_COLUMN, KEY_COLUMN]].assign(ground_truth_label=full["ground_truth_label_3"])
        split[split[GT_KEY_COLUMN].isin(set(tune_keys))].to_csv(TUNE_SPLIT_PATH, index=False, encoding="utf-8-sig")
        split[split[GT_KEY_COLUMN].isin(set(holdout_keys))].to_csv(HOLDOUT_SPLIT_PATH, index=False, encoding="utf-8-sig")
        print(f"Tạo chia Tune / Holdout mới ({len(tune_keys)} / {len(holdout_keys)}) ở {TUNE_HOLDOUT_DIR}: giữ cố định "
              "cho các lần sau")

    def keys(split: Path) -> set[str]:
        """Đọc tập khóa bài trong 1 file chia."""
        return set(pd.read_csv(split, encoding="utf-8-sig", dtype=str, keep_default_na=False)[GT_KEY_COLUMN])

    tune_ids, holdout_ids = keys(TUNE_SPLIT_PATH), keys(HOLDOUT_SPLIT_PATH)
    overlap = tune_ids & holdout_ids
    if overlap:
        raise ValueError(f"Tune và Holdout trùng gt_key: {sorted(overlap)[:5]}")
    tune_df = full[full[GT_KEY_COLUMN].isin(tune_ids)].reset_index(drop=True)
    holdout_df = full[full[GT_KEY_COLUMN].isin(holdout_ids)].reset_index(drop=True)
    outside = len(full) - len(tune_df) - len(holdout_df)
    if outside:
        raise ValueError(
            f"{outside} dòng nhãn không thuộc Tune lẫn Holdout: file nhãn đã đổi từ lúc chia. Chuyển 2 file trong "
            f"{TUNE_HOLDOUT_DIR} vào Thùng rác để chia lại (Holdout mới thì kết quả cũ không so được nữa)."
        )
    return tune_df, holdout_df


def build_sentence_strings(sentences) -> list[str]:
    """Ghép các từ thành câu, bỏ câu rỗng."""
    if sentences is None:
        return []
    cleaned = []
    for sentence in sentences:
        tokens = [str(token) for token in sentence if str(token).strip()]
        if tokens:
            cleaned.append(" ".join(tokens))
    return cleaned


def pack_sentences_by_length(
    sentence_strings: list[str], sentence_lengths: list[int], max_length: int = MAX_LENGTH
) -> list[str]:
    """Xếp câu vào các cửa sổ không vượt độ dài tối đa, không cắt giữa câu."""
    if not sentence_strings:
        return []

    content_len = max_length - 2
    chunks: list[str] = []
    buffer: list[str] = []
    buffer_len = 0

    def flush() -> None:
        """Đóng cửa sổ đang gom, thêm vào danh sách kết quả."""
        if buffer:
            chunks.append(" ".join(buffer))

    for sentence_text, sentence_len in zip(sentence_strings, sentence_lengths):
        if sentence_len > content_len:
            flush()
            buffer, buffer_len = [], 0
            words = sentence_text.split(" ")
            for start in range(0, len(words), content_len):
                chunks.append(" ".join(words[start : start + content_len]))
            continue

        if buffer_len + sentence_len > content_len:
            flush()
            buffer, buffer_len = [], 0
        buffer.append(sentence_text)
        buffer_len += sentence_len
    flush()
    return chunks


def chunk_sentences_into_windows(
    sentence_strings: list[str], tokenizer, max_length: int = MAX_LENGTH
) -> list[str]:
    """Đo độ dài từng câu rồi chia bài dài thành nhiều cửa sổ."""
    if not sentence_strings:
        return []
    sentence_lengths = [
        len(ids) for ids in tokenizer(sentence_strings, add_special_tokens=False)["input_ids"]
    ]
    return pack_sentences_by_length(sentence_strings, sentence_lengths, max_length)


def pool_chunks_by_weight(
    chunk_values: np.ndarray, chunk_doc_index: np.ndarray, chunk_weights: np.ndarray, n_docs: int
) -> np.ndarray:
    """Gộp kết quả các cửa sổ thành 1 kết quả cho cả bài, cửa sổ dài có trọng số lớn hơn."""
    n_dims = chunk_values.shape[1]
    weighted_sum = np.zeros((n_docs, n_dims), dtype=np.float64)
    weight_sum = np.zeros(n_docs, dtype=np.float64)
    np.add.at(weighted_sum, chunk_doc_index, chunk_values * chunk_weights[:, None])
    np.add.at(weight_sum, chunk_doc_index, chunk_weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        return weighted_sum / weight_sum[:, None]


def encode_labels(labels: pd.Series, label_list: list[str] = VALID_LABELS) -> list[int]:
    """Đổi nhãn chữ thành số."""
    label_to_id = {label: index for index, label in enumerate(label_list)}
    return labels.map(label_to_id).tolist()


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, label_list: list[str] = VALID_LABELS) -> np.ndarray:
    """Lập ma trận nhầm lẫn."""
    matrix = np.zeros((len(label_list), len(label_list)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred, strict=False):
        matrix[true_label, pred_label] += 1
    return matrix


def compute_metrics_table(y_true: np.ndarray, y_pred: np.ndarray,
                          label_list: list[str] = VALID_LABELS) -> pd.DataFrame:
    """Tính precision, recall, F1 từng lớp, macro-F1 và accuracy."""
    rows = []
    f1_values = []
    for label_id, label in enumerate(label_list):
        true_positive = int(((y_true == label_id) & (y_pred == label_id)).sum())
        false_positive = int(((y_true != label_id) & (y_pred == label_id)).sum())
        false_negative = int(((y_true == label_id) & (y_pred != label_id)).sum())
        support = int((y_true == label_id).sum())

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0.0
        )
        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        f1_values.append(f1_score)
        rows.append(
            {
                "metric_scope": label,
                "precision": precision,
                "recall": recall,
                "f1": f1_score,
                "support": support,
            }
        )

    rows.append(
        {
            "metric_scope": "overall",
            "precision": np.nan,
            "recall": np.nan,
            "f1": float(np.mean(f1_values)),
            "support": int(len(y_true)),
            "accuracy": float((y_true == y_pred).mean()),
        }
    )
    return pd.DataFrame(rows)
