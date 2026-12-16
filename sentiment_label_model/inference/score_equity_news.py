"""Chấm sentiment cho các bài equity news (is_equity) của kho hiện tại bằng model E3
(`Model_Output/phobert_finetuned_ground_truth`, fine-tune PhoBERT). Nhận cả 2 loại model, đọc từ config.json:
3 nhãn negative / neutral / positive, hoặc 5 mức negative / neutral_negative / neutral / neutral_positive / positive
(model/finetune_phobert.py --labels 5).

Khác bản chấm cũ `score_corpus_phobert.py` (đã bỏ; chấm kho 126k cũ đã tách từ sẵn bằng VnCoreNLP):
- Đầu vào: bài có is_equity = True trong data_news/firm_extract/equity_news_articles.csv, nội dung lấy từ
  4 file data_news/clean/<trang>_clean.parquet (nối theo link).
- Tách câu + tách từ bằng underthesea (`sent_tokenize`, `word_tokenize(format="text")`, ra dạng
  "thị_trường chứng_khoán" như VnCoreNLP), chạy song song nhiều tiến trình.
- Văn bản chấm: nội dung như lúc huấn luyện E3; bài không có nội dung thì chấm sapo, không có sapo thì tiêu đề
  (cột text_source).
- Giữ nguyên cách chấm bài dài của bản cũ: chia bài thành các cửa sổ <= 256 token theo câu
  (`common.pack_sentences_by_length`), chấm từng cửa sổ, gộp xác suất theo số chữ của cửa sổ
  (`common.pool_chunks_by_weight`).

Đầu ra <out-dir>/article_scores_E3.parquet, theo thứ tự equity_news_articles.csv: article_id, link, domain_norm,
article_type, text_source, n_windows, prob_negative, prob_neutral, prob_positive, label,
net_sentiment_score (= prob_positive - prob_negative), content_hash (= sha1(title, description, content), cùng
công thức db/load_data.content_hashes). Kèm <out-dir>/scored_state.json: dấu vân tay model + cách chấm, dấu vân tay
đầu vào (kích thước + giờ sửa) của lần chấm gần nhất.
Model 5 mức: prob_neutral = tổng 3 mức trung tính, thêm cột prob_neutral_negative, prob_neutral_positive, level
(mức có xác suất lớn nhất, khoá web: positive / positive-neutral / neutral / neutral-negative / negative);
label = level gộp về 3 lớp; net_sentiment_score = prob_positive - prob_negative
+ 0.5 * (prob_neutral_positive - prob_neutral_negative). Đổi model 3 lớp -> 5 mức là đổi model: chấm lại cả kho.

5 chế độ (chạy từ gốc repo):

    .venv/bin/python sentiment_label_model/inference/score_equity_news.py               # cả kho (~3 giờ)
    .venv/bin/python sentiment_label_model/inference/score_equity_news.py --incremental # chỉ phần đổi (nút Cập nhật)
    .venv/bin/python sentiment_label_model/inference/score_equity_news.py --check       # sẵn sàng chấm phần đổi?
    .venv/bin/python sentiment_label_model/inference/score_equity_news.py --bootstrap   # 1 lần: thêm content_hash
    .venv/bin/python sentiment_label_model/inference/score_equity_news.py --only --equity-path EQ.csv \
        --articles NEW.parquet --state scored_state.json --out scores_new.parquet        # chỉ các bài này
    .venv/bin/python sentiment_label_model/inference/score_equity_news.py --limit 100 --out-dir /tmp/thu   # thử

- Cả kho: chạy theo phần (mặc định 5.000 bài / phần) vào <out-dir>/parts/, ghi file tạm rồi đổi tên; bị ngắt thì
  chạy lại sẽ bỏ qua phần đã có. Xong thì gộp, ghi file điểm + scored_state.json, xoá parts/.
- --incremental: khoá (article_id, content_hash) như INCREMENTAL của extract_firm.ipynb. Chấm bài is_equity mới
  hoặc đổi nội dung, bỏ dòng của bài không còn is_equity, các cột link / domain_norm / article_type lấy lại từ
  file equity hiện tại. Kết quả giống chạy cả kho (chỉ lệch số thực rất nhỏ do gom batch khác). Không có gì đổi
  thì không ghi lại file điểm. Model hoặc cách chấm khác lần trước thì dừng: chấm lại cả kho bằng tay.
  Dòng cuối "Chấm: ..." là tóm tắt cho web.
- --check: không nạp model, chỉ kiểm có model, file điểm có content_hash, scored_state.json khớp model + cách chấm.
  Mã thoát 0 = sẵn sàng.
- --only: cho nút Cập nhật chạy trên máy không có kho (GitHub Actions). Chỉ chấm các bài is_equity trong
  --equity-path (equity_news_articles.csv của riêng bài mới) + --articles (parquet bài sạch của chúng), ghi điểm
  (cùng cột file điểm) ra --out. Kiểm model + cách chấm với --state (scored_state.json của file điểm hiện có):
  khác thì dừng. Không đọc / ghi file điểm cả kho. Model ở chỗ khác thì đặt biến SENTIMENT_MODEL_PATH.
- --bootstrap: file điểm đã chấm cả kho trước khi có content_hash. Kiểm tập bài khớp kho hiện tại, chấm lại một
  mẫu (mặc định 300 bài) xem có ra đúng điểm cũ không, rồi thêm cột content_hash và ghi scored_state.json.
  Không chấm lại cả kho.

Bị dừng (Ctrl+C / nút Dừng): tắt các tiến trình tách từ, không ghi file điểm. Lỗi: mã thoát khác 0, dòng cuối là
lý do.

Nạp lên Neon: python db/load_data.py --scores data_news/sentiment/article_scores_E3.parquet --model-version E3-article
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SENTIMENT_DIR = ROOT / "sentiment_label_model"
# Máy chạy khác (GitHub Actions) đặt model ở chỗ khác: biến SENTIMENT_MODEL_PATH (tiến trình con thừa hưởng biến này)
MODEL_PATH = Path(os.environ.get("SENTIMENT_MODEL_PATH")
                  or SENTIMENT_DIR / "Model_Output" / "phobert_finetuned_ground_truth")
# Các file của model quyết định điểm (training_args.bin thì không)
MODEL_FILES = ("config.json", "model.safetensors", "vocab.txt", "bpe.codes", "added_tokens.json", "tokenizer_config.json")
EQUITY_PATH = ROOT / "data_news" / "firm_extract" / "equity_news_articles.csv"
CLEAN_DIR = ROOT / "data_news" / "clean"
CLEAN_SITES = ("vietstock", "stockbiz", "baodautu", "dantri")
OUT_DIR = ROOT / "data_news" / "sentiment"
OUT_NAME = "article_scores_E3.parquet"
STATE_NAME = "scored_state.json"
MODEL_VERSION = "E3-article"
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
ARTICLES_PER_WORKER = 200  # chấm phần đổi: ít bài thì ít tiến trình tách từ (mỗi tiến trình mất vài giây khởi động)
VERIFY_TOL = 1e-3  # --bootstrap: lệch xác suất tối đa giữa điểm cũ và điểm chấm lại của mẫu

# Dùng lại đúng hàm chia cửa sổ / gộp xác suất của model/common.py (nạp theo đường dẫn file: các script khác
# trong thư mục này còn import theo bố cục repo cũ News/Build_sentiment_label/...)
_spec = importlib.util.spec_from_file_location("sentiment_common", SENTIMENT_DIR / "model" / "common.py")
common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(common)
MAX_LENGTH, VALID_LABELS = common.MAX_LENGTH, common.VALID_LABELS
FINE_LABELS = common.FINE_LABELS

PROB_COLUMNS = ["prob_negative", "prob_neutral", "prob_positive"]
# Model 5 mức: prob_neutral = tổng 3 mức trung tính; thêm 2 mức nghiêng và cột level (khoá web, common.FINE_TO_LEVEL)
TILT_COLUMNS = ["prob_neutral_negative", "prob_neutral_positive"]
META_COLUMNS = ["link", "domain_norm", "article_type"]
# Mức cực (positive / negative) chỉ giữ khi điểm net_sentiment_score đủ lớn về độ lớn; yếu hơn thì lùi 1 bậc về mức
# nghiêng (positive-neutral / neutral-negative). Chặn trường hợp mức cực thắng argmax với xác suất thấp (xác suất
# trung tính bị chia ra 3 mức nên 1 mức cực 0,3-0,4 vẫn thắng) trong khi điểm gần 0 (vd bài cổ tức bằng cổ phiếu: -0,08).
STRONG_MIN = 0.30
LEVEL_TO_COARSE = {"positive": "positive", "positive-neutral": "neutral", "neutral": "neutral",
                   "neutral-negative": "neutral", "negative": "negative"}


@lru_cache(maxsize=None)
def model_labels() -> tuple[str, ...]:
    """Thứ tự nhãn của model (config.json id2label), không nạp model: 3 lớp VALID_LABELS hoặc 5 mức FINE_LABELS."""
    config_path = MODEL_PATH / "config.json"
    if not config_path.exists():
        return tuple(VALID_LABELS)
    id2label = json.loads(config_path.read_text(encoding="utf-8"))["id2label"]
    labels = [id2label[str(i)] for i in range(len(id2label))]
    if labels not in (VALID_LABELS, FINE_LABELS):
        raise SystemExit(f"Thứ tự nhãn của model {labels} không phải {VALID_LABELS} hay {FINE_LABELS}")
    return tuple(labels)


def is_fine() -> bool:
    return list(model_labels()) == FINE_LABELS


def part_columns() -> list[str]:
    return ["article_id", "link", "domain_norm", "article_type", "text_source", "n_windows", *PROB_COLUMNS,
            *(TILT_COLUMNS if is_fine() else [])]


def out_columns() -> list[str]:
    return [*part_columns(), "label", *(["level"] if is_fine() else []), "net_sentiment_score", "content_hash"]


def out_dtypes() -> dict[str, str]:
    """Kiểu cột của file điểm: --only không có bài nào vẫn ghi file rỗng đúng kiểu (không thành cột null)."""
    floats = [*PROB_COLUMNS, *(TILT_COLUMNS if is_fine() else []), "net_sentiment_score"]
    return {**{c: "str" for c in out_columns()}, "n_windows": "int64", **{c: "float64" for c in floats}}

_TOKENIZER = None


def _init_worker() -> None:
    global _TOKENIZER
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False, local_files_only=True)


def prepare_article(text: str) -> tuple[list[list[int]], list[int]]:
    """1 bài -> (input_ids của từng cửa sổ <= MAX_LENGTH token, số chữ của từng cửa sổ). Chạy trong tiến trình
    con: tách câu, tách từ, đo độ dài BPE từng câu, đóng gói câu thành cửa sổ, mã hoá cửa sổ."""
    from underthesea import sent_tokenize, word_tokenize

    sentences = []
    for sentence in sent_tokenize(text):
        segmented = " ".join(token for token in word_tokenize(sentence, format="text").split() if token.strip())
        if segmented:
            sentences.append(segmented)
    if not sentences:
        return [], []
    lengths = [len(ids) for ids in _TOKENIZER(sentences, add_special_tokens=False)["input_ids"]]
    windows = common.pack_sentences_by_length(sentences, lengths, MAX_LENGTH)
    input_ids = _TOKENIZER(windows, truncation=True, max_length=MAX_LENGTH)["input_ids"]
    return input_ids, [max(len(window.split(" ")), 1) for window in windows]


def choose_text(articles: pd.DataFrame) -> None:
    """Văn bản để chấm (cột text, text_source): nội dung, không có thì sapo, không có nữa thì tiêu đề."""
    for column in ("title", "description", "content"):
        articles[column] = articles[column].fillna("").str.strip()
    has_content, has_sapo = articles["content"].ne(""), articles["description"].ne("")
    articles["text_source"] = np.where(has_content, "content", np.where(has_sapo, "description", "title"))
    articles["text"] = articles["content"].where(has_content, articles["description"].where(has_sapo, articles["title"]))


def content_hashes(df: pd.DataFrame) -> list[str]:
    """sha1(title, description, content) - cùng công thức với db/load_data.content_hashes."""
    sep = "\x1f"
    return [hashlib.sha1(f"{t}{sep}{d}{sep}{c}".encode("utf-8")).hexdigest()
            for t, d, c in zip(df["title"].fillna(""), df["description"].fillna(""), df["content"].fillna(""))]


def clean_files(clean_dir: Path) -> list[Path]:
    return [clean_dir / f"{site}_clean.parquet" for site in CLEAN_SITES]


def load_articles(limit: int | None, equity_path: Path, text_files: list[Path]) -> pd.DataFrame:
    """Bài is_equity theo thứ tự equity_news_articles.csv, kèm văn bản để chấm, text_source và content_hash."""
    equity = pd.read_csv(equity_path, encoding="utf-8-sig", dtype=str, keep_default_na=False,
                         usecols=["article_id", "link", "domain_norm", "article_type", "is_equity"])
    equity = equity[equity["is_equity"].eq("True")].drop(columns="is_equity").reset_index(drop=True)
    if limit:
        equity = equity.groupby("domain_norm", sort=False).head(limit).reset_index(drop=True)
    links = set(equity["link"])
    texts = []
    for path in text_files:
        frame = pd.read_parquet(path, columns=["link", "title", "description", "content"])
        texts.append(frame[frame["link"].isin(links)])
    texts = pd.concat(texts, ignore_index=True).drop_duplicates("link")
    articles = equity.merge(texts, on="link", how="left", validate="one_to_one")
    articles["link"] = articles["link"].astype(equity["link"].dtype)  # nối với parquet làm cột thành object
    missing = articles["title"].isna()
    if missing.any():
        raise SystemExit(f"{int(missing.sum()):,} bài is_equity không có trong {', '.join(rel(p) for p in text_files)}: "
                         "chạy lại extract_firm")
    articles["content_hash"] = content_hashes(articles)
    choose_text(articles)
    return articles.drop(columns=["title", "description", "content"])


# ---------------------------------------------------------------- dấu vân tay + trạng thái


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


@lru_cache(maxsize=None)
def model_fingerprint() -> str:
    digest = hashlib.sha1()
    for name in MODEL_FILES:
        path = MODEL_PATH / name
        if not path.exists():
            continue
        digest.update(name.encode() + b"\0")
        with open(path, "rb") as fh:
            while block := fh.read(1 << 20):
                digest.update(block)
    return digest.hexdigest()


def method_fingerprint() -> str:
    """Cách chấm: độ dài cửa sổ, thứ tự nhãn, bản underthesea, mã của các hàm chọn văn bản / tách / gộp."""
    parts = [f"MAX_LENGTH={MAX_LENGTH}", f"VALID_LABELS={VALID_LABELS}",
             f"underthesea={metadata.version('underthesea')}",
             *(inspect.getsource(fn) for fn in (choose_text, prepare_article, common.pack_sentences_by_length,
                                                 common.pool_chunks_by_weight))]
    if is_fine():  # model 3 lớp: giữ nguyên dấu vân tay cũ, không phải chấm lại cả kho
        parts += [f"FINE_LABELS={FINE_LABELS}", f"FINE_TO_LEVEL={common.FINE_TO_LEVEL}",
                  inspect.getsource(pooled_columns), inspect.getsource(finalize)]
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()


def inputs_fingerprint(equity_path: Path, clean_dir: Path) -> dict[str, list[int]]:
    """Kích thước + giờ sửa của file equity và 4 file sạch."""
    out = {}
    for path in [equity_path, *clean_files(clean_dir)]:
        stat = path.stat()
        out[rel(path)] = [stat.st_size, stat.st_mtime_ns]
    return out


def read_state(out_dir: Path) -> dict | None:
    path = out_dir / STATE_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_state(out_dir: Path, model_version: str, n_articles: int, inputs: dict) -> None:
    state = {"model": model_fingerprint(), "model_version": model_version, "method": method_fingerprint(),
             "inputs": inputs, "scores_file": rel(out_dir / OUT_NAME), "n_articles": n_articles,
             "at": datetime.now(TZ).isoformat(timespec="seconds")}
    path = out_dir / STATE_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def write_scores(out_dir: Path, scores: pd.DataFrame) -> Path:
    out_path = out_dir / OUT_NAME
    tmp = out_path.with_name(out_path.name + ".tmp")
    scores[out_columns()].to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    return out_path


def readiness(out_dir: Path, model_version: str) -> list[str]:
    """Lý do chưa chấm phần đổi được (rỗng = sẵn sàng)."""
    import pyarrow.parquet as pq

    if not (MODEL_PATH / "model.safetensors").exists():
        return [f"không thấy model {rel(MODEL_PATH)}"]
    out_path, state = out_dir / OUT_NAME, read_state(out_dir)
    if not out_path.exists():
        return [f"chưa có {rel(out_path)}: chấm cả kho 1 lần (~3 giờ)"]
    if "content_hash" not in pq.read_schema(out_path).names or state is None:
        return [f"{rel(out_path)} chưa có content_hash / {STATE_NAME}: chạy --bootstrap 1 lần"]
    return check_state(state, model_version)


def check_state(state: dict, model_version: str) -> list[str]:
    """Model + cách chấm hiện tại có khớp state của file điểm không (rỗng = khớp)."""
    if not (MODEL_PATH / "model.safetensors").exists():
        return [f"không thấy model {rel(MODEL_PATH)}"]
    problems = []
    if state.get("model_version") != model_version:
        problems.append(f"file điểm là của model_version {state.get('model_version')}, không phải {model_version}")
    if state.get("model") != model_fingerprint():
        problems.append("model khác lần chấm trước")
    if state.get("method") != method_fingerprint():
        problems.append("cách chấm (mã chọn văn bản / tách từ / gộp xác suất, bản underthesea) khác lần chấm trước")
    if problems:
        problems.append("không chấm phần mới được: chấm lại cả kho bằng tay (~3 giờ, không có --incremental / --only), "
                        "đổi model_version nếu là model mới và đặt app_settings.active_model_version, rồi bấm Cập nhật lại")
    return problems


# ---------------------------------------------------------------- chấm


def load_model(device_name: str = "auto"):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True).to(device).eval()
    labels = list(model_labels())
    if model.config.num_labels != len(labels) or [model.config.id2label[i] for i in range(len(labels))] != labels:
        raise SystemExit(f"Thứ tự nhãn của model {model.config.id2label} khác {labels}")
    return model, device, tokenizer.pad_token_id


def score_windows(windows: list[list[int]], model, device, batch_size: int, pad_id: int) -> np.ndarray:
    """Xác suất theo model_labels() của từng cửa sổ; xếp theo độ dài để giảm padding.

    Chấm từ cửa sổ DÀI nhất trước: batch đầu cấp phát khối bộ nhớ lớn nhất, các batch sau ngắn hơn dùng lại khối đó.
    Xếp tăng dần thì mỗi batch lại cần khối to hơn khối đã giữ, bộ nhớ đệm của PyTorch phình dần. Trên Windows (WDDM)
    cấp phát không báo hết VRAM mà tràn sang RAM thường, nên chấm chậm khoảng 40 lần (đo 12/12/2026 trên RTX 5060:
    ~5 cửa sổ/giây thay vì ~180)."""
    import torch

    order = np.argsort([-len(ids) for ids in windows], kind="stable")
    probs = np.zeros((len(windows), len(model_labels())), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch = [windows[i] for i in order[start:start + batch_size]]
            width = max(len(ids) for ids in batch)
            ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, seq in enumerate(batch):
                ids[row, :len(seq)] = torch.tensor(seq)
                mask[row, :len(seq)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            probs[order[start:start + batch_size]] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return probs


def pooled_columns(pooled: np.ndarray) -> dict[str, np.ndarray]:
    """Xác suất cả bài theo model_labels() -> cột của file điểm. Model 5 mức: prob_neutral = tổng 3 mức trung
    tính, thêm prob_neutral_negative / prob_neutral_positive."""
    if not is_fine():
        return {column: pooled[:, i] for i, column in enumerate(PROB_COLUMNS)}
    p = {label: pooled[:, i] for i, label in enumerate(FINE_LABELS)}
    return {"prob_negative": p["negative"],
            "prob_neutral": p["neutral_negative"] + p["neutral"] + p["neutral_positive"],
            "prob_positive": p["positive"],
            "prob_neutral_negative": p["neutral_negative"], "prob_neutral_positive": p["neutral_positive"]}


def part_path(parts_dir: Path, start: int, end: int) -> Path:
    return parts_dir / f"part_{start:06d}_{end - 1:06d}.parquet"


def score_frame(articles: pd.DataFrame, model, device, pad_id: int, workers: int, batch_size: int,
                part_size: int, parts_dir: Path | None = None) -> pd.DataFrame:
    """Chấm các bài, giữ thứ tự -> part_columns() (bài không có chữ nào: xác suất NaN). parts_dir: ghi từng phần ra
    đĩa, chạy lại thì bỏ qua phần đã có; không có thì giữ trong bộ nhớ."""
    n = len(articles)
    bounds = [(s, min(s + part_size, n)) for s in range(0, n, part_size)]
    if parts_dir is not None:
        parts_dir.mkdir(parents=True, exist_ok=True)
        pending = [(s, e) for s, e in bounds if not part_path(parts_dir, s, e).exists()]
        print(f"{len(bounds)} phần; đã có {len(bounds) - len(pending)}, cần chạy {len(pending)}", flush=True)
    else:
        pending = bounds
    in_memory: dict[tuple[int, int], pd.DataFrame] = {}
    total = sum(e - s for s, e in pending)
    started, done_articles = time.perf_counter(), 0
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) if pending else None
    try:
        submit = lambda s, e: pool.map(prepare_article, articles["text"].iloc[s:e].tolist(), chunksize=16)
        queued = submit(*pending[0]) if pending else None
        for k, (s, e) in enumerate(pending):
            prepared = list(queued)
            queued = submit(*pending[k + 1]) if k + 1 < len(pending) else None  # tách từ phần sau trong lúc chấm
            windows = [ids for article_windows, _ in prepared for ids in article_windows]
            weights = np.array([w for _, article_weights in prepared for w in article_weights], dtype=np.float64)
            doc_index = np.repeat(np.arange(e - s), [len(article_windows) for article_windows, _ in prepared])
            probs = (score_windows(windows, model, device, batch_size, pad_id) if windows
                     else np.zeros((0, len(model_labels())), dtype=np.float32))
            pooled = common.pool_chunks_by_weight(probs, doc_index, weights, e - s)

            part = articles.iloc[s:e][["article_id", *META_COLUMNS, "text_source"]].copy()
            part["n_windows"] = [len(article_windows) for article_windows, _ in prepared]
            for column, values in pooled_columns(pooled).items():
                part[column] = values
            if parts_dir is not None:
                path = part_path(parts_dir, s, e)
                tmp = path.with_name(path.name + ".tmp")
                part[part_columns()].to_parquet(tmp, index=False)
                os.replace(tmp, path)
            else:
                in_memory[(s, e)] = part[part_columns()]
            done_articles += e - s
            elapsed = time.perf_counter() - started
            remaining = (total - done_articles) * elapsed / done_articles
            print(f"[{k + 1}/{len(pending)}] {e - s:,} bài, {len(windows):,} cửa sổ "
                  f"({elapsed / 60:.1f} phút, còn ~{remaining / 60:.0f} phút)", flush=True)
    except KeyboardInterrupt:
        if pool is not None:
            for proc in list((pool._processes or {}).values()):
                proc.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
        raise SystemExit("Đã dừng (Ctrl+C): chưa ghi file điểm")
    if pool is not None:
        pool.shutdown()
    if parts_dir is not None:
        parts = [pd.read_parquet(part_path(parts_dir, s, e)) for s, e in bounds]
    else:
        parts = [in_memory[b] for b in bounds]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=part_columns())


def finalize(scores: pd.DataFrame) -> pd.DataFrame:
    """Thêm label + net_sentiment_score (model 5 mức: thêm level).

    Model 3 lớp: label = xác suất lớn nhất, net = P(positive) - P(negative).
    Model 5 mức: level = mức có xác suất lớn nhất trong 5 mức (khoá web), label = level gộp về 3 lớp,
    net = P(positive) - P(negative) + 0.5 * (P(neutral_positive) - P(neutral_negative)) (cùng công thức cột score
    trên Neon). Mức cực có |net| < STRONG_MIN thì lùi 1 bậc về mức nghiêng (label tính lại từ level đã lùi)."""
    if not is_fine():
        probs = scores[PROB_COLUMNS].to_numpy()
        scores["label"] = [VALID_LABELS[i] for i in probs.argmax(axis=1)] if len(scores) else []
        scores["net_sentiment_score"] = scores["prob_positive"] - scores["prob_negative"]
        return scores
    neutral_pure = scores["prob_neutral"] - scores["prob_neutral_negative"] - scores["prob_neutral_positive"]
    fine = np.column_stack([scores["prob_negative"], scores["prob_neutral_negative"], neutral_pure,
                            scores["prob_neutral_positive"], scores["prob_positive"]]).astype(np.float64)
    picked = [FINE_LABELS[i] for i in fine.argmax(axis=1)] if len(scores) else []
    scores["net_sentiment_score"] = (scores["prob_positive"] - scores["prob_negative"]
                                     + 0.5 * (scores["prob_neutral_positive"] - scores["prob_neutral_negative"]))
    level = pd.Series([common.FINE_TO_LEVEL[label] for label in picked], index=scores.index, dtype="object")
    net = scores["net_sentiment_score"]
    level[(level == "positive") & (net < STRONG_MIN)] = "positive-neutral"
    level[(level == "negative") & (net > -STRONG_MIN)] = "neutral-negative"
    scores["level"] = level
    scores["label"] = level.map(LEVEL_TO_COARSE)
    return scores


def same_scores(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Cùng dòng, cùng thứ tự, cùng giá trị (không so kiểu cột: str / object)."""
    columns = out_columns()
    if len(a) != len(b) or not set(columns) <= set(a.columns) & set(b.columns):
        return False
    a, b = a[columns].reset_index(drop=True), b[columns].reset_index(drop=True)
    return all(np.array_equal(a[c].to_numpy(object), b[c].to_numpy(object)) for c in columns)


def label_counts(scores: pd.DataFrame) -> str:
    counts = scores["label"].value_counts()
    names = {"positive": "tích cực", "neutral": "trung tính", "negative": "tiêu cực"}
    return " · ".join(f"{names[label]} {int(counts.get(label, 0)):,}" for label in ("positive", "neutral", "negative"))


# ---------------------------------------------------------------- 4 chế độ


def run_full(args) -> None:
    inputs = inputs_fingerprint(args.equity_path, args.clean_dir)
    model, device, pad_id = load_model(args.device)
    print(f"Model {MODEL_PATH.name} trên {device}, {args.workers} tiến trình tách từ", flush=True)
    articles = load_articles(args.limit, args.equity_path, clean_files(args.clean_dir))
    print(f"{len(articles):,} bài is_equity; văn bản chấm: {articles['text_source'].value_counts().to_dict()}", flush=True)
    parts_dir = args.out_dir / "parts"
    scores = score_frame(articles, model, device, pad_id, args.workers, args.batch_size, args.part_size, parts_dir)
    if scores["article_id"].tolist() != articles["article_id"].tolist():
        raise SystemExit(f"Các phần trong {parts_dir} không khớp danh sách bài (kho / extract_firm đã đổi?): "
                         "chuyển parts/ vào Thùng rác rồi chạy lại")
    scores["content_hash"] = articles["content_hash"].to_numpy()
    no_text = scores["prob_positive"].isna()
    scores = finalize(scores[~no_text].reset_index(drop=True))
    out_path = write_scores(args.out_dir, scores)
    write_state(args.out_dir, args.model_version, len(scores), inputs)
    shutil.rmtree(parts_dir)

    print(f"\n{out_path}: {len(scores):,} bài ({int(no_text.sum())} bài không có chữ nào để chấm bị bỏ); đã xoá {parts_dir}")
    print(pd.crosstab(scores["domain_norm"], scores["label"], margins=True).to_string())
    print(scores.groupby("article_type")["net_sentiment_score"].describe().round(3).to_string())


def run_incremental(args) -> None:
    problems = readiness(args.out_dir, args.model_version)
    if problems:
        raise SystemExit("Chưa chấm được: " + "; ".join(problems))
    state = read_state(args.out_dir)
    inputs = inputs_fingerprint(args.equity_path, args.clean_dir)
    if state.get("inputs") == inputs:
        print(f"Chấm: không đổi (file equity + kho sạch giống lần chấm {state.get('at')})")
        return

    old = pd.read_parquet(args.out_dir / OUT_NAME)
    articles = load_articles(None, args.equity_path, clean_files(args.clean_dir))
    old_hash = dict(zip(old["article_id"], old["content_hash"]))
    current = set(articles["article_id"])
    in_old = articles["article_id"].isin(old_hash.keys())
    unchanged = articles["article_id"].map(old_hash).eq(articles["content_hash"]) & in_old
    empty = articles["text"].eq("")  # không có chữ nào: không chấm, không có dòng trong file điểm (như chạy cả kho)
    is_new, changed = ~in_old & ~empty, in_old & ~unchanged
    todo = articles[~unchanged & ~empty].reset_index(drop=True)
    removed = old.loc[~old["article_id"].isin(current), "article_id"]
    n_empty = int((~unchanged & empty).sum())
    print(f"{len(articles):,} bài is_equity; chấm {len(todo):,} ({int(is_new.sum()):,} mới, {int(changed.sum()):,} "
          f"đổi nội dung); bỏ {len(removed):,} bài không còn is_equity; {n_empty} bài không có chữ", flush=True)

    fresh = pd.DataFrame(columns=part_columns())
    if len(todo):
        workers = max(1, min(args.workers, math.ceil(len(todo) / ARTICLES_PER_WORKER)))
        model, device, pad_id = load_model(args.device)
        print(f"Model {MODEL_PATH.name} trên {device}, {workers} tiến trình tách từ", flush=True)
        fresh = score_frame(todo, model, device, pad_id, workers, args.batch_size, args.part_size)
    if fresh["article_id"].tolist() != todo["article_id"].tolist():
        raise SystemExit("Kết quả chấm không khớp danh sách bài cần chấm")
    fresh["content_hash"] = todo["content_hash"].to_numpy()
    no_text = fresh["prob_positive"].isna()
    fresh = finalize(fresh[~no_text].reset_index(drop=True))

    keep = old[old["article_id"].isin(articles.loc[unchanged, "article_id"])]
    score_columns = [c for c in out_columns() if c not in META_COLUMNS]
    # Không ghép khung rỗng (cột object) để giữ kiểu số của cột xác suất
    merged = pd.concat([frame[score_columns] for frame in (keep, fresh) if len(frame)] or [keep[score_columns]],
                       ignore_index=True)
    scores = articles[["article_id", *META_COLUMNS]].merge(merged, on="article_id", how="inner", validate="one_to_one")
    scores = scores[out_columns()]

    n_empty += int(no_text.sum())
    extra = f", {n_empty} bài không có chữ (không chấm)" if n_empty else ""
    summary = (f"Chấm: {int(is_new.sum()):,} bài mới, {int(changed.sum()):,} đổi nội dung, {len(removed):,} bỏ{extra}"
               + (f" | {label_counts(fresh)}" if len(fresh) else ""))
    if same_scores(scores, old):
        print("File điểm không đổi: không ghi lại")
    else:
        out_path = write_scores(args.out_dir, scores)
        print(f"{rel(out_path)}: {len(scores):,} bài (trước {len(old):,})")
    write_state(args.out_dir, args.model_version, len(scores), inputs)
    print(summary)


def run_check(args) -> None:
    problems = readiness(args.out_dir, args.model_version)
    if problems:
        raise SystemExit("Chưa sẵn sàng: " + "; ".join(problems))
    state = read_state(args.out_dir)
    same = state.get("inputs") == inputs_fingerprint(args.equity_path, args.clean_dir)
    print(f"Sẵn sàng: {state.get('n_articles'):,} bài đã chấm ({state.get('model_version')}, {state.get('at')}); "
          + ("đầu vào không đổi" if same else "đầu vào đã đổi, --incremental sẽ chấm phần mới"))


def run_bootstrap(args) -> None:
    out_path = args.out_dir / OUT_NAME
    if not out_path.exists():
        raise SystemExit(f"Chưa có {rel(out_path)}: chấm cả kho (bỏ --bootstrap)")
    if read_state(args.out_dir) is not None:
        raise SystemExit(f"Đã có {rel(args.out_dir / STATE_NAME)}: không cần bootstrap")
    inputs = inputs_fingerprint(args.equity_path, args.clean_dir)
    scored_at = out_path.stat().st_mtime_ns
    newer = [path for path, (_, mtime) in inputs.items() if mtime >= scored_at]
    if newer:
        raise SystemExit(f"{', '.join(newer)} sửa sau lúc ghi file điểm: không bootstrap được, chấm lại cả kho")

    old = pd.read_parquet(out_path)
    if "content_hash" in old.columns:
        raise SystemExit(f"{rel(out_path)} đã có content_hash")
    articles = load_articles(None, args.equity_path, clean_files(args.clean_dir)).set_index("article_id")
    extra = set(old["article_id"]) - set(articles.index)
    missing = articles.index.difference(pd.Index(old["article_id"]))
    with_text = [a for a in missing if articles.at[a, "text"] != ""]
    if extra or with_text:
        raise SystemExit(f"Tập bài khác kho hiện tại ({len(extra):,} bài thừa, {len(with_text):,} bài equity có chữ "
                         "chưa chấm): không bootstrap được, chấm lại cả kho")
    current = articles.loc[old["article_id"]]
    for column in [*META_COLUMNS, "text_source"]:
        diff = int((current[column].to_numpy() != old[column].to_numpy()).sum())
        if diff:
            raise SystemExit(f"{diff:,} bài có {column} khác file điểm: không bootstrap được, chấm lại cả kho")
    print(f"Tập bài khớp: {len(old):,} bài ({len(missing):,} bài is_equity không có chữ)", flush=True)

    sample = old.sample(n=min(args.sample, len(old)), random_state=0).reset_index(drop=True)
    if len(sample):
        model, device, pad_id = load_model(args.device)
        workers = max(1, min(args.workers, math.ceil(len(sample) / ARTICLES_PER_WORKER)))
        print(f"Chấm lại mẫu {len(sample):,} bài trên {device} để so với điểm cũ...", flush=True)
        rescored = score_frame(articles.loc[sample["article_id"]].reset_index(), model, device, pad_id, workers,
                               args.batch_size, args.part_size)
        delta = np.abs(rescored[PROB_COLUMNS].to_numpy(np.float64) - sample[PROB_COLUMNS].to_numpy(np.float64))
        max_delta = float(np.nanmax(delta)) if delta.size else 0.0
        label_diff = int((finalize(rescored)["label"].to_numpy() != sample["label"].to_numpy()).sum())
        print(f"Mẫu: lệch xác suất lớn nhất {max_delta:.2e}, {label_diff} bài khác nhãn", flush=True)
        if not max_delta < VERIFY_TOL or label_diff:
            raise SystemExit(f"Điểm chấm lại khác điểm cũ (lệch {max_delta:.2e}, {label_diff} nhãn): kho, model hoặc "
                             "cách chấm đã đổi từ lần chấm cả kho - không bootstrap được, chấm lại cả kho")

    old["content_hash"] = current["content_hash"].to_numpy()
    write_scores(args.out_dir, old)
    write_state(args.out_dir, args.model_version, len(old), inputs)
    print(f"Đã thêm content_hash vào {rel(out_path)} và ghi {rel(args.out_dir / STATE_NAME)}")


def run_only(args) -> None:
    """Chấm riêng các bài được truyền vào (nút Cập nhật trên máy không có kho): không đọc / ghi file điểm cả kho."""
    state_path = Path(args.state)
    if not state_path.exists():
        raise SystemExit(f"Chưa chấm được: không thấy {state_path} (scored_state.json của file điểm hiện có)")
    problems = check_state(json.loads(state_path.read_text(encoding="utf-8")), args.model_version)
    if problems:
        raise SystemExit("Chưa chấm được: " + "; ".join(problems))
    articles = load_articles(None, args.equity_path, args.articles)
    empty = articles["text"].eq("")
    todo = articles[~empty].reset_index(drop=True)
    print(f"{len(articles):,} bài is_equity; chấm {len(todo):,}, {int(empty.sum())} bài không có chữ", flush=True)

    fresh = pd.DataFrame(columns=part_columns())
    if len(todo):
        workers = max(1, min(args.workers, math.ceil(len(todo) / ARTICLES_PER_WORKER)))
        model, device, pad_id = load_model(args.device)
        print(f"Model {MODEL_PATH.name} trên {device}, {workers} tiến trình tách từ", flush=True)
        fresh = score_frame(todo, model, device, pad_id, workers, args.batch_size, args.part_size)
    if fresh["article_id"].tolist() != todo["article_id"].tolist():
        raise SystemExit("Kết quả chấm không khớp danh sách bài cần chấm")
    fresh["content_hash"] = todo["content_hash"].to_numpy()
    no_text = fresh["prob_positive"].isna()
    fresh = finalize(fresh[~no_text].reset_index(drop=True))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    fresh[out_columns()].astype(out_dtypes()).to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    n_empty = int(empty.sum() + no_text.sum())
    print(f"{rel(out_path)}: {len(fresh):,} bài")
    print(f"Chấm: {len(fresh):,} bài" + (f", {n_empty} bài không có chữ (không chấm)" if n_empty else "")
          + (f" | {label_counts(fresh)}" if len(fresh) else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--incremental", action="store_true", help="chỉ chấm bài mới / đổi nội dung (nút Cập nhật)")
    mode.add_argument("--check", action="store_true", help="kiểm sẵn sàng chấm phần đổi, không nạp model")
    mode.add_argument("--bootstrap", action="store_true", help="1 lần: thêm content_hash + scored_state.json")
    mode.add_argument("--only", action="store_true",
                      help="chỉ chấm các bài trong --equity-path + --articles, ghi ra --out (cần --state)")
    parser.add_argument("--limit", type=int, default=None, help="chấm cả kho: thử N bài is_equity đầu mỗi trang")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--model-version", default=MODEL_VERSION, help="tên model ghi trong scored_state.json")
    parser.add_argument("--part-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--sample", type=int, default=300, help="--bootstrap: số bài chấm lại để so với điểm cũ")
    parser.add_argument("--equity-path", type=Path, default=EQUITY_PATH, help="để thử trên bản chép")
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR, help="để thử trên bản chép")
    parser.add_argument("--articles", type=Path, nargs="+", help="--only: file parquet bài sạch (link, title, description, content)")
    parser.add_argument("--state", type=Path, help="--only: scored_state.json của file điểm hiện có (kiểm model)")
    parser.add_argument("--out", type=Path, help="--only: file parquet điểm của riêng các bài này")
    args = parser.parse_args()
    if args.limit and (args.incremental or args.check or args.bootstrap or args.only):
        parser.error("--limit chỉ dùng khi chấm cả kho")
    if args.only and not (args.articles and args.state and args.out):
        parser.error("--only cần --articles, --state và --out (và --equity-path của các bài này)")
    if not args.only:  # --only không đụng data_news/
        args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.only:
            run_only(args)
        elif args.incremental:
            run_incremental(args)
        elif args.check:
            run_check(args)
        elif args.bootstrap:
            run_bootstrap(args)
        else:
            run_full(args)
    except KeyboardInterrupt:
        raise SystemExit("Đã dừng (Ctrl+C): chưa ghi file điểm") from None


if __name__ == "__main__":
    main()
