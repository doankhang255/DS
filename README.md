# FinNews Tracker

An end-to-end system that collects Vietnamese financial news and analyses its sentiment for each listed company.
Course project for IT4142E – Introduction to Data Science, Group 13.

The problem: for each financial news article, determine (a) whether it is news about a listed company, (b) which company,
and (c) whether it is positive or negative, strongly or mildly, for that company; then aggregate the results by ticker and
by day so that users can look them up. The project does not study the effect of news on stock prices, does not forecast
prices and does not give investment advice.

| Data size (articles published from 01/2010 to the end of 2025) | Count |
|---|---:|
| Articles in the corpus, from 4 sites | 412,114 |
| Company-related news (equity news), all with a sentiment score | 257,619 |
| Company news: articles with exactly one subject company | 194,409 |
| Article–ticker pairs | 971,432 |
| Tickers in the company catalogue | 1,945 |
| Hand-labelled articles used to train the model (published 2010–2025) | 2,031 |

All figures in this file come from the report and only count articles published up to the end of 2025. Articles published
from 01/2026 onwards, and articles collected through the Update button, only go through the processing steps; they are not
used for training.

## Data flow

```
Crawl  ->  Clean  ->  Tag companies, filter equity news  ->  Score sentiment  ->  Neon + R2  ->  API + web
                  (the Update button re-runs this chain for new articles on GitHub Actions)
```

| Step | Folder | Report chapter |
|---|---|---|
| 1. Data collection | `Crawler/` | III |
| 2. Data cleaning | `EDA_clean/` | IV |
| 3. Company tagging and equity news filtering | `Firm_extractor/` | V |
| 4. Sentiment model and scoring | `sentiment_label_model/` | VI |
| 5. Data storage | `db/` | VII |
| 6. Automatic updates | `pipeline/`, `.github/workflows/update.yml` | VIII |
| 7. Backend and web interface | `app/backend/`, `app/web/` | IX |

Every step uses the same article key: the first 16 characters of the SHA1 hash of the article's link. A SHA1 hash of the
title, lead and content tells whether an article has changed, so later steps only need to process new articles.

### 1. Data collection

Each site has its own crawler and one raw file; downloading pages, handling errors and saving files are shared in
`news_common.py`.

| Site | Crawler | Earliest article | Raw articles | After cleaning |
|---|---|---|---:|---:|
| Vietstock | `crawl_vietstock.py` | 01/2010 | 162,947 | 162,698 |
| Dân trí | `crawl_dantri.py` | 01/2010 | 104,922 | 104,897 |
| Stockbiz | `crawl_stockbiz.py` | 09/2021 | 100,386 | 100,277 |
| Báo Đầu tư | `crawl_baodautu.py` | 08/2012 | 44,273 | 44,242 |

### 2. Data cleaning

`clean_content.ipynb` cleans each site separately; sites are never merged. Common rules: drop articles without a
publication date, normalise Unicode to NFC, cut source prefixes, remove "You may be interested in" boxes, and remove
reposted articles (identical content within 3 days). Each site also has its own rules. Author and source signature lines
are recognised when they repeat in at least 15 articles. The whole step drops only 414 articles (about 0.10%); most of the
work is editing text.

### 3. Company tagging and equity news filtering

- `call_firm_extractor.py`: finds tickers, company names, former names, brand names and short names in each article, using
  the catalogue of 1,945 tickers; handles tickers that coincide with abbreviations, subsidiaries, and tickers reassigned
  over time.
- `extract_firm.ipynb`: runs the tagger on the 4 sites, then puts each article into exactly one of 6 types.
- `subject_rule.py`: links each article to only one subject company. When two tickers both qualify, it keeps one or drops
  both. The team tested this rule on 210 articles read by the team (two samples of 110 and 100): it keeps the right company
  in about 70% of articles, picks the wrong company in 1–3% and misses about 10%.

| Article type | Articles |
|---|---:|
| Company news (equity) | 194,409 |
| Market and roundup news (equity) | 63,210 |
| Other news | 41,897 |
| No listed company | 112,269 |
| Advertisement | 328 |
| Empty content | 1 |

### 4. Five-level sentiment model

The five levels are positive, slightly positive, neutral, slightly negative and negative.

- **Hand-labelled set:** 2,031 articles taken from the project's corpus, published from 2010 to 2025. Three annotators
  worked independently, each labelling all 2,031 articles. The final label is the majority vote; articles with three
  different labels are adjudicated.
- **E1, domain-adaptive pretraining (DAPT)** (`pretrain/`): PhoBERT-base-v2 continues pretraining on 255,508 equity
  articles, with the labelled articles removed; 3 epochs.
- **E3, full fine-tuning** (`model/`): adds a five-level classification head; 5 epochs, batch 16, learning rate 2e-5,
  class-weighted loss. Long articles are cut into windows of at most 256 tokens without cutting a sentence.
- **Scoring** (`inference/`): scores 257,619 equity articles. The continuous score lies between −1 and +1:
  `s = P(positive) − P(negative) + 0.5 × (P(slightly positive) − P(slightly negative))`.

| Measurement (five levels) | Result |
|---|---:|
| Macro-F1, 5-fold cross-validation on 2,031 articles | 0.671 |
| Accuracy, same measurement | 0.691 |
| Macro-F1 on the Holdout set (610 articles) | 0.660 |

#### Additional experiments (Section 6.9 of the report)

The code is in `improve/`, files `e3_*.py`. All experiments share one fixed split: a Tune set of 1,421 articles, used to
choose configurations by 5-fold cross-validation, and a Holdout set of 610 articles, scored once and never used for
selection.

| Question | Script | Result (five-level macro-F1) |
|---|---|---|
| Do the learning rate and number of epochs matter? | `e3_lr_sweep.py`, `e3_holdout_eval.py`, `e3_plot_sweep.py` | 8 configurations (DAPT or original PhoBERT × 4 learning rates): cross-validation 0.635–0.662, Holdout 0.646–0.683; not sensitive to hyperparameters |
| Does E1 (DAPT) help? | `e3_holdout_eval.py` | Better than the original PhoBERT at all 4 learning rates, by +0.002 to +0.027 on Holdout; not statistically significant |
| How much better is PhoBERT than a classical model? | `e3_baseline_tfidf.py` | TF-IDF + logistic regression: cross-validation 0.620, Holdout 0.647; always predicting the majority class: Holdout 0.100 |
| Ensembling PhoBERT with TF-IDF? | `e3_ensemble.py` | Cross-validation 0.672, Holdout 0.679 |
| Where are the errors? | `e3_error_analysis.py` | On the 610 Holdout articles: both right on 352, only PhoBERT right on 63, only TF-IDF right on 56, both wrong on 139 |
| Would more labels help? | `e3_learning_curve.py` | Holdout 0.643 with 50% of Tune, 0.679 with 75%, 0.665 with 100%: the curve seems to flatten from about 1,000 articles |
| Removing the effect of the class weights? | `e3_calibration.py` | Holdout rises from 0.665 to 0.681 |

The ensemble, error-analysis, label-amount and class-weight rows use the DAPT configuration with learning rate 1e-5.
Conclusion: the main limit lies in label consistency rather than in the model. The running order, and which script produces
which table, are in [E3_THI_NGHIEM_BO_SUNG.md](sentiment_label_model/improve/E3_THI_NGHIEM_BO_SUNG.md) (in Vietnamese).

### 5. Data storage

- **Neon (PostgreSQL):** articles, companies, article–ticker pairs, sentiment scores and run status. The schema is in
  `db/schema.sql`; `db/load_data.py` loads the data in one transaction.
- **Cloudflare R2:** article content and leads, one parquet file per site per month (`db/push_content.py`); the model and
  the state used by the Update button (`db/push_state.py`).

### 6. Automatic updates

The Update button on the web page triggers a GitHub Actions workflow that runs `pipeline/online.py` in 7 steps: prepare,
crawl, clean, extract, score, r2, neon. Each run only processes new articles and takes about 10–20 minutes. The extract and
score steps only run if the rules and the model match the fingerprints stored on R2, so the corpus never mixes results of
two rule sets.

### 7. Backend and web interface

- `app/backend/`: a FastAPI API that only reads Neon (and reads the lead from R2 when a single article is opened).
- `app/web/`: plain HTML, CSS and JavaScript, with four main pages: home, news, rankings and company. The interface is in
  Vietnamese.
- The ranking score of a ticker is a Bayesian average of its article scores:
  `rank_score = (Σ s + k × m) / (n + k)`, with `k = 2`, where `n` is the number of scored articles of the ticker and `m` is
  the mean score of all scored articles of all tickers in the same window.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt                 # crawling, cleaning, tagging, model, data loading
pip install -r app/backend/requirements.txt     # backend and web
```

All commands below are run from the project root folder.

The source code does not include the data, the model checkpoints or the connection keys. Running every step requires:

| File | Used for |
|---|---|
| `data_news/vn_stock_symbols.csv` | catalogue of tickers and company names, for the tagging step |
| `data_news/name_history.csv`, `data_news/subsidiary_names.csv` | renaming history and subsidiary names, for the tagging step |
| `data_news/GT_final_ver2.csv` | the 2,031 hand-labelled articles, for E3 (E1 uses it to remove labelled articles from the corpus) |
| `sentiment_label_model/Model_Output/phobert-base-v2/` | the original PhoBERT, for E1 |

A `.env` file in the root folder: `DATABASE_URL` (web, read-only), `DATABASE_URL_DIRECT` (data loading), `R2_ACCOUNT_ID`,
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`.

## Running

```bash
# 1. Data collection -> Crawler/data/<site>_news.parquet
#    By default, continues from the latest date already collected; --start / --end choose a date range,
#    --max-articles limits a trial run.
python Crawler/crawl_vietstock.py --workers 4 --delay 0.5
python Crawler/crawl_baodautu.py --workers 4
python Crawler/crawl_stockbiz.py --workers 4
python Crawler/crawl_dantri.py --delay 6 --workers 1

# 2. Data cleaning -> data_news/clean/<site>_clean.parquet
#    Open EDA_clean/clean_content.ipynb, set SITES_TO_RUN and RUN_CLEAN = True in the parameter cell, run all cells in order.

# 3. Company tagging and filtering -> data_news/firm_extract/firm_symbols.csv, equity_news_articles.csv
#    Open Firm_extractor/extract_firm.ipynb, set RUN_EXTRACT and RUN_FILTER = True in the parameter cell, run all cells in order.

# 4. Model
python sentiment_label_model/prepare/build_train_corpus.py          # word-segment the equity corpus for E1
python sentiment_label_model/pretrain/domain_adaptive_pretrain.py   # E1
python sentiment_label_model/model/finetune_phobert.py              # E3
python sentiment_label_model/inference/score_equity_news.py         # score the equity corpus

# 4b. Additional experiments, in this order (GPU recommended) -> sentiment_label_model/data/sweep/
python sentiment_label_model/improve/e3_lr_sweep.py
python sentiment_label_model/improve/e3_lr_sweep.py --lrs 5e-6 --epochs 20
python sentiment_label_model/improve/e3_holdout_eval.py
python sentiment_label_model/improve/e3_plot_sweep.py
python sentiment_label_model/improve/e3_baseline_tfidf.py
python sentiment_label_model/improve/e3_ensemble.py
python sentiment_label_model/improve/e3_error_analysis.py
python sentiment_label_model/improve/e3_learning_curve.py
python sentiment_label_model/improve/e3_calibration.py

# 5. Data storage
python db/push_content.py            # article content to R2
python db/load_data.py --help        # load Neon (check the options before running)

# 6. Update with new articles; trial run, writes nothing to R2 / Neon
python -m pipeline.online --dry-run

# 7. Web: http://localhost:8000
uvicorn app.backend.main:app
```

## Main limitations

- The hand-labelled set is small (2,031 articles) compared with the 257,619 scored articles; the F1 figures only describe
  the style of the labelled set.
- Labels are assigned to the whole article, not to each company in it.
- The sentiment distribution differs clearly between sites, and the data is not enough to tell whether the cause is the
  content or the model.
- The tagger has no standard evaluation set yet; only the subject-company rule has been measured, on 210 articles read by
  the team.
- PhoBERT is only a few percentage points better than TF-IDF with logistic regression, and the difference is not
  statistically significant on Holdout.
