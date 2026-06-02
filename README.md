# NLP Earnings Sentiment API

Production-style financial NLP project that classifies earnings and finance-domain text as negative, neutral, or positive. The model is trained on a real external dataset, packaged behind a FastAPI service, and validated with CI, tests, model metadata, and a model card.

## Why This Project Matters

Elite data science and data engineering resumes need more than a notebook. This project shows the full path from real data ingestion to model training, reproducible evaluation, API serving, Docker packaging, and operational health checks.

## Data

Primary dataset: [Financial PhraseBank](https://huggingface.co/datasets/financial_phrasebank)

Financial PhraseBank contains finance-domain sentences labeled by human annotators as negative, neutral, or positive. This project uses the `sentences_allagree` configuration for higher label quality.

The dataset is downloaded through `src/download_data.py` and saved as `data/financial_phrasebank.csv` with source/config metadata columns.

## Modeling Approach

- TF-IDF features over unigrams and bigrams
- Finance-specific lexicon features inspired by Loughran-McDonald sentiment terms
- Multiclass logistic regression with balanced class weights
- Stratified train/validation/test split
- Saved model artifact and metadata hash for reproducibility

## Current Results

| Metric | Value |
| --- | ---: |
| Validation accuracy | 0.9091 |
| Test accuracy | 0.9051 |
| Test macro F1 | 0.8717 |

## API Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /healthz` | Liveness check |
| `GET /readyz` | Model readiness and key metrics |
| `GET /v1/model/info` | Dataset, metrics, and artifact metadata |
| `POST /v1/sentence` | Score one financial sentence |
| `POST /v1/call` | Score and aggregate an earnings-call transcript |
| `POST /v1/batch` | Batch-score up to 500 sentences |

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
python src/train.py
pytest tests/ -q
uvicorn api.app:app --reload
```

Open the API docs at `http://127.0.0.1:8000/docs`.

## Docker

```bash
docker build -t nlp-earnings-sentiment .
docker run --rm -p 8000:8000 nlp-earnings-sentiment
```

## Project Structure

```text
api/                 FastAPI application
data/                Real external dataset CSV after download
models/              Trained sentiment model and model metadata
monitoring/          Model card and evaluation dashboard
src/                 Data download, training, and prediction code
tests/               Data, model, inference, and API tests
.github/workflows/   CI pipeline
```

## Governance

This model is intended for analyst workflow support, transcript triage, and portfolio demonstration. It is not financial advice and should not be used alone for trading or investment decisions.
