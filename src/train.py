"""Train a financial text sentiment model on real Financial PhraseBank data."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MONITORING_DIR = ROOT / "monitoring"

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

LM_POSITIVE = [
    "achieve", "achieved", "benefit", "better", "excellent", "favorable",
    "gain", "gains", "good", "growth", "improved", "improves", "positive",
    "profit", "profitable", "record", "strong", "success", "successful",
    "upgraded",
]
LM_NEGATIVE = [
    "adverse", "bankruptcy", "challenge", "challenging", "decline",
    "declined", "decrease", "decreased", "deterioration", "difficult",
    "loss", "losses", "negative", "risk", "risks", "weak", "weakness",
    "warning", "impairment", "uncertainty",
]
LM_UNCERTAINTY = [
    "approximately", "contingent", "could", "estimate", "may", "might",
    "possible", "risk", "uncertain", "uncertainty", "unknown", "volatile",
]


def lm_features(texts: pd.Series | list[str]) -> np.ndarray:
    rows = []
    for text in pd.Series(texts).fillna(""):
        words = str(text).lower().replace(".", " ").replace(",", " ").split()
        total = max(len(words), 1)
        pos = sum(word in LM_POSITIVE for word in words)
        neg = sum(word in LM_NEGATIVE for word in words)
        unc = sum(word in LM_UNCERTAINTY for word in words)
        rows.append([
            pos,
            neg,
            unc,
            pos / total,
            neg / total,
            unc / total,
            (pos - neg) / max(pos + neg, 1),
        ])
    return np.asarray(rows, dtype=float)


def load_data() -> pd.DataFrame:
    path = DATA_DIR / "financial_phrasebank.csv"
    if not path.exists():
        from download_data import download_financial_phrasebank
        download_financial_phrasebank()
    df = pd.read_csv(path)
    required = {"text", "label", "label_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    return df.dropna(subset=["text", "label"]).reset_index(drop=True)


def make_features(vectorizer: TfidfVectorizer, texts, fit: bool = False):
    text_matrix = vectorizer.fit_transform(texts) if fit else vectorizer.transform(texts)
    lexicon_matrix = csr_matrix(lm_features(texts))
    return hstack([text_matrix, lexicon_matrix])


def train() -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )
    train_df, val_df = train_test_split(
        train_df,
        test_size=0.2,
        stratify=train_df["label"],
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=12000,
        strip_accents="unicode",
        sublinear_tf=True,
    )
    X_train = make_features(vectorizer, train_df["text"], fit=True)
    X_val = make_features(vectorizer, val_df["text"])
    X_test = make_features(vectorizer, test_df["text"])

    model = LogisticRegression(
        C=2.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, train_df["label"])

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    val_acc = accuracy_score(val_df["label"], val_pred)
    test_acc = accuracy_score(test_df["label"], test_pred)
    macro_f1 = f1_score(test_df["label"], test_pred, average="macro")
    report = classification_report(
        test_df["label"],
        test_pred,
        target_names=[LABEL_MAP[i] for i in sorted(LABEL_MAP)],
        output_dict=True,
    )

    artifact = {
        "vectorizer": vectorizer,
        "model": model,
        "label_map": LABEL_MAP,
        "lm_positive": LM_POSITIVE,
        "lm_negative": LM_NEGATIVE,
        "lm_uncertainty": LM_UNCERTAINTY,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    model_path = MODEL_DIR / "sentiment_model.pkl"
    joblib.dump(artifact, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    metadata = {
        "trained_at": artifact["trained_at"],
        "sha256": sha,
        "dataset": "Financial PhraseBank",
        "dataset_config": "sentences_allagree",
        "source_url": "https://huggingface.co/datasets/takala/financial_phrasebank",
        "n_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "metrics": {
            "validation_accuracy": round(float(val_acc), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_macro_f1": round(float(macro_f1), 4),
        },
        "classification_report": report,
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_model_card(metadata)
    plot_dashboard(test_df["label"], test_pred, metadata)
    return metadata


def write_model_card(metadata: dict) -> None:
    content = f"""# Model Card: Earnings Sentiment NLP

## Intended Use

Classify financial sentences and earnings-call excerpts as negative, neutral, or positive for analyst workflow support and transcript triage.

## Data

- Source: Financial PhraseBank, a real external dataset of finance-domain sentences annotated by humans.
- Configuration: `{metadata['dataset_config']}`.
- Rows: {metadata['n_rows']}.
- Source URL: {metadata['source_url']}.

## Evaluation

| Metric | Value |
| --- | ---: |
| Validation accuracy | {metadata['metrics']['validation_accuracy']} |
| Test accuracy | {metadata['metrics']['test_accuracy']} |
| Test macro F1 | {metadata['metrics']['test_macro_f1']} |

## Governance Notes

- This model is a text classification assistant, not financial advice.
- Outputs should not be used alone for trading or investment decisions.
- The model is trained on sentence-level financial news text; full earnings-call scoring aggregates sentence predictions heuristically.
- Production use should add fresh transcript validation, drift monitoring, and human review.
"""
    (MONITORING_DIR / "model_card.md").write_text(content, encoding="utf-8")


def plot_dashboard(y_true, y_pred, metadata: dict) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1, 2], [LABEL_MAP[i] for i in [0, 1, 2]], rotation=30)
    axes[0].set_yticks([0, 1, 2], [LABEL_MAP[i] for i in [0, 1, 2]])
    axes[0].set_title("Confusion Matrix")
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, cm[i, j], ha="center", va="center")

    metrics = metadata["metrics"]
    axes[1].bar(metrics.keys(), metrics.values(), color=["#2563eb", "#16a34a", "#b45309"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Evaluation Metrics")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(MONITORING_DIR / "results_dashboard.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
