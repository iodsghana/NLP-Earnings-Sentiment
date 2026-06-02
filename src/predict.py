"""Inference utilities for the earnings sentiment model."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_model.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"


class SentimentRegistry:
    _artifact = None
    _metadata = None

    @classmethod
    def load(cls):
        if cls._artifact is None:
            cls._artifact = joblib.load(MODEL_PATH)
        if cls._metadata is None:
            cls._metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        return cls._artifact, cls._metadata

    @classmethod
    def reload(cls):
        cls._artifact = None
        cls._metadata = None
        return cls.load()


def _lm_features(texts: list[str], artifact: dict):
    pos_words = set(artifact["lm_positive"])
    neg_words = set(artifact["lm_negative"])
    unc_words = set(artifact["lm_uncertainty"])
    rows = []
    for text in texts:
        words = str(text).lower().replace(".", " ").replace(",", " ").split()
        total = max(len(words), 1)
        pos = sum(word in pos_words for word in words)
        neg = sum(word in neg_words for word in words)
        unc = sum(word in unc_words for word in words)
        rows.append([pos, neg, unc, pos / total, neg / total, unc / total, (pos - neg) / max(pos + neg, 1)])
    return np.asarray(rows, dtype=float)


def _matrix(texts: list[str], artifact: dict):
    return hstack([
        artifact["vectorizer"].transform(texts),
        csr_matrix(_lm_features(texts, artifact)),
    ])


def predict_sentence(text: str) -> dict:
    artifact, metadata = SentimentRegistry.load()
    X = _matrix([text], artifact)
    probs = artifact["model"].predict_proba(X)[0]
    classes = artifact["model"].classes_.tolist()
    label_map = {int(k): v for k, v in artifact["label_map"].items()}
    pred_idx = int(np.argmax(probs))
    pred_cls = int(classes[pred_idx])

    def prob_for(label: int) -> float:
        return float(probs[classes.index(label)]) if label in classes else 0.0

    return {
        "predicted": label_map[pred_cls],
        "negative": round(prob_for(0), 4),
        "neutral": round(prob_for(1), 4),
        "positive": round(prob_for(2), 4),
        "confidence": round(float(probs[pred_idx]), 4),
        "model_version": metadata["sha256"][:12],
    }


def predict_call(transcript: str, ticker: str = "UNKNOWN") -> dict:
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", transcript)
        if len(s.strip()) >= 10
    ]
    if not sentences:
        raise ValueError("Transcript is too short to score.")
    scored = [{**predict_sentence(s), "text": s[:160]} for s in sentences]
    pos = np.mean([row["positive"] for row in scored])
    neg = np.mean([row["negative"] for row in scored])
    score = float(pos - neg)
    direction = "Bullish" if score > 0.15 else "Bearish" if score < -0.15 else "Neutral"
    return {
        "ticker": ticker.upper(),
        "aggregate_sentiment_score": round(score, 4),
        "direction_label": direction,
        "n_sentences": len(scored),
        "positive_sentence_pct": round(sum(r["predicted"] == "positive" for r in scored) / len(scored), 4),
        "negative_sentence_pct": round(sum(r["predicted"] == "negative" for r in scored) / len(scored), 4),
        "top_positive": sorted(scored, key=lambda r: r["positive"], reverse=True)[:3],
        "top_negative": sorted(scored, key=lambda r: r["negative"], reverse=True)[:3],
        "model_version": scored[0]["model_version"],
    }


def batch_score(texts: list[str]) -> list[dict]:
    return [predict_sentence(text) | {"text": text[:120]} for text in texts]
