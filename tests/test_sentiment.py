"""Tests for the real-data earnings sentiment project."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from train import lm_features


def test_financial_phrasebank_dataset_present():
    path = ROOT / "data" / "financial_phrasebank.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert {"text", "label", "label_name", "source", "config"}.issubset(df.columns)
    assert set(df["label"].unique()) == {0, 1, 2}
    assert df["source"].eq("Financial PhraseBank").all()


def test_lexicon_features_are_stable():
    feats = lm_features(pd.Series([
        "strong profit growth improved results",
        "losses declined because demand was weak",
        "",
    ]))
    assert feats.shape == (3, 7)
    assert feats[0, 6] > 0
    assert feats[1, 6] < 0
    assert not np.isnan(feats).any()


def test_model_metadata_has_real_data_metrics():
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset"] == "Financial PhraseBank"
    assert meta["source_url"].startswith("https://huggingface.co/datasets/")
    assert meta["n_rows"] >= 2000
    assert meta["metrics"]["test_accuracy"] > 0.65
    assert meta["metrics"]["test_macro_f1"] > 0.6
    assert "sha256" in meta


def test_sentence_prediction_contract():
    from predict import predict_sentence

    result = predict_sentence("Operating profit increased after strong demand in key markets.")
    assert result["predicted"] in {"positive", "neutral", "negative"}
    assert 0 <= result["confidence"] <= 1
    assert abs(result["positive"] + result["neutral"] + result["negative"] - 1) < 0.01
    assert len(result["model_version"]) == 12


def test_call_and_batch_prediction_contracts():
    from predict import batch_score, predict_call

    call = predict_call(
        "Revenue increased and profit improved during the quarter. "
        "Management also warned that uncertainty and weak demand may pressure margins.",
        ticker="MSFT",
    )
    assert call["ticker"] == "MSFT"
    assert call["direction_label"] in {"Bullish", "Bearish", "Neutral"}
    assert call["n_sentences"] == 2
    assert "aggregate_sentiment_score" in call

    rows = batch_score([
        "Profit increased after strong demand.",
        "Weak demand caused lower revenue.",
    ])
    assert len(rows) == 2
    assert all("text" in row and "predicted" in row for row in rows)


def test_api_endpoints():
    from fastapi.testclient import TestClient
    from app import app

    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["test_accuracy"] > 0.65

    sentence = client.post(
        "/v1/sentence",
        json={"text": "Operating profit increased after strong demand in key markets."},
    )
    assert sentence.status_code == 200
    assert sentence.json()["predicted"] in {"positive", "neutral", "negative"}
    assert "X-Response-Time-Ms" in sentence.headers

    batch = client.post(
        "/v1/batch",
        json={"texts": ["Revenue improved this quarter.", "Losses increased sharply."]},
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2
