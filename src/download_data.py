"""Download real external financial NLP data."""

from __future__ import annotations

import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
ZIP_URL = (
    "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/"
    "data/FinancialPhraseBank-v1.0.zip"
)
CONFIG_FILES = {
    "sentences_allagree": "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
    "sentences_75agree": "FinancialPhraseBank-v1.0/Sentences_75Agree.txt",
    "sentences_66agree": "FinancialPhraseBank-v1.0/Sentences_66Agree.txt",
    "sentences_50agree": "FinancialPhraseBank-v1.0/Sentences_50Agree.txt",
}


def download_financial_phrasebank(config: str = "sentences_allagree") -> Path:
    """Download Financial PhraseBank from Hugging Face and write a CSV."""
    if config not in CONFIG_FILES:
        raise ValueError(f"Unsupported config: {config}")

    with urlopen(ZIP_URL, timeout=30) as response:
        archive_bytes = response.read()

    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        raw = archive.read(CONFIG_FILES[config]).decode("ISO-8859-1")

    rows = []
    for line in raw.splitlines():
        if not line.strip() or "@" not in line:
            continue
        text, label_name = line.rsplit("@", 1)
        label_name = label_name.strip().lower()
        if label_name not in INV_LABEL_MAP:
            continue
        rows.append({"text": text.strip(), "label": INV_LABEL_MAP[label_name]})

    frame = pd.DataFrame(rows)
    frame["label_name"] = frame["label"].map(LABEL_MAP)
    frame["source"] = "Financial PhraseBank"
    frame["config"] = config
    out = DATA_DIR / "financial_phrasebank.csv"
    frame.to_csv(out, index=False)
    return out


def main() -> None:
    path = download_financial_phrasebank()
    print(f"Downloaded real dataset -> {path}")


if __name__ == "__main__":
    main()
