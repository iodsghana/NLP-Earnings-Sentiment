# Model Card: Earnings Sentiment NLP

## Intended Use

Classify financial sentences and earnings-call excerpts as negative, neutral, or positive for analyst workflow support and transcript triage.

## Data

- Source: Financial PhraseBank, a real external dataset of finance-domain sentences annotated by humans.
- Configuration: `sentences_allagree`.
- Rows: 2264.
- Source URL: https://huggingface.co/datasets/takala/financial_phrasebank.

## Evaluation

| Metric | Value |
| --- | ---: |
| Validation accuracy | 0.9091 |
| Test accuracy | 0.9051 |
| Test macro F1 | 0.8717 |

## Governance Notes

- This model is a text classification assistant, not financial advice.
- Outputs should not be used alone for trading or investment decisions.
- The model is trained on sentence-level financial news text; full earnings-call scoring aggregates sentence predictions heuristically.
- Production use should add fresh transcript validation, drift monitoring, and human review.
