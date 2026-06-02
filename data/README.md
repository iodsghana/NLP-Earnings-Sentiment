# Data

This project uses the real external [Financial PhraseBank](https://huggingface.co/datasets/financial_phrasebank) dataset.

Run:

```bash
python src/download_data.py
```

The script writes `financial_phrasebank.csv` with:

- `text`: finance-domain sentence
- `label`: numeric class, where 0 is negative, 1 is neutral, and 2 is positive
- `label_name`: readable class name
- `source`: dataset name
- `config`: Financial PhraseBank configuration used for download
