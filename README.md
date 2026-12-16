# Faithful Explanations for Bangla E-commerce Sentiment

When an AI model labels a Bangla product review as positive, negative or neutral, can we trust the reason it gives? This project measures whether explanations from fine-tuned encoders (BanglaBERT, XLM-R) and large language models are **faithful** (they reflect what the model actually relied on) and **plausible** (they match the words people mark as the reason), including after the models are compressed.

## Repository layout

| Path | Contents |
| --- | --- |
| `data/raw/` | The original spreadsheets: BanglaEcomReviewCorpus v2, and EComReviews-BD in `EComReviews-BD/` (source and license in each `SOURCE.md`) |
| `data/v1/` | Frozen train/dev/test splits, the pilot and annotation sets, the Excel marking workbook, the data audit |
| `data/ecombd/` | The second dataset, EComReviews-BD: frozen train/dev/test splits, the 1,000 test reviews for the faithfulness tests (no human marking), the data audit |
| `scripts/` | Data preparation now; training, explanation and evaluation code as it is written |
| `notebooks/` | Kaggle and Colab notebooks for the GPU runs |
| `annotations/pilot/`, `annotations/main/` | Filled marking workbooks from the human markers, and their JSON conversions |
| `results/` | Predictions, attribution scores and metric tables |
| `docs/` | Annotation guidelines, the evaluation protocol and notes |
| `paper/` | The paper draft and its figures |

## Data

BanglaEcomReviewCorpus v2 (Ayman, Akter, Akash and Mridul; Mendeley Data, 2025; DOI 10.17632/kkzfrvhbhp.2; CC BY 4.0) holds 8,685 reviews labelled Positive, Negative or Neutral. After removing 12 duplicates, 8,673 reviews are split 70/15/15 (6,071 / 1,301 / 1,301) by label with seed 42. The audit and the findings that shape the study are in `data/v1/audit_report.md`.

The second dataset, EComReviews-BD (Haque, Sultana, Hossain, Hossain and Tasnim; Mendeley Data, 2026; DOI 10.17632/77dpfy4h9p.1; CC BY 4.0), holds 20,685 Daraz reviews in 19 product categories, kept in Bangla, Banglish and English as written. After dropping 41 reviews with no Bangla or Latin letter and 2,040 duplicates, 18,604 reviews are split 70/15/15 (13,022 / 2,791 / 2,791) by label and script with seed 42. It is used only for the faithfulness tests; its audit is in `data/ecombd/audit_report.md`.

## Reproduce the data files

```
pip install -r requirements.txt
python scripts/prepare_data.py data/raw/BanglaEcomReviewCorpus.xlsx data/v1
python scripts/prepare_ecombd.py data/raw/EComReviews-BD/Product_Reviews_Main.xlsx data/ecombd
```

`prepare_ecombd.py` downloads the BanglaBERT and XLM-R tokenizers on its first run, to check that both encoders read each sampled review whole.

## Progress

| Date | Step |
| --- | --- |
| 14 Dec 2026 | Data audit, frozen splits (data_v1), pilot and annotation sets |
