# data/ecombd: the second dataset (EComReviews-BD), for the faithfulness tests only

Built on 16 Dec 2026 from `data/raw/EComReviews-BD/Product_Reviews_Main.xlsx` by `scripts/prepare_ecombd.py` (seed 42); the source and licence are in `data/raw/EComReviews-BD/SOURCE.md`. Do not edit these files by hand: if anything changes, rerun the script into a new folder. These reviews get no human marking.

## What is here

| Path | What it is |
| --- | --- |
| `audit_report.md` | The data audit: counts at each step, labels by script, lengths, emoji, categories, model input |
| `audit.json` | Every audit number, machine-readable |
| `splits/train.jsonl`, `dev.jsonl`, `test.jsonl` | The frozen 70/15/15 split (stratified by label and script). Use these for training and evaluation |
| `splits/*.csv` | The same splits for opening in Excel (no `tokens` column) |
| `annotation/ecombd_test1000.*` | The 1,000 test reviews for the honesty test (333 Positive, 333 Negative, 334 Neutral) |
| `near_duplicates_test_train.csv` | Test reviews with a train review at TF-IDF cosine 0.9 or more (reported, not removed) |
| `dropped_rows.csv` | The rows removed, with the reason |
| `script_check.csv` | 200 random Latin-only reviews with the predicted script (English or Banglish), for a hand check: type 1 under `correct` if right, 0 if not |

## Fields in the .jsonl files

The main corpus's fields, plus `category`: `id` (`ecb` + the review's position in the file), `orig_row` (Excel row within its sheet), `label` (Positive / Negative / Neutral), `text` (cleaned, tokens joined by single spaces: **feed this to every model**), `tokens` (the word list; index *i* = word *i*), `sentence` (cleaned original), `english` (always empty: the dataset's English file is not row-aligned and is not used), `n_words`, `script` (Bangla, Mixed, English or Banglish), `has_emoji`, `has_negator`, `has_contrast`, `category` (the sheet: the product category).

## Running the models on it

Set `DATASET = "ecombd"` in the first cell of notebooks 01 and 02. Notebook 01 then trains `banglabert-ecombd` and `xlmr-ecombd` (seed 42 only, the same hyperparameters as the main corpus), and notebook 02 explains `ecombd_test1000` with them.
