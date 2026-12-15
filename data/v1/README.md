# data_v1: frozen splits and annotation files

Built on 14 Dec 2026 from `data/raw/BanglaEcomReviewCorpus.xlsx` by `scripts/prepare_data.py` (seed 42). Do not edit these files by hand: if anything changes, rerun the script into a new `data/v2` folder.

## What is here

| Path | What it is |
| --- | --- |
| `audit_report.md` | The data audit: numbers and the findings that affect the study |
| `audit.json` | Every audit number, machine-readable |
| `splits/train.jsonl`, `dev.jsonl`, `test.jsonl` | The frozen 70/15/15 split. Use these for all training and evaluation |
| `splits/*.csv` | The same splits for opening in Excel (no `tokens` column) |
| `annotation/pilot_dev100.*` | The 100 pilot reviews (from dev) |
| `annotation/annotate_test1000.*` | The 1,000 reviews (from test) for the main marking round |
| `marking/pilot_marking.xlsx` | The Excel marking workbook for the pilot (100 reviews) |
| `dropped_rows.csv` | The 12 duplicate rows removed |
| `examples.json` | Sample reviews per label, for picking real guideline examples |

## Fields in the .jsonl files

`id`, `orig_row` (Excel row), `label` (Positive / Negative / Neutral), `text` (cleaned, tokens joined by single spaces: **feed this to every model**), `tokens` (the word list; index *i* = word *i*), `sentence` (cleaned original), `english` (the dataset's translation, which has errors), `n_words`, `script`, `has_emoji`, `has_negator`, `has_contrast`.

## Marking in Excel

Markers use an Excel workbook: nothing to install, and it opens in Excel, Google Sheets or LibreOffice.

1. Build a workbook: `python scripts/make_marking_workbook.py data/v1/annotation/pilot_dev100.jsonl pilot data/v1/marking/pilot_marking.xlsx` (main round: `annotate_test1000.jsonl main data/v1/marking/main_marking.xlsx`).
2. Each marker saves a copy as `pilot_<name>.xlsx` (or `main_<name>.xlsx`), types 1 under the words to mark and in the flag columns, and sends it back.
3. Put the filled files in `annotations/pilot/` (or `annotations/main/`) and convert them: `python scripts/excel_to_labelstudio.py annotations/pilot/*.xlsx`. This writes one Label Studio-style JSON per marker next to each file.
4. Run `python scripts/agreement.py annotations/pilot` as before.

