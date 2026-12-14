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
| `label_studio/config.xml` | Labeling interface to paste into Label Studio |
| `label_studio/*_tasks.json` | Label Studio import files (shuffled; they show the text and the given label only) |
| `dropped_rows.csv` | The 12 duplicate rows removed |
| `examples.json` | Sample reviews per label, for picking real guideline examples |

## Fields in the .jsonl files

`id`, `orig_row` (Excel row), `label` (Positive / Negative / Neutral), `text` (cleaned, tokens joined by single spaces: **feed this to every model**), `tokens` (the word list; index *i* = word *i*), `sentence` (cleaned original), `english` (the dataset's translation, which has errors), `n_words`, `script`, `has_emoji`, `has_negator`, `has_contrast`.

## Setting up Label Studio

Each marker runs Label Studio on their own laptop. That keeps everyone's marks private and needs no server.

1. `pip install label-studio`, then `label-studio start` (opens http://localhost:8080) and sign up locally.
2. Create a project named `Pilot - <your name>`. In Settings > Labeling Interface > Code, paste `label_studio/config.xml` and save.
3. Import `label_studio/pilot_dev100_tasks.json`.
4. Mark 3 reviews, then Export > JSON to check the export works. Clear those 3 test marks before starting for real.
5. When finished, Export > JSON and send the file to Unaiza, named `pilot_<name>.json`. It goes in `annotations/pilot/`.

For the main round, Persons 3 and 4 do the same with `annotate_test1000_tasks.json` in a project named `Main - <name>`; exports go in `annotations/main/`.
If word snapping misbehaves with Bangla, select the words by hand: the scoring code maps any selection to whole words.
