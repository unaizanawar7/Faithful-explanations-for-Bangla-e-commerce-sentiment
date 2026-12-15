# Data audit: BanglaEcomReviewCorpus v2

Source: Mendeley Data, DOI 10.17632/kkzfrvhbhp.2 (CC BY 4.0). File `BanglaEcomReviewCorpus.xlsx`, one sheet, three columns: `Sentence` (Bangla), `Sentiment`, `English Translation`.
Audit run: 14 Dec 2026 with `prepare_data.py` (seed 42). Full numbers are in `audit.json`.

## At a glance

| Item | Value |
| --- | --- |
| Rows in file | 8,685, no missing values in any column |
| Labels | Positive 3,012 (34.7%), Negative 2,881 (33.2%), Neutral 2,792 (32.1%) |
| Words per review | median 7 (middle half 6 to 10), mean 8.1, max 34 |
| Words per review by label | Negative median 10, Neutral 7, Positive 6 |
| Reviews under 3 words | 107 |
| Script | 8,669 Bangla only, 16 with some Latin letters, 0 Latin only |
| Emojis | 0 |
| Duplicates (ignoring punctuation and spaces) | 12 groups, 24 rows, no conflicting labels; 12 rows dropped |
| Rows after dedupe | 8,673 (Positive 3,007, Negative 2,876, Neutral 2,790) |
| Has a contrast word (কিন্তু, তবে, যদিও, অথচ...) | Neutral 47.1%, Negative 1.2%, Positive 0.8% |
| Has a negator (না, নেই, নাই, নয়, নি) | Neutral 26.2%, Negative 13.8%, Positive 6.0% |

## Frozen splits

Stratified by label, 70/15/15, `random_state=42`. No text appears in more than one split (checked on the punctuation-free key).

| Split | Reviews | Positive | Negative | Neutral |
| --- | --- | --- | --- | --- |
| train | 6,071 | 2,105 | 2,013 | 1,953 |
| dev | 1,301 | 451 | 432 | 418 |
| test | 1,301 | 451 | 431 | 419 |
| Pilot (from dev) | 100 | 35 | 33 | 32 |
| Annotation set (from test) | 1,000 | 347 | 331 | 322 |

## Findings that affect the study

1. **Neutral mostly means "mixed".** Almost half of Neutral reviews contain a contrast word, against about 1% of the others: for example, ডিজাইন ভালো তবে সাইজ বড় এসেছে (the design is good but the size came big). The rest are lukewarm (মাঝারি, মোটামুটি) or factual or conditional statements (ইকো মোড থাকার কথা, "eco mode should be there"). The marking rules must say what to mark in a mixed Neutral review.
2. **There is almost no Banglish and no emojis.** Only 16 reviews contain Latin letters, and most of those are leftover English words rather than Banglish. A Bangla vs Banglish comparison cannot be done on this corpus.
3. **Part of the text reads like machine translation from English.** Some reviews keep untranslated English words mid-sentence (creak, subpar, squirted, aftertaste, seams) or follow English word order: খারাপভাবে সম্পাদিত নকশা বিশ্রী হ্যান্ডলিং নেতৃত্বে ("poorly executed design leads to awkward handling"). Others read as native Daraz-style Bangla. The share is unknown; check the dataset paper's collection method.
4. **Some labels look wrong.** শিশুটি প্রতিদিন সকালে দুধ খায় ("the child takes milk every morning") is labelled Positive; প্লেডো শুকিয়ে গেছে তাই ব্যবহার করা যাচ্ছে না ("the Play-Doh has dried out so it can't be used") is labelled Neutral. Task 1.5 (100-row hand check) estimates how common this is.
5. **The English column has errors.** সাদা মাটা ("plain, simple") is translated as "white soil". Do not use the English column as ground truth.

## Preprocessing decisions

- Text is Unicode NFC-normalised, whitespace is collapsed, and punctuation (including the danda ।) is split into its own tokens. `text` is the tokens joined by single spaces, so word *i* is always the *i*-th whitespace token. Models, explainers, the marking workbooks and the metrics all use this field.
- The BanglaBERT normaliser (csebuetnlp/normalizer) is not applied in these files. Apply it at model-input time in the training notebook, and assert that it leaves the token count unchanged for every review.
- Dedupe: rows whose punctuation-free text matches an earlier row are dropped (`dropped_rows.csv`); groups with conflicting labels would be dropped entirely (there were none).
- IDs are `bec` + the Excel row number (for example, `bec00364` is row 364 of the spreadsheet).
