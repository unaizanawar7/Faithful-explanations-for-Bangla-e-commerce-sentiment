# Data audit: EComReviews-BD

Source: Mendeley Data, DOI 10.17632/77dpfy4h9p.1 (CC BY 4.0), version 1. File `Product_Reviews_Main.xlsx`, 19 sheets (one per product category), of which only `Reviews` and `Sentiment` are used. Built by `scripts/prepare_ecombd.py` (seed 42); every number is in `audit.json`. This dataset gets no human marking: it is for the faithfulness tests only.

## Steps

| Step | Dropped | Reviews left | Positive | Negative | Neutral |
| --- | --- | --- | --- | --- | --- |
| rows in the file |  | 20,685 | 13,150 | 2,991 | 4,544 |
| dropped: no Bangla or Latin letter | 41 | 20,644 | 13,135 | 2,990 | 4,519 |
| dropped: every copy of a text with conflicting labels | 1,159 | 19,485 | 12,347 | 2,955 | 4,183 |
| dropped: later copies of a duplicated text | 881 | 18,604 | 11,660 | 2,876 | 4,068 |

Dropped rows, with their reason, are in `dropped_rows.csv`: same text, conflicting labels 1,159, duplicate of an earlier row 881, no letters (emoji, digits or punctuation only) 35, letters of another script only 6. Duplicates were found on the punctuation-free lowercase key: 588 groups holding 2,471 rows, 157 of them with conflicting labels (every copy dropped).

## Labels by script

| Script | Reviews | Positive | Negative | Neutral |
| --- | --- | --- | --- | --- |
| Bangla | 6,363 (34.2%) | 3,797 | 1,117 | 1,449 |
| Mixed | 2,240 (12.0%) | 1,328 | 407 | 505 |
| English | 6,507 (35.0%) | 4,426 | 807 | 1,274 |
| Banglish | 3,494 (18.8%) | 2,109 | 545 | 840 |
| All | 18,604 | 11,660 | 2,876 | 4,068 |

Bangla means Bangla letters only, Mixed means Bangla and Latin letters, and a Latin-only review is Banglish or English by the rule below. Bangla digits and the taka sign do not count as letters.

## Lengths, emojis and flags

| Item | Value |
| --- | --- |
| Words per review (punctuation and emoji left out) | median 9 (middle half 5 to 17), mean 14.0, 95th percentile 42, max 290 |
| Median words by script | Bangla 9, Mixed 15, English 8, Banglish 9 |
| Median words by label | Positive 9, Negative 10, Neutral 9 |
| Reviews under 3 words | 848 |
| Reviews over 50 words | 635 |
| Reviews with an emoji | 2,199 (11.8%); 4,910 emoji tokens |
| Reviews with an emoji, by script | Bangla 607, Mixed 407, English 667, Banglish 518 |
| Has a contrast word (কিন্তু, তবে, but, kintu, tobe...) | Positive 11.2%, Negative 18.7%, Neutral 28.1% |
| Has a negator (না, নেই, not, no, na, nai...) | Positive 10.7%, Negative 48.7%, Neutral 30.2% |

## Categories

| Category (sheet) | Rows in file | Kept | Positive | Negative | Neutral |
| --- | --- | --- | --- | --- | --- |
| PowerBank | 692 | 630 | 410 | 92 | 128 |
| CellPhone | 967 | 884 | 639 | 76 | 169 |
| HDMI_Cable | 245 | 206 | 167 | 21 | 18 |
| Microphone | 921 | 844 | 553 | 148 | 143 |
| ChargingCable | 1,596 | 1,450 | 839 | 266 | 345 |
| ChargingAdapter | 2,346 | 1,880 | 1,127 | 289 | 464 |
| SmartPhone | 150 | 133 | 76 | 38 | 19 |
| WebCam | 124 | 103 | 62 | 16 | 25 |
| SmartWatch | 396 | 330 | 185 | 37 | 108 |
| Mouse | 1,944 | 1,826 | 1,455 | 80 | 291 |
| Router | 1,510 | 1,402 | 936 | 84 | 382 |
| Pendrive | 418 | 370 | 247 | 72 | 51 |
| MemoryCards | 142 | 119 | 79 | 19 | 21 |
| Keyboard | 1,515 | 1,396 | 984 | 145 | 267 |
| Earbuds | 3,296 | 3,098 | 1,705 | 607 | 786 |
| Earphones | 2,581 | 2,342 | 1,235 | 593 | 514 |
| Mini_Printer | 449 | 395 | 274 | 88 | 33 |
| CC_Camera | 554 | 476 | 302 | 73 | 101 |
| Speaker | 839 | 720 | 385 | 132 | 203 |

## Frozen splits

Stratified by label and script, 70/15/15, `random_state=42`. No text appears in more than one split (checked on the punctuation-free key).

| Split | Reviews | Positive | Negative | Neutral | Bangla | Mixed | English | Banglish |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 13,022 | 8,162 | 2,012 | 2,848 | 4,453 | 1,568 | 4,555 | 2,446 |
| dev | 2,791 | 1,749 | 432 | 610 | 955 | 336 | 976 | 524 |
| test | 2,791 | 1,749 | 432 | 610 | 955 | 336 | 976 | 524 |

**Near-duplicates between test and train:** 79 test reviews (2.8%) have a train review with a cosine similarity of 0.9 or more (TF-IDF (sublinear tf) over lowercase words, punctuation and emoji left out, fitted on train and test); 70 of these pairs share a label. By script: Bangla 13, Mixed 1, English 52, Banglish 13. They are listed in `near_duplicates_test_train.csv` and are not removed.

## Annotation set (`annotation/ecombd_test1000.jsonl`)

1,000 test reviews: Positive 333, Negative 333, Neutral 334. Within each label, the places are split across scripts in proportion to that label's script mix in the test split (largest remainder), then drawn with `random_state=42` from the test reviews that both encoders read whole: at most 128 subwords, every word with at least one subword. 58 of the 2,791 test reviews do not fit and cannot be drawn. 24 drawn reviews have a near-duplicate in train.

| Label | Bangla | Mixed | English | Banglish | All |
| --- | --- | --- | --- | --- | --- |
| Positive | 109 | 38 | 126 | 60 | 333 |
| Negative | 130 | 47 | 93 | 63 | 333 |
| Neutral | 119 | 42 | 104 | 69 | 334 |
| All | 358 | 127 | 323 | 192 | 1000 |

## Model input

BanglaBERT's normalizer, applied to each token on its own as in notebooks 01 and 02, turns every one of the 21,425 distinct tokens (21,139 word, 263 emoji, 23 punctuation; 11,548 in Latin letters) into exactly one non-empty token, so notebook 01's token-count check holds for all 18,604 reviews. It changes 35 of them.

| Encoder | Script | Reviews over 128 subwords | [UNK] share of subwords | Words with an [UNK] | Emoji with an [UNK] |
| --- | --- | --- | --- | --- | --- |
| banglabert | Bangla | 9 | 0.68% | 0.01% | 55.09% |
| banglabert | Mixed | 92 | 0.69% | 0.04% | 55.19% |
| banglabert | English | 70 | 0.5% | 0.02% | 58.28% |
| banglabert | Banglish | 46 | 0.74% | 0.01% | 59.82% |
| xlmr | Bangla | 73 | 0.05% | 0.0% | 6.61% |
| xlmr | Mixed | 160 | 0.07% | 0.01% | 6.6% |
| xlmr | English | 27 | 0.06% | 0.0% | 5.26% |
| xlmr | Banglish | 28 | 0.16% | 0.0% | 10.65% |

18,246 of the 18,604 reviews fit both encoders whole. A word here is any token that is not punctuation or an emoji, and has an [UNK] if any of its subwords is [UNK].

## Script rule (English or Banglish)

A Latin-only review is **Banglish** if at least one of its words is Banglish and Banglish words make up at least 10% of its words recognised as English or Banglish; otherwise it is **English**. Words are the lowercase runs of a to z.

- A word is Banglish if it is in `scripts/lexicons/banglish.txt` (836 words, built by hand from this corpus, see its header), or if it is in none of the three word lists and ends in a Banglish verb or plural ending (-chi, -chhi, -ci, -si, -lam, -len, -chilo, -silo, -cilo, -che, -chhe, -cche, -sse, -cce, -ben, -bo, -tesi, -tese, -chen, -sen, -gula, -gulo) after at least 3 letters.
- A word is English if it is in `scripts/lexicons/english_top10k.txt` (the 10,000 most frequent English words in wordfreq 3.1.1) and not in the Banglish list.
- Brands, tech terms, English typos, abbreviations, Arabic phrases (alhamdulillah), the currency (taka, tk) and the address terms vai and bhai count as neither (`scripts/lexicons/not_banglish.txt`, 368 words).

68 of the 10,001 Latin-only reviews have no recognised word and count as English; 46 have a Banglish word but stay English because it is under the 10% share. `script_check.csv` holds 200 random Latin-only reviews (English 138, Banglish 62) with the predicted label: type 1 under `correct` if it is right and 0 if not, to estimate the rule's accuracy.

## Preprocessing decisions

- Cleaning and tokenization are those of `prepare_data.py` (Unicode NFC, whitespace collapsed, punctuation and emojis split off as their own tokens; `text` is the tokens joined by single spaces, so word *i* is always the *i*-th whitespace token), plus three fixes for characters that are not in data/v1: U+FFFC becomes a space, an em dash becomes a spaced hyphen (as BanglaBERT's normalizer writes it), and tokens made only of zero-width joiners or non-joiners are dropped.
- `english` is empty: the dataset's English file is not used, because its rows are not aligned with the main file.
- IDs are `ecb` + the review's position in the file, sheet by sheet (`ecb00001` is the first review of the first sheet); `orig_row` is its Excel row within the sheet named by `category`.
- `has_negator` and `has_contrast` use prepare_data.py's word lists plus Banglish spellings (nai, nei, noy; kintu, tobe, jodio).
