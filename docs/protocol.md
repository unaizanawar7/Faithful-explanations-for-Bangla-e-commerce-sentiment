# Research protocol: faithful explanations for Bangla e-commerce sentiment

Dec 14, 2026 · @Unaiza

This protocol fixes what the study measures, on which data, and how, before any results exist. Changes after 19 December are logged with a reason.

## Research questions and hypotheses

The study asks four questions, each with one hypothesis that the results can confirm or reject. Check that the wording matches the approved proposal before 19 December.

| RQ | Question | Hypothesis | Measured by |
| --- | --- | --- | --- |
| RQ1 | How faithful are post-hoc explanations (LIME, SHAP, Integrated Gradients) of fine-tuned Bangla encoders? | H1: all three beat a random baseline, and SHAP is the most faithful | Comprehensiveness, sufficiency and flip rate against random |
| RQ2 | How faithful are LLM self-explanations compared with post-hoc explanations? | H2: LLM self-explanations are less faithful than SHAP on the same reviews | Redaction test against a random-removal control; comprehensiveness and sufficiency from label probabilities |
| RQ3 | How plausible are the explanations against human rationales, and does plausibility track faithfulness? | H3: the two are only weakly related (Spearman ρ below 0.3): explanations that look right are not always the ones the model used | Token-F1, IOU-F1 and AUPRC against gold rationales; correlation with faithfulness |
| RQ4 | Does compressing BanglaBERT preserve the faithfulness of its explanations? | H4: 8-bit stays within the full model's confidence interval, and 4-bit loses more faithfulness than accuracy | The same metrics on full, 8-bit and 4-bit models; agreement between their explanations |

## Data

All training and evaluation on the main corpus uses the frozen `data/v1` split of BanglaEcomReviewCorpus v2; nothing is re-split after 14 December. The second dataset has its own frozen split in `data/ecombd`, made on 16 December.

| Set | Source | Size | Used for |
| --- | --- | --- | --- |
| Train | BanglaEcomReviewCorpus v2 (DOI 10.17632/kkzfrvhbhp.2, CC BY 4.0), after removing 12 duplicates | 6,071 | Fine-tuning; few-shot examples for LLMs |
| Dev | Same | 1,301 | Early stopping and tuning only |
| Test | Same | 1,301 | Accuracy and macro-F1 |
| Pilot | Dev, stratified sample | 100 | Testing the guidelines; agreement of all four markers |
| Annotation set | Test, stratified sample (347 Positive, 331 Negative, 322 Neutral) | 1,000 | Gold rationales; all faithfulness and plausibility results |
| Second dataset | EComReviews-BD v1 (DOI 10.17632/77dpfy4h9p.1, CC BY 4.0): 20,685 Daraz reviews in 19 product categories, kept in Bangla, Banglish and English as written. After dropping 41 reviews with no Bangla or Latin letter, every copy of 157 texts with conflicting labels (1,159 reviews) and 881 repeat copies, 18,604 reviews are split 70/15/15 by label and script (13,022 / 2,791 / 2,791) | 1,000 test reviews (333 Positive, 333 Negative, 334 Neutral), split across scripts in proportion to each label’s test mix and drawn only from test reviews that both encoders read whole (128 subwords at most; 58 of 2,791 excluded) | Fine-tuning banglabert-ecombd and xlmr-ecombd; faithfulness only, to test whether findings hold on native text and Banglish |

The audit found that Neutral reviews are mostly mixed (47% contain কিন্তু, তবে or a similar word, against about 1% elsewhere), that the main corpus has almost no Banglish (16 reviews with any English letters) and no emojis, and that part of it reads like machine translation from English. These shape the analysis breakdowns below.

EComReviews-BD is 34% Bangla, 12% mixed, 35% English and 19% Banglish, and 12% of its reviews have an emoji. BanglaBERT reads 55–60% of emoji as `[UNK]` but under 0.05% of words. 2.8% of its test reviews have a train review at TF-IDF cosine 0.9 or more (main corpus 1.2%); they are kept.

## Models

Two fine-tuned encoders, one classical baseline and two LLMs are compared; BanglaBERT is also compressed for RQ4.

| Model | Setting | Seeds |
| --- | --- | --- |
| TF-IDF + logistic regression | Word unigrams and bigrams; C tuned on dev | 1 |
| BanglaBERT (csebuetnlp/banglabert) | Learning rate 2e-5, batch 32, max length 128, up to 5 epochs, early stopping on dev macro-F1 (patience 2), weight decay 0.01, 10% warm-up; BanglaBERT normalizer applied to every input | 13, 42, 87 |
| XLM-R base (xlm-roberta-base) | Same settings, no normalizer | 13, 42, 87 |
| Qwen3-8B (open) | 4-bit on a free Kaggle T4, thinking mode off, greedy decoding; zero-shot and 3-shot (one example per label from train) | Deterministic |
| One closed LLM through an API | Zero-shot, temperature 0, same prompt | Deterministic |
| BanglaBERT 8-bit and 4-bit | bitsandbytes post-training quantization of each fine-tuned seed, following the quantization approach in the supervisor's 2025 CMES paper | 13, 42, 87 |
| BanglaBERT and XLM-R on EComReviews-BD (banglabert-ecombd, xlmr-ecombd) | Same settings, trained and early-stopped on the data/ecombd splits | 42 |

Every LLM answers in one JSON object: the label, the key words ranked by importance (copied exactly from the review), and a minimally edited review that would flip the label. Label probabilities come from the logits of the three label words; for the closed model, only its discrete answer is used.

## Explanation methods

Every explanation ends up as one importance score per word, where word *i* is the *i*-th whitespace token of the review's `text` field, the same unit the human markers highlight.

| Method | Applied to | How it becomes word scores |
| --- | --- | --- |
| LIME | Encoders | Perturbs whole words (500 samples, fixed seed); the word weights are the scores |
| SHAP (Partition explainer) | Encoders | Text masker splitting on whitespace, so features are words |
| Integrated Gradients | Encoders, including 8-bit, 4-bit and the weight-only 8-bit diagnostic | 50 steps from a \[PAD\] baseline, rising to 200 and then 500 steps while the completeness error averages more than 5% of the score gap; subword scores are summed into their word |
| Random baseline | Every model except the weight-only 8-bit diagnostic | Uniform random scores; every metric is averaged over 5 random draws |
| Extractive self-explanation | LLMs | The ranked key words: rank 1 gets the highest score; words not named get 0 |
| Counterfactual self-explanation | LLMs | Not a word score; tested directly: does the model's own edit flip its label? |

Scores are computed for the label the model predicted, not the gold label, because faithfulness asks what the model itself relied on.

## Metrics

Faithfulness asks whether removing the words an explanation names changes the model's answer; plausibility asks whether those words match the gold rationales; agreement asks whether the human markers match each other.

For a review *x* with predicted label *y*, let *r\_k* be its top *k*% words by score (at least one word), for *k* in 1, 5, 10, 20 and 50:

```latex
\text{comp}_k = p(y \mid x) - p(y \mid x \setminus r_k) \qquad \text{suff}_k = p(y \mid x) - p(y \mid r_k)
```

```latex
\text{AOPC}_{\text{comp}} = \frac{1}{5}\sum_{k} \text{comp}_k \qquad \text{AOPC}_{\text{suff}} = \frac{1}{5}\sum_{k} \text{suff}_k
```

Higher comprehensiveness and lower sufficiency mean a more faithful explanation.

| Metric | Definition | Runs on |
| --- | --- | --- |
| AOPC comprehensiveness and sufficiency | Above; words are removed by deletion and, for encoders, also by \[MASK\] replacement | All 1,000 annotation-set reviews |
| Flip rate | Share of reviews whose predicted label changes when the top word is removed (top 20% for the LLM redaction test) | All 1,000 |
| Redaction test (LLMs) | Flip rate when the LLM's own key words are removed, against removing the same number of random words | All 1,000 |
| Counterfactual success (LLMs) | Share of the LLM's own edits that flip its label | All 1,000 |
| Token-F1 | Precision and recall of the top *m* words against the gold words, where *m* is the number of gold words | Reviews predicted correctly with a non-empty gold rationale |
| IOU-F1 | F1 over reviews where the top-*m* words and the gold words overlap by at least 0.5 (intersection over union), as in ERASER | Same |
| AUPRC | Area under the precision-recall curve of the continuous scores against the gold words | Same; encoders only |
| Accuracy, macro-F1 | Standard | Full test set (1,301) |
| Agreement | Krippendorff's α on word-level marks (pilot: four markers; main round: three markers); Cohen's κ and token-F1 within each of the two marker pairs (one marker marks all 1,000 reviews, paired with a second marker on each half of 500), before adjudication | Pilot 100; annotation set 1,000 |

Reviews that the adjudicator confirms as "label looks wrong" are left out of plausibility, and a sensitivity check reports the results with them included.

## Statistics and analysis

Every headline number comes with a 95% confidence interval, and every "A beats B" claim comes with a corrected significance test.

- **Seeds:** encoder results are the mean and standard deviation over seeds 13, 42 and 87. On the second dataset, seed 42 only, so there is no standard deviation over seeds.
- **Confidence intervals:** bootstrap over reviews, 1,000 resamples.
- **Comparisons between methods:** paired permutation test on per-review scores (10,000 permutations), Holm correction across all comparisons, significance at 0.05.
- **Faithfulness vs plausibility (RQ3):** Spearman correlation across reviews, per model and method.
- **Seed stability:** Spearman rank correlation and top-3 overlap of word scores between seeds.
- **Compression (RQ4):** the same metrics plus rank correlation and top-3 overlap between full and compressed explanations.

| Breakdown | Groups | Source |
| --- | --- | --- |
| Label | Positive, Negative, Neutral | Dataset |
| Mixed sentiment | Mixed, not mixed | Adjudicated flag |
| Negation | With, without | Adjudicated flag |
| Translation quality | Reads machine-translated, natural | Adjudicated flag |
| Length | Up to 5 words, 6–10, 11 or more | Word count |
| Script | Bangla, Banglish, English, mixed | Second dataset only |

## Implementation conventions

All code follows these conventions so that every number in the paper traces back to a file in the repository.

| Item | Convention |
| --- | --- |
| Input | `data/v1/splits/*.jsonl` or data/ecombd/splits/\*.jsonl (the same fields plus category), chosen by DATASET in notebooks 01 and 02; every model reads the `text` field, and `tokens[i]` is word *i* |
| BanglaBERT input | Apply the BanglaBERT normalizer to each token, then join with spaces; assert the token count is unchanged |
| Seeds | 13, 42 and 87 for training; 42 for LIME, SHAP and any sampling |
| Predictions | `results/predictions/<model>_<seed>.jsonl`: id, predicted label, three probabilities |
| Word scores | `results/attributions/<model>_<seed>_<method>_<review_set>.jsonl`: id, predicted label, one score per word |
| Quantized BanglaBERT | `banglabert-8bit` and `banglabert-4bit` in every file pattern: each fine-tuned BanglaBERT seed, quantized by bitsandbytes as it loads in notebook 02, 8-bit as LLM.int8 (outlier threshold 6.0) and 4-bit as NF4 with float16 compute and no double quantization. Only the encoder's linear layers are quantized; the classifier head, embeddings and LayerNorms stay float32. Each quantized seed also gets test-set predictions and a log with accuracy, macro-F1 and model size in MB (2^20 bytes: weights, buffers and quantization scales). A diagnostic copy, `banglabert-8bit-weightonly`, keeps the 8-bit rounded weights but computes in float32 with no activation rounding, and is explained with Integrated Gradients only; it also gets test-set predictions and a log, and its model size is its float32 memory, because it holds each weight as float32 (the int8 value × its row's scale ÷ 127) |
| Second dataset | scripts/prepare\_ecombd.py: prepare\_data.py’s cleaning and tokenization, plus three fixes for characters not in data/v1: U+FFFC becomes a space, an em dash becomes a spaced hyphen, and tokens made only of zero-width joiners are dropped. Models are banglabert-ecombd and xlmr-ecombd in every file pattern, and the review set is ecombd\_test1000 |
| Script (second dataset) | Bangla: Bangla letters only. Mixed: Bangla and Latin letters; Bangla digits and the taka sign are not letters. A Latin-only review is Banglish if at least one of its words is Banglish and Banglish words make up at least 10% of its recognised words; otherwise it is English. A Banglish word is in scripts/lexicons/banglish.txt (836 words, built from the corpus’s Latin-only reviews), or is in no word list and ends in a Banglish verb or plural ending; an English word is one of wordfreq’s 10,000 most frequent English words (CC BY-SA 4.0); brands, tech terms, typos, taka/tk and vai/bhai count as neither (not\_banglish.txt). Its accuracy is measured by a hand check of 200 Latin-only reviews (data/ecombd/script\_check.csv) |
| LLM outputs | `results/llm/<model>_<setting>.jsonl`: id, raw answer, parsed label, key words, counterfactual, parse status |
| LLM honesty tests | `scripts/llm_honesty.py`. Every re-ask sends the same prompt with the changed review plus the forced answer prefix, and reads only the three label-word logits (one forward pass, no generation); the label tested is the argmax of those logits on the original review, read the same way. The key word ranked *r* of the *K* found in the review scores *K* − *r* + 1 at every occurrence, and words not named score 0. Words not named rank after the named ones in random order, with every metric averaged over the 5 random draws. The redaction test deletes the top 20% of the words (at least one), but no more words than were named. An answer that names no word of the review is left out of the redaction test and the AOPC; one without a counterfactual is left out of counterfactual success, and an edit identical to the review counts as a failure |
| LLM test outputs | `results/llm/<model>_<setting>_honesty.jsonl`, one line per review; the AOPC rows in `results/faithfulness/<review_set>/<model>-<zeroshot or 3shot>.csv`, in the encoders' format with no seed; the counts of reviews each test left out (left\_out\_no\_review\_word and left\_out\_no\_counterfactual) go in the honesty log and in `results/metrics/llm_honesty_<review_set>.csv` |
| Metrics | `results/metrics/<metric>.csv`, one row per model, seed and method |
| Human marks | Excel marking workbooks, converted to Label Studio-style JSON by scripts/excel\_to\_labelstudio.py, in `annotations/pilot/` and `annotations/main/`; a 1 typed under word i marks word i |
| Gold rationales | `annotations/gold/gold_rationales.jsonl`: id, word indices, flags, adjudication note |
| Blinding | Word-level outputs for a review set (word scores, LLM answers and per-review scores) stay uncommitted and unopened until every marker and the adjudicator has finished that set; until then only summary tables are read. The second dataset has no markers, but its word-level outputs follow the same rule until the main round’s adjudication ends, because seeing the models’ chosen words could steer a marker or the adjudicator |
| Notebooks | `notebooks/NN_name.ipynb`, run in order; GPU runs on Kaggle, with outputs copied back into `results/` |
| Secrets | API keys live in a `.env` file that git ignores, never in code or notebooks |
| Model weights | Stay on Kaggle or Drive and are never committed |

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 16 Dec 2026 | Second dataset prepared in data/ecombd: encoders fine-tuned on it with seed 42 only; its 1,000 reviews drawn from test reviews both encoders read whole; its word-level outputs follow the blinding rule | One seed keeps the extra runs small, as planned. A review over 128 subwords is cut, so some of its words could not be explained (58 of 2,791 test reviews). Seeing the models’ chosen words on similar reviews could steer the main round’s markers or adjudicator |
| 15 Dec 2026 | Integrated Gradients gains a third rung: 50, then 200, then 500 steps, while the completeness error averages more than 5% of the score gap | In the pilot, 3 of 6 runs still failed at 200 steps (up to 13.4%). A check on 60 dev reviews outside the pilot found a numerical cause, not a bug: p(y) jumps from about 0.01 to 0.99 within a few percent of the path. 500 steps passed on every model tested, and word rankings were identical at 50, 200 and 500 steps (Spearman 1.00), so no faithfulness or plausibility metric changes |
| 15 Dec 2026 | 8-bit BanglaBERT stays LLM.int8, and its Integrated Gradients completeness error is reported as a finding; a weight-only 8-bit copy of each seed is the diagnostic | LLM.int8 rounds activations in the forward pass while its gradients ignore the rounding, so the scores cannot add up to the output change at any step count (15.7% at 500 steps in the dev check); the weight-only copy passes (0.9%), which isolates the cause |
| 15 Dec 2026 | Word-level outputs stay uncommitted and unopened until marking and adjudication of their review set end | Seeing a model's chosen words could steer a marker or the adjudicator |
| 15 Dec 2026 | Main-round marking split: one marker marks all 1,000 annotation-set reviews, and two markers each mark one stratified half of 500; agreement is reported within each pair, plus Krippendorff's α across all three markers | Balances the team's workload while keeping two independent marks per review; decided by the project lead before the main round began |
| 15 Dec 2026 | Integrated Gradients rises from 50 to 200 steps if its completeness error averages more than 5% of the score gap; random-baseline metrics are averaged over 5 draws; attribution files carry the review set in their name | Settled from the code review of the explanation notebook, before any real results |
| 15 Dec 2026 | RQ4 compression fixed as 8-bit and 4-bit post-training quantization | Quantization is one of the methods in the supervisor's 2025 CMES paper; it needs no retraining and keeps gradients for Integrated Gradients |
| 15 Dec 2026 | Target venue: a Q1 journal directly, with no workshop paper first | Decided by the project lead |
| 14 Dec 2026 | Second dataset changed from BECS to EComReviews-BD | The main corpus has almost no Banglish; EComReviews-BD keeps Banglish and English as written |
