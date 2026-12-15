# Annotation guidelines v1: marking the words behind a review's sentiment

Dec 14, 2026 · @Unaiza

## What you're doing and why

You will mark the words in each review that justify its sentiment label: the words a reader needs to see to know why the review is positive, negative or neutral. These marks become the human answer key (the "gold rationales") that the study compares AI explanations against.

Two people mark every review on their own. If both apply the rules the same way, their marks agree, and that agreement score is what makes the dataset credible to reviewers. So when in doubt, follow the rule rather than your instinct.

All examples below are real reviews from the dataset's dev split; none of them is in the pilot or the main marking set. Version 2 is frozen after the pilot on Wednesday 16 December.

## What you see and what you do

Each marker gets an Excel file. On its Mark tab, every review takes two rows: a grey row with the review's words, one per cell, and a white row underneath for your marks. Column C shows the label the review already has.

1. Read the whole review once before marking anything.
2. Type 1 under every word that supports the given label; the word turns yellow. The rules below say which words count.
3. Type 1 in any of the five flag columns that apply.
4. If nothing should be marked, type 1 under Nothing to mark. A green tick under Done shows the review is finished.

You never change the words, the label or the order of the rows. If you disagree with the label, type 1 under **Label looks wrong** and carry on.

## Marking rules

Mark every word that expresses an opinion supporting the given label, and nothing else. The rules below settle the cases where people usually disagree. In the examples, **bold** words are the ones to mark.

| # | Rule | Example |
| --- | --- | --- |
| R1 | Mark every opinion word that supports the label: adjectives, verbs, nouns, and actions or wishes that show satisfaction or dissatisfaction | **নিরাপদ**, **ত্রুটি** (defect), **সমস্যা** (problem), **বড় হলে ভালো হত** (would be better bigger) |
| R2 | Don't mark the topic (the product, a part, an aspect). Mark what is said about it | রিসেপশনের সার্ভিস অনেক **দ্রুত** |
| R3 | Mark a negator together with the words it flips, and tick Negation | **ভাল নয়**, **ঘোরে না** (doesn't rotate), **এলার্জি** ... **না** (no allergy) |
| R4 | Skip intensifiers and softeners | খুব, অনেক, এত, একদম, একটু, কিছুটা, আরও |
| R5 | Skip helper verbs and connecting words, unless they belong to a fixed expression (R6) | হয়েছে, ছিল, আছে, হয়, কিন্তু, তবে, এবং, বা |
| R6 | In a fixed expression, mark every word the meaning needs | **ঠিক আছে**, **মোটামুটি ঠিক আছে**, **বিশেষ কিছু নয়** (nothing special) |
| R7 | Mixed review. In a Positive or Negative review, mark only the side that supports the label. In a Neutral review, mark both sides, because together they make it neutral. Tick Mixed sentiment either way | Neutral: ফ্যাব্রিক **ভালো** কিন্তু খুব **টেকসই নয়** |
| R8 | A Neutral review with only one side: mark the lukewarm words. No opinion at all (a plain fact or a question): mark nothing | আরামদায়কতার স্তর **মাঝারি**; অ্যাসিডফ্রি কাগজ ব্যবহার করা হয়েছে → nothing |
| R9 | For sarcasm, mark the sarcastic praise and the words that reveal the real meaning, and tick Sarcasm | কি **দারুণ** সার্ভিস! **১৫ দিন পরে** পেলাম |
| R10 | Never mark punctuation | ।, !, ? |
| R11 | Odd, word-for-word or partly English text follows the same rules: mark the words that carry the opinion, and tick Reads machine-translated | একটি **অদ্ভুত** ফিট ... **চাটুকার** বা **আরামদায়ক না** |
| R12 | Mark misspelled or glued-together words as written | **ভাল** (for ভালো), **মানেরসেরা** |
| R13 | Never relabel. Mark words for the given label if any exist, otherwise mark nothing, and tick Label looks wrong | See example 12 |
| R14 | Most reviews need 1–4 marked words. If you have marked more than half a review, re-check R2, R4 and R5 | — |

## The five flags

Tick a flag only when it clearly applies. The flags let the study compare where explanations fail, so a wrong tick matters as much as a missed one.

| Flag | Tick it when | Don't tick it when |
| --- | --- | --- |
| Mixed sentiment | The review holds both positive and negative opinions | Only one side is present |
| Negation | A negator (না, নয়, নেই, নাই, নি) changes the meaning of an opinion word | The opinion word is negative by itself, like ত্রুটি or খারাপ |
| Sarcasm | The review says the opposite of what it means | It is simply mixed: both the praise and the complaint are meant |
| Reads machine-translated | The sentence reads like a word-for-word translation from English: odd word order, a wrong word, or English words left in | It is natural Bangla that uses common English loanwords (প্রোডাক্ট, ডেলিভারি) |
| Label looks wrong | You would confidently give a different label | You are only unsure; borderline cases keep the given label |

## Worked examples

These 12 real reviews use every common rule at least once. Bold words are the marks, and the ID is the review's row in the spreadsheet. The English in brackets is a rough guide only.

| # | Review | Label | Flags | Why |
| --- | --- | --- | --- | --- |
| 1 | **নিরাপদ** এবং **কার্যকরী** *(Safe and effective)* bec00238 | Positive | — | Both opinion words support the label; এবং is a connecting word (R5) |
| 2 | রিসেপশনের সার্ভিস অনেক **দ্রুত** এবং **বন্ধুত্বপূর্ণ** *(The reception service is very fast and friendly)* bec00025 | Positive | — | সার্ভিস is the topic (R2) and অনেক is an intensifier (R4) |
| 3 | ক্যানভাসে দৃশ্যমান উত্পাদন **ত্রুটি** ছিল *(The canvas had visible manufacturing defects)* bec00635 | Negative | — | ত্রুটি carries the complaint; ছিল is a helper verb (R5) |
| 4 | গুণমান এত **ভাল নয়** *(Quality is not so good)* bec00470 | Negative | Negation | নয় flips ভাল, so both are marked (R3); এত is an intensifier (R4) |
| 5 | ব্যবহারের পরে কোন **এলার্জি** পরিলক্ষিত হয় **না** *(No allergy is seen after use)* bec00527 | Positive | Negation | না cancels a problem word, which makes it positive: mark both (R3) |
| 6 | একটি **অদ্ভুত** ফিট সঙ্গে একটি প্রাপ্ত **চাটুকার** বা **আরামদায়ক না** *(An odd fit, not flattering or comfortable)* bec00394 | Negative | Negation, Reads machine-translated | A word-for-word translation (চাটুকার is the wrong word for "flattering"); still mark the words that carry the complaint (R11) |
| 7 | ফ্যাব্রিক **ভালো** কিন্তু খুব **টেকসই নয়** *(Fabric is good but not very durable)* bec00179 | Neutral | Mixed sentiment, Negation | Neutral and mixed, so both sides are marked (R7); কিন্তু and খুব are skipped |
| 8 | ধারণ ক্ষমতা **ঠিকই আছে** তবে আরেকটু **বড় হলে ভালো হত** *(The capacity is fine, but a bit bigger would be better)* bec00079 | Neutral | Mixed sentiment | A fixed expression (R6) on one side, a wish for something better (R1) on the other |
| 9 | আরামদায়কতার স্তর **মাঝারি** *(Comfort level is moderate)* bec00219 | Neutral | — | One lukewarm word makes it neutral (R8) |
| 10 | ওয়্যারলেস ইয়ারবডস **মোটামুটি ঠিক আছে** *(The wireless earbuds are more or less okay)* bec01001 | Neutral | — | মোটামুটি ঠিক আছে works as one expression (R6, R8) |
| 11 | অ্যাসিডফ্রি কাগজ ব্যবহার করা হয়েছে *(Acid-free paper is used)* bec00195 | Neutral | — | A plain fact with no opinion, so nothing is marked (R8) |
| 12 | পেমেন্ট অপশন ফ্লেক্সিবল *(Payment options are flexible)* bec00015 | Neutral (given) | Label looks wrong | ফ্লেক্সিবল supports Positive, not Neutral, so nothing is marked. Flag it instead of relabelling (R13) |

## How to work

The marks only count if each person works alone, so these habits protect the agreement score.

- Work alone. Don't discuss any review with the other marker until the calibration call.
- Don't look at any model output or AI explanation until you have finished all your reviews.
- Spend about 30–60 seconds per review, and take a short break every 50 reviews.
- Put questions in the shared Questions file in Drive, with the review ID, instead of asking someone. Unaiza answers them for everyone at once.
- Never edit the review text or the label.

## Decisions to check in the pilot

These rules are first guesses. The pilot on 16 December tests them, and the rules that cause the most disagreement get rewritten for v2.

- [x] Mixed Neutral reviews: mark both sides (R7).
- [x] Emojis: the dataset has none, so the emoji rule is gone.
- [x] Banglish flag replaced by Reads machine-translated: only 16 of 8,685 reviews contain any English letters.
- [x] The examples are now real reviews from the dev split.
- [ ] Intensifiers: does skipping খুব and অনেক (R4) keep agreement high, or do markers keep including them?
- [ ] Wishes (R1, example 8): do markers treat "would be better if" phrases the same way?
- [ ] Label looks wrong: how often is it ticked? This feeds the label-noise estimate.

| Version | Date | Change |
| --- | --- | --- |
| v1.2 | 15 Dec 2026 | Marking moves from Label Studio to an Excel workbook |
| v1.1 | 14 Dec 2026 | Rules for mixed Neutral reviews, machine-translated text and punctuation; real examples; emoji rule and Banglish flag removed |
| v1 | 14 Dec 2026 | First draft for the pilot |
