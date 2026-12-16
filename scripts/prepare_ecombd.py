"""Prepare EComReviews-BD, the second dataset, for the faithfulness (honesty) test only: it gets no human marking.

Usage:
    python scripts/prepare_ecombd.py data/raw/EComReviews-BD/Product_Reviews_Main.xlsx data/ecombd

Written like prepare_data.py, whose cleaning and tokenization it imports, so word i means the same in both corpora:
`text` is the tokens joined by single spaces. Design decisions (keep in sync with the protocol):
- Input: `Reviews` and `Sentiment` from every sheet of Product_Reviews_Main.xlsx, with the sheet name as `category`.
  Sentiment 1 = Positive, 0 = Neutral, -1 = Negative. The English translation file is not used: its rows are not
  aligned with the main file. IDs are `ecb` + the review's position in the file, sheet by sheet (ecb00001 is the
  first review of the first sheet); `orig_row` is its Excel row within its sheet.
- Cleaning and tokenization are prepare_data.py's, plus three fixes for characters that do not occur in data/v1 and
  would break model input. U+FFFC (left by pasted images; BanglaBERT's normalizer deletes it) becomes a space. An em
  dash becomes a spaced hyphen, as the normalizer writes it (otherwise it splits the word around the dash in two).
  Tokens made only of zero-width joiners or non-joiners (left between the emojis of a sequence such as ❤️‍🔥) are
  dropped, because neither encoder's tokenizer gives them a subword.
- Reviews with no Bangla or Latin letter are dropped: emoji, digits or punctuation only, or letters of another script.
  Then duplicates, on prepare_data.py's punctuation-free lowercase key: a group whose copies carry different labels
  is dropped entirely; otherwise the first copy is kept.
- Script: Bangla (Bangla letters only), Mixed (Bangla and Latin letters), and for Latin-only reviews English or
  Banglish (script_of below). Bangla digits and the taka sign are not letters.
- Stratified 70/15/15 split by label and script, random_state 42. Test reviews with a TF-IDF cosine similarity of
  0.9 or more to a train review are reported, not removed.
- ecombd_test1000: 333 Positive, 333 Negative and 334 Neutral test reviews. Each label's quota is split across
  scripts in proportion to the test split's script mix within that label (largest remainder) and drawn with
  random_state 42 from the test reviews that both encoders read whole (at most 128 subwords, every word with at
  least one subword), so every word can be explained. This check loads both tokenizers and BanglaBERT's normalizer,
  and asserts that the normalizer leaves every review's token count unchanged, as notebook 01 does.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_data as P  # noqa: E402  (the shared cleaning and tokenization)

SEED = 42
LABEL_OF_SENTIMENT = {1: "Positive", 0: "Neutral", -1: "Negative"}
LABELS = ["Positive", "Negative", "Neutral"]
SCRIPTS = ["Bangla", "Mixed", "English", "Banglish"]
ANNOTATION_QUOTA = {"Positive": 333, "Negative": 333, "Neutral": 334}
NEAR_DUPLICATE_COSINE = 0.9
MAX_LENGTH = 128  # docs/protocol.md, Models table: the encoders' input length in subwords
ENCODERS = {"banglabert": "csebuetnlp/banglabert", "xlmr": "xlm-roberta-base"}

# Bangla letters and vowel signs (Unicode letters and marks of the Bengali block), not its digits or the taka sign
BN_LETTER = re.compile("[" + "".join(c for c in map(chr, range(0x0980, 0x0A00))
                                     if unicodedata.category(c)[0] in "LM") + "]")
JOINERS = "\u200c\u200d"  # zero-width non-joiner and joiner

# Romanized Bangla (Banglish) or English, for Latin-only reviews: see script_of
LEXICONS = Path(__file__).resolve().parent / "lexicons"


def read_words(name):
    with open(LEXICONS / name, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


ENGLISH_WORDS = read_words("english_top10k.txt")
BANGLISH_WORDS = read_words("banglish.txt")
NOT_BANGLISH = read_words("not_banglish.txt")
BANGLISH_ENDINGS = ("chi", "chhi", "ci", "si", "lam", "len", "chilo", "silo", "cilo", "che", "chhe", "cche", "sse",
                    "cce", "ben", "bo", "tesi", "tese", "chen", "sen", "gula", "gulo")
MIN_STEM = 3                  # letters before a Banglish ending (so Alam is not read as a verb)
MIN_BANGLISH_SHARE = 0.1      # of the words recognised as English or Banglish

# prepare_data.py's negators and contrast words, plus their common Banglish spellings
NEGATORS = P.NEGATORS | {"nai", "nei", "noy", "naa", "nah", "ni"}
CONTRAST = P.CONTRAST | {"kintu", "kinto", "tobe", "jodio", "jodiyo"}

RECORD_FIELDS = ["id", "orig_row", "label", "text", "tokens", "sentence", "english", "n_words", "script",
                 "has_emoji", "has_negator", "has_contrast", "category"]


def clean(raw):
    """prepare_data.clean, after the two character fixes above (U+FFFC to a space, em dash to a spaced hyphen)."""
    return P.clean(str(raw).replace("\ufffc", " ").replace("\u2014", " - "))


def tokenize(sentence):
    """prepare_data.tokenize, minus tokens made only of zero-width joiners or non-joiners."""
    return [t for t in P.tokenize(sentence) if t.strip(JOINERS)]


def latin_words(sentence):
    return re.findall(r"[a-z]+", sentence.lower())


def banglish_evidence(words):
    """(Banglish words, English words) among lowercase Latin words. A word is Banglish if it is in banglish.txt, or
    if it is in none of the three lists and ends in a Banglish verb or plural ending after at least MIN_STEM letters;
    English if it is in english_top10k.txt and not in banglish.txt. Other words count as neither."""
    n_banglish = n_english = 0
    for w in words:
        if w in BANGLISH_WORDS:
            n_banglish += 1
        elif w in ENGLISH_WORDS:
            n_english += 1
        elif w not in NOT_BANGLISH and any(w.endswith(e) and len(w) >= len(e) + MIN_STEM for e in BANGLISH_ENDINGS):
            n_banglish += 1
    return n_banglish, n_english


def script_of(sentence):
    """Bangla, Mixed, English or Banglish; None if the review has no Bangla or Latin letter. A Latin-only review is
    Banglish if at least one of its words is Banglish and Banglish words are at least MIN_BANGLISH_SHARE of the words
    recognised as English or Banglish; otherwise English."""
    bn, lat = bool(BN_LETTER.search(sentence)), bool(P.LATIN_CHAR.search(sentence))
    if bn and lat:
        return "Mixed"
    if bn:
        return "Bangla"
    if not lat:
        return None
    n_banglish, n_english = banglish_evidence(latin_words(sentence))
    banglish = n_banglish >= 1 and n_banglish >= MIN_BANGLISH_SHARE * (n_banglish + n_english)
    return "Banglish" if banglish else "English"


def read_reviews(src):
    """Every sheet's Reviews and Sentiment, in file order, with category, orig_row and id."""
    frames = []
    for sheet in pd.ExcelFile(src).sheet_names:
        d = pd.read_excel(src, sheet_name=sheet)[["Reviews", "Sentiment"]]
        d = d.rename(columns={"Reviews": "sentence_raw", "Sentiment": "label_raw"})
        d["category"] = sheet
        d["orig_row"] = d.index + 2  # Excel row number within the sheet (row 1 is the header)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["id"] = [f"ecb{i:05d}" for i in range(1, len(df) + 1)]
    return df


def add_fields(df):
    df = df.copy()
    df["label"] = df["label_raw"].map(LABEL_OF_SENTIMENT)
    df["sentence"] = df["sentence_raw"].map(clean)
    df["tokens"] = df["sentence"].map(tokenize)
    df["text"] = df["tokens"].map(" ".join)
    df["english"] = ""  # no translation is used (the English file is not row-aligned)
    df["n_words"] = df["tokens"].map(lambda t: len(P.word_tokens(t)))
    df["n_chars"] = df["sentence"].str.len()
    df["n_emoji"] = df["tokens"].map(lambda t: sum(bool(P.EMOJI.fullmatch(x)) for x in t))
    df["has_emoji"] = df["sentence"].map(lambda s: bool(P.EMOJI.search(s)))  # as prepare_data.py
    df["has_negator"] = df["tokens"].map(lambda t: any(w.lower() in NEGATORS for w in t))
    df["has_contrast"] = df["tokens"].map(lambda t: any(w.lower() in CONTRAST for w in t))
    df["key"] = df["tokens"].map(lambda t: "".join(P.word_tokens(t)).lower())
    df["has_letter"] = df["sentence"].map(lambda s: bool(BN_LETTER.search(s) or P.LATIN_CHAR.search(s)))
    df["has_any_letter"] = df["sentence"].map(lambda s: any(c.isalpha() for c in s))
    return df


def drop_no_letters(df):
    """(kept, dropped with a reason): reviews with no Bangla or Latin letter."""
    dropped = df[~df["has_letter"]].copy()
    dropped["reason"] = np.where(dropped["has_any_letter"], "letters of another script only",
                                 "no letters (emoji, digits or punctuation only)")
    return df[df["has_letter"]].copy(), dropped


def dedupe(df):
    """(kept, dropped with a reason), as prepare_data.py: on the punctuation-free lowercase key, a group with
    conflicting labels is dropped entirely; otherwise the first row (in file order) is kept."""
    df = df.sort_values("id")
    conflict = df.groupby("key")["label"].transform("nunique") > 1
    dropped_conflict = df[conflict].copy()
    dropped_conflict["reason"] = "same text, conflicting labels"
    kept = df[~conflict]
    extra = kept.duplicated("key", keep="first")
    dropped_dup = kept[extra].copy()
    dropped_dup["reason"] = "duplicate of an earlier row"
    return kept[~extra].copy(), pd.concat([dropped_conflict, dropped_dup])


def split(df):
    """Stratified 70/15/15 train/dev/test split by label and script, random_state 42."""
    strata = df["label"] + "|" + df["script"]
    rest, test = train_test_split(df, test_size=0.15, stratify=strata, random_state=SEED)
    train, dev = train_test_split(rest, test_size=0.15 / 0.85, stratify=strata[rest.index], random_state=SEED)
    return {"train": train.sort_values("id"), "dev": dev.sort_values("id"), "test": test.sort_values("id")}


def near_duplicates(train, test, threshold=NEAR_DUPLICATE_COSINE):
    """For each test review, its most similar train review by TF-IDF cosine over lowercase words (punctuation and
    emoji left out); the pairs at or above the threshold, most similar first."""
    def words(tokens):
        return " ".join(w.lower() for w in P.word_tokens(tokens))
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, sublinear_tf=True)
    x = vec.fit_transform(pd.concat([train["tokens"], test["tokens"]]).map(words))
    x_train, x_test = x[:len(train)], x[len(train):]
    sims = (x_test @ x_train.T).tocsr()
    best = np.asarray(sims.max(axis=1).todense()).ravel()
    which = np.asarray(sims.argmax(axis=1)).ravel()
    pairs = pd.DataFrame({
        "test_id": test["id"].to_numpy(), "train_id": train["id"].to_numpy()[which], "cosine": best.round(4),
        "test_label": test["label"].to_numpy(), "train_label": train["label"].to_numpy()[which],
        "test_script": test["script"].to_numpy(),
        "test_text": test["text"].to_numpy(), "train_text": train["text"].to_numpy()[which]})
    return pairs[pairs["cosine"] >= threshold].sort_values(["cosine", "test_id"], ascending=[False, True])


def largest_remainder(total, shares):
    """Split an integer total in proportion to shares (dict), rounding by largest remainder; ties go in key order."""
    keys = list(shares)
    weight = np.array([shares[k] for k in keys], dtype=float)
    exact = total * weight / weight.sum()
    out = np.floor(exact).astype(int)
    for i in sorted(range(len(keys)), key=lambda i: (-(exact[i] - out[i]), i))[: total - out.sum()]:
        out[i] += 1
    return {k: int(n) for k, n in zip(keys, out)}


def sample_annotation(test, eligible, quota=ANNOTATION_QUOTA):
    """The annotation set: each label's quota split across scripts as the test split's script mix within that
    label, drawn with random_state 42 from the eligible test reviews. Returns (sample, allocation)."""
    picks, allocation = [], {}
    for label, n_label in quota.items():
        mix = test[test["label"] == label]["script"].value_counts()
        allocation[label] = largest_remainder(n_label, {s: int(mix.get(s, 0)) for s in SCRIPTS})
        for script, n in allocation[label].items():
            pool = eligible[(eligible["label"] == label) & (eligible["script"] == script)]
            assert len(pool) >= n, f"only {len(pool)} eligible {label} {script} test reviews for {n} places"
            if n:
                picks.append(pool.sample(n, random_state=SEED))
    return pd.concat(picks).sort_values("id"), allocation


def token_kind(token):
    """emoji, punctuation (prepare_data.py's punctuation tokens) or word (everything else)."""
    if P.EMOJI.fullmatch(token):
        return "emoji"
    return "punctuation" if P.PUNCT_TOKEN.match(token) else "word"


TOKEN_KINDS = ["word", "emoji", "punctuation"]


def model_input_check(df):
    """What the encoders make of every review, as notebooks 01 and 02 build their input (BanglaBERT: each token
    normalized on its own; XLM-R: the tokens as they are). Asserts that the normalizer turns every token into exactly
    one non-empty token, so notebook 01's token-count assert holds. Returns per-review columns (subword counts,
    whether the review fits whole, [UNK] subwords, tokens with an [UNK] by kind) and normalizer stats."""
    from normalizer import normalize
    from transformers import AutoTokenizer
    import faithfulness as F

    normed = {t: normalize(t) for t in dict.fromkeys(t for ts in df["tokens"] for t in ts)}
    broken = {t: n for t, n in normed.items() if len(n.split()) != 1}
    assert not broken, f"the normalizer empties or splits {len(broken)} distinct tokens"
    bb_words = [[normed[t] for t in ts] for ts in df["tokens"]]
    assert all(len(" ".join(w).split()) == len(w) for w in bb_words)  # notebook 01's assert
    norm_stats = {"reviews": int(len(df)), "tokens": int(sum(len(t) for t in df["tokens"])),
                  "distinct_tokens": len(normed), "distinct_tokens_changed": sum(k != v for k, v in normed.items()),
                  "distinct_tokens_emptied_or_split": 0,
                  "distinct_tokens_checked_by_kind": counts(pd.Series([token_kind(t) for t in normed]))}
    latin = [t for t in normed if P.LATIN_CHAR.search(t) and not BN_LETTER.search(t)]
    norm_stats["distinct_latin_tokens_checked"] = len(latin)

    kinds = [[token_kind(t) for t in ts] for ts in df["tokens"]]
    out = {f"n_{k}_tokens": [ks.count(k) for ks in kinds] for k in TOKEN_KINDS}
    for key, hf_name in ENCODERS.items():
        tok = AutoTokenizer.from_pretrained(hf_name)
        word_lists = bb_words if key == "banglabert" else [list(t) for t in df["tokens"]]
        n_sub, fits, n_unk, n_pieces = [], [], [], []
        unk_by_kind = {k: [] for k in TOKEN_KINDS}
        for words, review_kinds in zip(word_lists, kinds):
            text = " ".join(words)
            full = tok(text, return_offsets_mapping=True, return_special_tokens_mask=True)
            cut = tok(text, truncation=True, max_length=MAX_LENGTH, return_offsets_mapping=True,
                      return_special_tokens_mask=True)
            owners = F.subword_words(cut["offset_mapping"], cut["special_tokens_mask"], F.word_spans(words))
            n_sub.append(len(full["input_ids"]))
            fits.append(len(full["input_ids"]) <= MAX_LENGTH
                        and set(o for o in owners if o is not None) == set(range(len(words))))
            pieces = [i for i, s in zip(full["input_ids"], full["special_tokens_mask"]) if not s]
            n_pieces.append(len(pieces))
            n_unk.append(sum(i == tok.unk_token_id for i in pieces))
            full_owners = F.subword_words(full["offset_mapping"], full["special_tokens_mask"], F.word_spans(words))
            with_unk = {o for o, i, s in zip(full_owners, full["input_ids"], full["special_tokens_mask"])
                        if not s and i == tok.unk_token_id and o is not None}
            for k in TOKEN_KINDS:
                unk_by_kind[k].append(sum(review_kinds[o] == k for o in with_unk))
        out[f"{key}_subwords"] = n_sub
        out[f"{key}_fits"] = fits
        out[f"{key}_pieces"] = n_pieces
        out[f"{key}_unk"] = n_unk
        for k in TOKEN_KINDS:
            out[f"{key}_{k}_tokens_with_unk"] = unk_by_kind[k]
    return pd.DataFrame(out, index=df.index), norm_stats


def describe(x):
    return P.describe(x) if len(x) else {}


def counts(series):
    return {str(k): int(v) for k, v in series.value_counts().items()}


def crosstab(df, rows, cols, row_order, col_order):
    t = pd.crosstab(df[rows], df[cols]).reindex(index=row_order, columns=col_order, fill_value=0)
    return {r: {c: int(t.loc[r, c]) for c in col_order} for r in row_order}


def main(src, out):
    out = Path(out)
    for sub in ["splits", "annotation"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    raw = read_reviews(src)
    audit = {"source_file": Path(src).name, "sheets": int(raw["category"].nunique()), "rows_in_file": int(len(raw))}
    audit["missing"] = {"Reviews": int(raw["sentence_raw"].isna().sum()), "Sentiment": int(raw["label_raw"].isna().sum())}
    audit["raw_label_values"] = {str(k): int(v) for k, v in raw["label_raw"].value_counts(dropna=False).items()}
    assert raw["sentence_raw"].notna().all() and raw["label_raw"].isin(list(LABEL_OF_SENTIMENT)).all(), \
        "missing reviews or unexpected Sentiment values"
    df = add_fields(raw)
    assert (df["sentence"] != "").all() and df["tokens"].map(len).gt(0).all()
    steps = [{"step": "rows in the file", "rows": int(len(df)), "labels": counts(df["label"])}]

    # ---------------- drop reviews with no Bangla or Latin letter ----------------
    df, dropped_letters = drop_no_letters(df)
    steps.append({"step": "dropped: no Bangla or Latin letter", "dropped": int(len(dropped_letters)),
                  "rows": int(len(df)), "labels": counts(df["label"])})

    # ---------------- duplicates ----------------
    groups = df.groupby("key")
    audit["duplicate_groups"] = int((groups.size() > 1).sum())
    audit["rows_in_duplicate_groups"] = int((groups["key"].transform("size") > 1).sum())
    audit["duplicate_groups_with_conflicting_labels"] = int(((groups.size() > 1) & (groups["label"].nunique() > 1)).sum())
    audit["rows_in_exact_duplicate_groups"] = int(df.duplicated("sentence_raw", keep=False).sum())
    clean_df, dropped_dups = dedupe(df)
    conflict = dropped_dups["reason"] == "same text, conflicting labels"
    n_conflict = int(conflict.sum())
    steps.append({"step": "dropped: every copy of a text with conflicting labels", "dropped": n_conflict,
                  "rows": int(len(df) - n_conflict), "labels": counts(df.loc[~df["id"].isin(dropped_dups.loc[conflict, "id"]), "label"])})
    steps.append({"step": "dropped: later copies of a duplicated text", "dropped": int(len(dropped_dups) - n_conflict),
                  "rows": int(len(clean_df)), "labels": counts(clean_df["label"])})
    audit["steps"] = steps

    dropped = pd.concat([dropped_letters, dropped_dups]).sort_values("id")
    dropped[["id", "category", "orig_row", "label", "sentence", "reason"]].to_csv(
        out / "dropped_rows.csv", index=False, encoding="utf-8-sig")
    audit["dropped_by_reason"] = counts(dropped["reason"])

    # ---------------- script ----------------
    clean_df["script"] = clean_df["sentence"].map(script_of)
    assert clean_df["script"].notna().all()
    audit["rows_after_cleaning"] = int(len(clean_df))
    audit["label_counts"] = {l: int((clean_df["label"] == l).sum()) for l in LABELS}
    audit["script_counts"] = {s: int((clean_df["script"] == s).sum()) for s in SCRIPTS}
    audit["labels_by_script"] = crosstab(clean_df, "script", "label", SCRIPTS, LABELS)
    latin = clean_df[clean_df["script"].isin(["English", "Banglish"])]
    evidence = latin["sentence"].map(lambda s: banglish_evidence(latin_words(s)))
    audit["script_rule"] = {
        "english_words": len(ENGLISH_WORDS), "banglish_words": len(BANGLISH_WORDS), "not_banglish_words": len(NOT_BANGLISH),
        "banglish_endings": list(BANGLISH_ENDINGS), "min_stem": MIN_STEM, "min_banglish_share": MIN_BANGLISH_SHARE,
        "latin_only_reviews": int(len(latin)),
        "latin_only_with_no_recognised_word": int(sum(b + e == 0 for b, e in evidence)),
        "latin_only_with_some_banglish_but_english": int(sum(b >= 1 and s == "English"
                                                             for (b, _), s in zip(evidence, latin["script"]))),
    }

    # ---------------- lengths, emoji, flags, categories ----------------
    audit["words_per_review"] = describe(clean_df["n_words"])
    audit["words_per_review_by_label"] = {l: describe(clean_df.loc[clean_df["label"] == l, "n_words"]) for l in LABELS}
    audit["words_per_review_by_script"] = {s: describe(clean_df.loc[clean_df["script"] == s, "n_words"]) for s in SCRIPTS}
    audit["chars_per_review"] = describe(clean_df["n_chars"])
    audit["reviews_under_3_words"] = int((clean_df["n_words"] < 3).sum())
    audit["reviews_over_50_words"] = int((clean_df["n_words"] > 50).sum())
    audit["with_emoji"] = int(clean_df["has_emoji"].sum())
    audit["emoji_tokens"] = int(clean_df["n_emoji"].sum())
    audit["with_emoji_by_script"] = {s: int(clean_df.loc[clean_df["script"] == s, "has_emoji"].sum()) for s in SCRIPTS}
    audit["with_emoji_by_label"] = {l: int(clean_df.loc[clean_df["label"] == l, "has_emoji"].sum()) for l in LABELS}
    audit["with_negator_by_label_pct"] = {l: round(100 * clean_df.loc[clean_df["label"] == l, "has_negator"].mean(), 1)
                                          for l in LABELS}
    audit["with_contrast_word_by_label_pct"] = {
        l: round(100 * clean_df.loc[clean_df["label"] == l, "has_contrast"].mean(), 1) for l in LABELS}
    categories = list(dict.fromkeys(raw["category"]))
    kept_by_cat = crosstab(clean_df, "category", "label", categories, LABELS)
    audit["categories"] = {c: {"rows_in_file": int((raw["category"] == c).sum()),
                               "kept": int((clean_df["category"] == c).sum()), **kept_by_cat[c]} for c in categories}

    # ---------------- model input: normalizer, length in subwords, [UNK] ----------------
    checks, audit_norm = model_input_check(clean_df)
    clean_df = clean_df.join(checks)
    clean_df["fits_both"] = clean_df["banglabert_fits"] & clean_df["xlmr_fits"]
    model_input = {"normalizer": audit_norm, "max_length": MAX_LENGTH}
    totals = clean_df.groupby("script").sum(numeric_only=True)

    def share(s, part, whole):
        return round(100 * totals.loc[s, part] / max(1, totals.loc[s, whole]), 2)

    for key in ENCODERS:
        model_input[key] = {
            "over_max_length": {s: int((clean_df.loc[clean_df["script"] == s, f"{key}_subwords"] > MAX_LENGTH).sum())
                                for s in SCRIPTS},
            "subwords_per_review": describe(clean_df[f"{key}_subwords"]),
            "unk_share_of_subwords_pct": {s: share(s, f"{key}_unk", f"{key}_pieces") for s in SCRIPTS},
            **{f"{k}_tokens_with_unk_pct": {s: share(s, f"{key}_{k}_tokens_with_unk", f"n_{k}_tokens") for s in SCRIPTS}
               for k in TOKEN_KINDS},
        }
    model_input["fit_both_encoders_whole"] = int(clean_df["fits_both"].sum())
    audit["model_input"] = model_input

    # ---------------- split ----------------
    splits = split(clean_df)
    audit["split_sizes"] = {k: int(len(v)) for k, v in splits.items()}
    audit["split_label_counts"] = {k: {l: int((v["label"] == l).sum()) for l in LABELS} for k, v in splits.items()}
    audit["split_script_counts"] = {k: {s: int((v["script"] == s).sum()) for s in SCRIPTS} for k, v in splits.items()}
    keys = {k: set(v["key"]) for k, v in splits.items()}
    audit["key_overlap_between_splits"] = {"train_dev": len(keys["train"] & keys["dev"]),
                                           "train_test": len(keys["train"] & keys["test"]),
                                           "dev_test": len(keys["dev"] & keys["test"])}
    assert not any(audit["key_overlap_between_splits"].values())
    for name, part in splits.items():
        part[RECORD_FIELDS].to_json(out / "splits" / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        part[[c for c in RECORD_FIELDS if c != "tokens"]].to_csv(
            out / "splits" / f"{name}.csv", index=False, encoding="utf-8-sig")

    near = near_duplicates(splits["train"], splits["test"])
    near.to_csv(out / "near_duplicates_test_train.csv", index=False, encoding="utf-8-sig")
    audit["near_duplicates_test_train"] = {
        "cosine_threshold": NEAR_DUPLICATE_COSINE,
        "how": "TF-IDF (sublinear tf) over lowercase words, punctuation and emoji left out, fitted on train and test",
        "test_reviews_with_one": int(len(near)),
        "share_of_test_pct": round(100 * len(near) / len(splits["test"]), 1),
        "same_label": int((near["test_label"] == near["train_label"]).sum()),
        "by_script": {s: int((near["test_script"] == s).sum()) for s in SCRIPTS},
        "removed": False,
    }

    # ---------------- annotation set ----------------
    test = splits["test"]
    eligible = test[test["fits_both"]]
    ann, allocation = sample_annotation(test, eligible)
    assert len(ann) == sum(ANNOTATION_QUOTA.values()) and ann["id"].is_unique
    ann[RECORD_FIELDS].to_json(out / "annotation" / "ecombd_test1000.jsonl", orient="records", lines=True,
                               force_ascii=False)
    ann[["id", "label", "script", "category", "text"]].to_csv(
        out / "annotation" / "ecombd_test1000.csv", index=False, encoding="utf-8-sig")
    audit["annotation"] = {
        "file": "annotation/ecombd_test1000.jsonl",
        "quota": ANNOTATION_QUOTA,
        "allocation_by_label_and_script": allocation,
        "test_reviews": int(len(test)),
        "test_reviews_that_do_not_fit_both_encoders": int((~test["fits_both"]).sum()),
        "label_counts": {l: int((ann["label"] == l).sum()) for l in LABELS},
        "script_counts": {s: int((ann["script"] == s).sum()) for s in SCRIPTS},
        "words_per_review": describe(ann["n_words"]),
        "with_emoji": int(ann["has_emoji"].sum()),
        "categories": counts(ann["category"]),
        "near_duplicate_of_train": int(ann["id"].isin(near["test_id"]).sum()),
    }

    # ---------------- script check sheet ----------------
    sample = latin.sample(200, random_state=SEED).sort_values("id")
    check = pd.DataFrame({"id": sample["id"], "review": sample["sentence"], "predicted": sample["script"], "correct": ""})
    check.to_csv(out / "script_check.csv", index=False, encoding="utf-8-sig")
    audit["script_check"] = {"file": "script_check.csv", "rows": int(len(check)), "predicted": counts(check["predicted"])}

    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit_report.md").write_text(report(audit), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ["steps", "label_counts", "script_counts", "split_sizes",
                                            "near_duplicates_test_train", "annotation"]}, ensure_ascii=False, indent=2))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pct(n, total):
    return f"{n:,} ({100 * n / total:.1f}%)" if total else "0"


def report(a):
    n = a["rows_after_cleaning"]
    lengths = a["words_per_review"]
    mi = a["model_input"]
    nd = a["near_duplicates_test_train"]
    ann = a["annotation"]
    parts = [f"""# Data audit: EComReviews-BD

Source: Mendeley Data, DOI 10.17632/77dpfy4h9p.1 (CC BY 4.0), version 1. File `{a['source_file']}`, {a['sheets']} sheets (one per product category), of which only `Reviews` and `Sentiment` are used. Built by `scripts/prepare_ecombd.py` (seed {SEED}); every number is in `audit.json`. This dataset gets no human marking: it is for the faithfulness tests only.

## Steps

""", table(["Step", "Dropped", "Reviews left", "Positive", "Negative", "Neutral"],
            [[s["step"], f"{s.get('dropped', ''):,}" if "dropped" in s else "", f"{s['rows']:,}",
              *[f"{s['labels'].get(l, 0):,}" if "labels" in s else "" for l in LABELS]] for s in a["steps"]]),
        f"""

Dropped rows, with their reason, are in `dropped_rows.csv`: {', '.join(f'{k} {v:,}' for k, v in a['dropped_by_reason'].items())}. Duplicates were found on the punctuation-free lowercase key: {a['duplicate_groups']:,} groups holding {a['rows_in_duplicate_groups']:,} rows, {a['duplicate_groups_with_conflicting_labels']:,} of them with conflicting labels (every copy dropped).

## Labels by script

""", table(["Script", "Reviews", *LABELS],
            [[s, pct(a["script_counts"][s], n), *[f"{a['labels_by_script'][s][l]:,}" for l in LABELS]] for s in SCRIPTS]
            + [["All", f"{n:,}", *[f"{a['label_counts'][l]:,}" for l in LABELS]]]),
        f"""

Bangla means Bangla letters only, Mixed means Bangla and Latin letters, and a Latin-only review is Banglish or English by the rule below. Bangla digits and the taka sign do not count as letters.

## Lengths, emojis and flags

""", table(["Item", "Value"], [
            ["Words per review (punctuation and emoji left out)",
             f"median {lengths['median']:g} (middle half {lengths['p25']:g} to {lengths['p75']:g}), mean {lengths['mean']}, 95th percentile {lengths['p95']:g}, max {lengths['max']}"],
            ["Median words by script", ", ".join(f"{s} {a['words_per_review_by_script'][s]['median']:g}" for s in SCRIPTS)],
            ["Median words by label", ", ".join(f"{l} {a['words_per_review_by_label'][l]['median']:g}" for l in LABELS)],
            ["Reviews under 3 words", f"{a['reviews_under_3_words']:,}"],
            ["Reviews over 50 words", f"{a['reviews_over_50_words']:,}"],
            ["Reviews with an emoji", f"{pct(a['with_emoji'], n)}; {a['emoji_tokens']:,} emoji tokens"],
            ["Reviews with an emoji, by script", ", ".join(f"{s} {a['with_emoji_by_script'][s]:,}" for s in SCRIPTS)],
            ["Has a contrast word (কিন্তু, তবে, but, kintu, tobe...)",
             ", ".join(f"{l} {a['with_contrast_word_by_label_pct'][l]}%" for l in LABELS)],
            ["Has a negator (না, নেই, not, no, na, nai...)", ", ".join(f"{l} {a['with_negator_by_label_pct'][l]}%" for l in LABELS)],
        ]), """

## Categories

""", table(["Category (sheet)", "Rows in file", "Kept", *LABELS],
            [[c, f"{v['rows_in_file']:,}", f"{v['kept']:,}", *[f"{v[l]:,}" for l in LABELS]] for c, v in a["categories"].items()]),
        f"""

## Frozen splits

Stratified by label and script, 70/15/15, `random_state=42`. No text appears in more than one split (checked on the punctuation-free key).

""", table(["Split", "Reviews", *LABELS, *SCRIPTS],
            [[k, f"{a['split_sizes'][k]:,}", *[f"{a['split_label_counts'][k][l]:,}" for l in LABELS],
              *[f"{a['split_script_counts'][k][s]:,}" for s in SCRIPTS]] for k in ["train", "dev", "test"]]),
        f"""

**Near-duplicates between test and train:** {nd['test_reviews_with_one']:,} test reviews ({nd['share_of_test_pct']}%) have a train review with a cosine similarity of {nd['cosine_threshold']} or more ({nd['how']}); {nd['same_label']:,} of these pairs share a label. By script: {', '.join(f'{s} {v:,}' for s, v in nd['by_script'].items())}. They are listed in `near_duplicates_test_train.csv` and are not removed.

## Annotation set (`{ann['file']}`)

{sum(ann['quota'].values()):,} test reviews: {', '.join(f'{l} {ann["quota"][l]}' for l in LABELS)}. Within each label, the places are split across scripts in proportion to that label's script mix in the test split (largest remainder), then drawn with `random_state=42` from the test reviews that both encoders read whole: at most {mi['max_length']} subwords, every word with at least one subword. {ann['test_reviews_that_do_not_fit_both_encoders']:,} of the {ann['test_reviews']:,} test reviews do not fit and cannot be drawn. {ann['near_duplicate_of_train']} drawn reviews have a near-duplicate in train.

""", table(["Label", *SCRIPTS, "All"],
            [[l, *[str(ann["allocation_by_label_and_script"][l][s]) for s in SCRIPTS], str(ann["label_counts"][l])] for l in LABELS]
            + [["All", *[str(ann["script_counts"][s]) for s in SCRIPTS], str(sum(ann["label_counts"].values()))]]),
        f"""

## Model input

BanglaBERT's normalizer, applied to each token on its own as in notebooks 01 and 02, turns every one of the {mi['normalizer']['distinct_tokens']:,} distinct tokens ({', '.join(f'{v:,} {k}' for k, v in mi['normalizer']['distinct_tokens_checked_by_kind'].items())}; {mi['normalizer']['distinct_latin_tokens_checked']:,} in Latin letters) into exactly one non-empty token, so notebook 01's token-count check holds for all {mi['normalizer']['reviews']:,} reviews. It changes {mi['normalizer']['distinct_tokens_changed']:,} of them.

""", table(["Encoder", "Script", "Reviews over 128 subwords", "[UNK] share of subwords", "Words with an [UNK]", "Emoji with an [UNK]"],
            [[k, s, f"{mi[k]['over_max_length'][s]:,}", f"{mi[k]['unk_share_of_subwords_pct'][s]}%",
              f"{mi[k]['word_tokens_with_unk_pct'][s]}%", f"{mi[k]['emoji_tokens_with_unk_pct'][s]}%"]
             for k in ENCODERS for s in SCRIPTS]),
        f"""

{mi['fit_both_encoders_whole']:,} of the {n:,} reviews fit both encoders whole. A word here is any token that is not punctuation or an emoji, and has an [UNK] if any of its subwords is [UNK].

## Script rule (English or Banglish)

A Latin-only review is **Banglish** if at least one of its words is Banglish and Banglish words make up at least {int(100 * a['script_rule']['min_banglish_share'])}% of its words recognised as English or Banglish; otherwise it is **English**. Words are the lowercase runs of a to z.

- A word is Banglish if it is in `scripts/lexicons/banglish.txt` ({a['script_rule']['banglish_words']:,} words, built by hand from this corpus, see its header), or if it is in none of the three word lists and ends in a Banglish verb or plural ending ({', '.join('-' + e for e in a['script_rule']['banglish_endings'])}) after at least {a['script_rule']['min_stem']} letters.
- A word is English if it is in `scripts/lexicons/english_top10k.txt` (the {a['script_rule']['english_words']:,} most frequent English words in wordfreq 3.1.1) and not in the Banglish list.
- Brands, tech terms, English typos, abbreviations, Arabic phrases (alhamdulillah), the currency (taka, tk) and the address terms vai and bhai count as neither (`scripts/lexicons/not_banglish.txt`, {a['script_rule']['not_banglish_words']:,} words).

{a['script_rule']['latin_only_with_no_recognised_word']:,} of the {a['script_rule']['latin_only_reviews']:,} Latin-only reviews have no recognised word and count as English; {a['script_rule']['latin_only_with_some_banglish_but_english']:,} have a Banglish word but stay English because it is under the {int(100 * a['script_rule']['min_banglish_share'])}% share. `script_check.csv` holds {a['script_check']['rows']} random Latin-only reviews ({', '.join(f'{k} {v}' for k, v in a['script_check']['predicted'].items())}) with the predicted label: type 1 under `correct` if it is right and 0 if not, to estimate the rule's accuracy.

## Preprocessing decisions

- Cleaning and tokenization are those of `prepare_data.py` (Unicode NFC, whitespace collapsed, punctuation and emojis split off as their own tokens; `text` is the tokens joined by single spaces, so word *i* is always the *i*-th whitespace token), plus three fixes for characters that are not in data/v1: U+FFFC becomes a space, an em dash becomes a spaced hyphen (as BanglaBERT's normalizer writes it), and tokens made only of zero-width joiners or non-joiners are dropped.
- `english` is empty: the dataset's English file is not used, because its rows are not aligned with the main file.
- IDs are `ecb` + the review's position in the file, sheet by sheet (`ecb00001` is the first review of the first sheet); `orig_row` is its Excel row within the sheet named by `category`.
- `has_negator` and `has_contrast` use prepare_data.py's word lists plus Banglish spellings (nai, nei, noy; kintu, tobe, jodio).
"""]
    return "".join(parts)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
