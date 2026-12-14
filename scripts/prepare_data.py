"""Audit BanglaEcomReviewCorpus v2 and build the frozen splits.

Covers plan tasks 1.4 (data audit) and 1.6 (frozen preprocessing + split),
and prepares the pilot set (100 dev items) and the annotation set
(1,000 test items) plus Label Studio import files.

Usage:
    python prepare_data.py <path/to/BanglaEcomReviewCorpus.xlsx> <output_dir>

Design decisions (keep in sync with the protocol):
- Text is Unicode NFC-normalised, whitespace-collapsed, and punctuation and
  emojis are split off as their own tokens. `text` is the tokens joined by
  single spaces, so word i is always the i-th whitespace token. Models,
  explainers, Label Studio and the metrics all use this same `text`.
- The BanglaBERT normaliser (csebuetnlp/normalizer) is NOT applied here. It is
  applied at model-input time in the training notebook, which must check that
  it leaves the number of tokens unchanged.
- Duplicates are found on a key with punctuation and spaces removed. A group
  with one label keeps its first row; a group with conflicting labels is
  dropped entirely.
- Stratified 70/15/15 split by label, random_state=42.
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

BN_CHAR = re.compile(r"[ঀ-৿]")
LATIN_CHAR = re.compile(r"[A-Za-z]")
EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U0001F000-\U0001F2FF☀-➿⬀-⯿]️?"
)
# Danda, double danda, the currency sign often typed as a danda, and common punctuation
PUNCT = re.compile(r"([।॥৷,;:!?\"“”‘’()\[\]{}…|])")
DOT = re.compile(r"(?<![0-9০-৯])\.|\.(?![0-9০-৯])")
PUNCT_TOKEN = re.compile(r"^[।॥৷,;:!?\"“”‘’()\[\]{}…|.\-]+$")


def nfc(s):
    return unicodedata.normalize("NFC", s)


NEGATORS = {nfc(w) for w in ["না", "নেই", "নাই", "নয়", "নি", "not", "no", "na"]}
CONTRAST = {nfc(w) for w in ["কিন্তু", "কিন্ত", "তবে", "যদিও", "অথচ", "তবুও", "but", "however"]}


def clean(s):
    s = nfc(str(s)).replace(" ", " ").replace("﻿", "")
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s):
    s = EMOJI.sub(lambda m: f" {m.group(0)} ", s)
    s = PUNCT.sub(r" \1 ", s)
    s = DOT.sub(" . ", s)
    return s.split()


def word_tokens(tokens):
    return [t for t in tokens if not PUNCT_TOKEN.match(t) and not EMOJI.fullmatch(t)]


def script_of(s):
    bn, lat = bool(BN_CHAR.search(s)), bool(LATIN_CHAR.search(s))
    if bn and lat:
        return "Bangla + Latin mixed"
    if lat:
        return "Latin only"
    if bn:
        return "Bangla only"
    return "Neither"


def describe(x):
    x = np.asarray(x)
    return {
        "min": int(x.min()), "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
        "mean": round(float(x.mean()), 2), "p75": float(np.percentile(x, 75)),
        "p95": float(np.percentile(x, 95)), "max": int(x.max()),
    }


def main(src, out):
    out = Path(out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    (out / "annotation").mkdir(parents=True, exist_ok=True)
    (out / "label_studio").mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(src, sheet_name=0)
    df = df.rename(columns={"Sentence": "sentence_raw", "Sentiment": "label_raw",
                            "English Translation": "english"})
    df["orig_row"] = df.index + 2  # Excel row number (row 1 is the header)
    audit = {"source_file": Path(src).name, "rows_in_file": int(len(df))}

    audit["missing"] = {c: int(df[c].isna().sum()) for c in ["sentence_raw", "label_raw", "english"]}
    audit["raw_label_values"] = {str(k): int(v) for k, v in df["label_raw"].value_counts(dropna=False).items()}

    df = df[df["sentence_raw"].notna() & df["label_raw"].notna()].copy()
    df["label"] = df["label_raw"].astype(str).str.strip().str.capitalize()
    df["sentence"] = df["sentence_raw"].astype(str).map(clean)
    df = df[df["sentence"] != ""].copy()
    df["english"] = df["english"].fillna("").astype(str).map(clean)

    df["tokens"] = df["sentence"].map(tokenize)
    df["text"] = df["tokens"].map(" ".join)
    df["n_words"] = df["tokens"].map(lambda t: len(word_tokens(t)))
    df["n_chars"] = df["sentence"].str.len()
    df["script"] = df["sentence"].map(script_of)
    df["has_emoji"] = df["sentence"].map(lambda s: bool(EMOJI.search(s)))
    df["has_negator"] = df["tokens"].map(lambda t: any(w.lower() in NEGATORS for w in t))
    df["has_contrast"] = df["tokens"].map(lambda t: any(w.lower() in CONTRAST for w in t))
    df["has_zero_width"] = df["sentence"].str.contains("[‌‍]", regex=True)
    df["key"] = df["tokens"].map(lambda t: "".join(word_tokens(t)).lower())

    # ---------------- audit (before dedupe) ----------------
    audit["rows_after_dropping_empty"] = int(len(df))
    audit["label_counts"] = {k: int(v) for k, v in df["label"].value_counts().items()}
    audit["words_per_review"] = describe(df["n_words"])
    audit["words_per_review_by_label"] = {l: describe(g["n_words"]) for l, g in df.groupby("label")}
    audit["chars_per_review"] = describe(df["n_chars"])
    audit["reviews_under_3_words"] = int((df["n_words"] < 3).sum())
    audit["script_mix"] = {k: int(v) for k, v in df["script"].value_counts().items()}
    audit["with_emoji"] = int(df["has_emoji"].sum())
    audit["with_zero_width_joiner_chars"] = int(df["has_zero_width"].sum())
    audit["with_negator_by_label_pct"] = {
        l: round(100 * g["has_negator"].mean(), 1) for l, g in df.groupby("label")}
    audit["with_contrast_word_by_label_pct"] = {
        l: round(100 * g["has_contrast"].mean(), 1) for l, g in df.groupby("label")}
    audit["english_translation_present"] = int((df["english"] != "").sum())

    exact_dup = df.duplicated("sentence_raw", keep=False)
    audit["rows_in_exact_duplicate_groups"] = int(exact_dup.sum())
    groups = df.groupby("key")
    sizes = groups["label"].transform("size")
    nlab = groups["label"].transform("nunique")
    audit["rows_in_duplicate_groups_after_normalising"] = int((sizes > 1).sum())
    audit["duplicate_groups"] = int((groups.size() > 1).sum())
    audit["duplicate_groups_with_conflicting_labels"] = int(((groups.size() > 1) & (groups["label"].nunique() > 1)).sum())

    # ---------------- dedupe ----------------
    conflict = nlab > 1
    dropped_conflict = df[conflict].copy()
    dropped_conflict["reason"] = "same text, conflicting labels"
    kept = df[~conflict].sort_values("orig_row")
    dup_extra = kept.duplicated("key", keep="first")
    dropped_dup = kept[dup_extra].copy()
    dropped_dup["reason"] = "duplicate of an earlier row"
    clean_df = kept[~dup_extra].copy()
    dropped = pd.concat([dropped_conflict, dropped_dup]).sort_values("orig_row")
    dropped[["orig_row", "label", "sentence", "reason"]].to_csv(
        out / "dropped_rows.csv", index=False, encoding="utf-8-sig")
    audit["dropped_conflicting_label_rows"] = int(len(dropped_conflict))
    audit["dropped_duplicate_rows"] = int(len(dropped_dup))
    audit["rows_after_dedupe"] = int(len(clean_df))
    audit["label_counts_after_dedupe"] = {k: int(v) for k, v in clean_df["label"].value_counts().items()}

    clean_df["id"] = clean_df["orig_row"].map(lambda r: f"bec{r:05d}")

    # ---------------- split ----------------
    rest, test = train_test_split(clean_df, test_size=0.15, stratify=clean_df["label"], random_state=SEED)
    train, dev = train_test_split(rest, test_size=0.15 / 0.85, stratify=rest["label"], random_state=SEED)
    splits = {"train": train, "dev": dev, "test": test}
    audit["split_sizes"] = {k: int(len(v)) for k, v in splits.items()}
    audit["split_label_counts"] = {k: {l: int(c) for l, c in v["label"].value_counts().items()}
                                   for k, v in splits.items()}

    keys = {k: set(v["key"]) for k, v in splits.items()}
    audit["key_overlap_between_splits"] = {
        "train_dev": len(keys["train"] & keys["dev"]),
        "train_test": len(keys["train"] & keys["test"]),
        "dev_test": len(keys["dev"] & keys["test"]),
    }

    cols = ["id", "orig_row", "label", "text", "tokens", "sentence", "english", "n_words",
            "script", "has_emoji", "has_negator", "has_contrast"]
    for name, part in splits.items():
        part = part.sort_values("orig_row")
        part[cols].to_json(out / "splits" / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        part[[c for c in cols if c != "tokens"]].to_csv(
            out / "splits" / f"{name}.csv", index=False, encoding="utf-8-sig")

    # ---------------- pilot + annotation sets ----------------
    pilot, _ = train_test_split(dev, train_size=100, stratify=dev["label"], random_state=SEED)
    n_ann = min(1000, len(test))
    if n_ann < len(test):
        ann, _ = train_test_split(test, train_size=n_ann, stratify=test["label"], random_state=SEED)
    else:
        ann = test
    for name, part in {"pilot_dev100": pilot, "annotate_test1000": ann}.items():
        part = part.sort_values("orig_row")
        part[cols].to_json(out / "annotation" / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        part[["id", "label", "text", "english"]].to_csv(
            out / "annotation" / f"{name}.csv", index=False, encoding="utf-8-sig")
        # Label Studio import: annotators see the text and the given label, not the English
        tasks = [{"data": {"review_id": r.id, "text": r.text, "label": r.label}}
                 for r in part.sample(frac=1, random_state=SEED).itertuples()]
        (out / "label_studio" / f"{name}_tasks.json").write_text(
            json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    audit["pilot_label_counts"] = {k: int(v) for k, v in pilot["label"].value_counts().items()}
    audit["annotation_label_counts"] = {k: int(v) for k, v in ann["label"].value_counts().items()}
    audit["pilot_ids_in_test"] = len(set(pilot["id"]) & set(test["id"]))

    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # Examples for the report and for picking real guideline examples
    ex = {}
    rng = np.random.default_rng(SEED)
    for l, g in clean_df.groupby("label"):
        ex[l] = g.sample(8, random_state=SEED)[["id", "sentence", "english"]].to_dict("records")
    ex["neutral_with_contrast"] = clean_df[(clean_df.label == "Neutral") & clean_df.has_contrast].sample(
        8, random_state=SEED)[["id", "sentence", "english"]].to_dict("records")
    ex["latin_containing"] = clean_df[clean_df.script != "Bangla only"].head(10)[
        ["id", "label", "sentence"]].to_dict("records")
    (out / "examples.json").write_text(json.dumps(ex, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
