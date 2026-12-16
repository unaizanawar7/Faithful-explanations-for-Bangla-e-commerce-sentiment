"""CPU tests for scripts/prepare_ecombd.py (no model or tokenizer is loaded). Run: python scripts/test_prepare_ecombd.py
(or pytest)."""
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_data as P  # noqa: E402
import prepare_ecombd as E  # noqa: E402

FIRE_HEART = "❤️‍\U0001f525"  # an emoji sequence joined by a zero-width joiner


def test_clean_fixes():
    assert E.clean("ভালো—খারাপ") == "ভালো - খারাপ"          # em dash: a spaced hyphen
    assert E.clean("ভালো￼ পণ্য") == "ভালো পণ্য"              # U+FFFC: a space, then whitespace collapsed
    assert E.clean("  ভালো   পণ্য ") == P.clean("  ভালো   পণ্য ")   # otherwise prepare_data.clean
    assert E.tokenize(E.clean("ভালো—খারাপ")) == ["ভালো", "-", "খারাপ"]


def test_tokenize_drops_joiner_only_tokens():
    shared = P.tokenize("ভালো " + FIRE_HEART + " ok")
    assert "‍" in shared                                     # prepare_data.py leaves the joiner as a token
    ours = E.tokenize("ভালো " + FIRE_HEART + " ok")
    assert ours == [t for t in shared if t != "‍"] and len(ours) == 4
    assert E.tokenize("ভালো পণ্য, দাম কম।") == P.tokenize("ভালো পণ্য, দাম কম।")


def test_script_of_letters():
    assert E.script_of("ভালো পণ্য") == "Bangla"
    assert E.script_of("ভালো product") == "Mixed"
    assert E.script_of("very good product") == "English"
    assert E.script_of("product ta valo chilo") == "Banglish"
    assert E.script_of("৳ ৫০০") is None                            # Bangla digits and the taka sign are not letters
    assert E.script_of("😀 123 !!") is None
    assert E.script_of("привет") is None
    assert E.script_of("dfgh") == "English"                        # no recognised word: English


def test_banglish_evidence():
    assert {"valo", "chilo", "ta"} <= E.BANGLISH_WORDS
    assert "ta" in E.ENGLISH_WORDS                                 # a homograph: the Banglish list wins
    assert E.banglish_evidence(["ta"]) == (1, 0)
    assert "xyzlam" not in E.BANGLISH_WORDS | E.ENGLISH_WORDS | E.NOT_BANGLISH
    assert E.banglish_evidence(["xyzlam"]) == (1, 0)               # a verb ending after three letters
    assert E.banglish_evidence(["alam"]) == (0, 0)                 # one letter before the ending is too short
    assert "turbo" in E.NOT_BANGLISH and E.banglish_evidence(["turbo"]) == (0, 0)
    assert "ai" not in E.BANGLISH_WORDS
    assert not E.BANGLISH_WORDS & E.NOT_BANGLISH


def test_banglish_share_threshold():
    nine = "the sound quality is very good and delivery fast".split()
    assert E.banglish_evidence(nine) == (0, 9)
    assert E.script_of(" ".join(nine + ["valo"])) == "Banglish"            # 1 of 10: exactly 10%
    assert E.script_of(" ".join(nine + ["the", "valo"])) == "English"      # 1 of 11: under 10%


def test_add_fields_and_drop_no_letters():
    raw = pd.DataFrame({"id": ["ecb00001", "ecb00002", "ecb00003", "ecb00004", "ecb00005"],
                        "sentence_raw": ["Good product!", "good   product", "😀😀", "১২৩ ৳", "привет"],
                        "label_raw": [1, 1, 0, -1, 1], "category": "Mouse", "orig_row": [2, 3, 4, 5, 6]})
    df = E.add_fields(raw)
    assert df["label"].tolist() == ["Positive", "Positive", "Neutral", "Negative", "Positive"]
    assert df.loc[0, "key"] == df.loc[1, "key"] == "goodproduct"           # punctuation and case left out
    assert df.loc[0, "text"] == "Good product !" and df.loc[0, "n_words"] == 2
    assert df["has_emoji"].tolist() == [False, False, True, False, False] and df.loc[2, "n_emoji"] == 2
    kept, dropped = E.drop_no_letters(df)
    assert kept["id"].tolist() == ["ecb00001", "ecb00002"]
    assert dict(zip(dropped["id"], dropped["reason"])) == {
        "ecb00003": "no letters (emoji, digits or punctuation only)",
        "ecb00004": "no letters (emoji, digits or punctuation only)",
        "ecb00005": "letters of another script only"}


def test_dedupe():
    df = pd.DataFrame({"id": ["e5", "e2", "e1", "e3", "e4", "e6"],
                       "key": ["c", "a", "a", "b", "b", "a"],
                       "label": ["Neutral", "Positive", "Positive", "Positive", "Negative", "Positive"]})
    kept, dropped = E.dedupe(df)
    assert kept["id"].tolist() == ["e1", "e5"]                              # the first copy, in id order
    assert dict(zip(dropped["id"], dropped["reason"])) == {
        "e3": "same text, conflicting labels", "e4": "same text, conflicting labels",
        "e2": "duplicate of an earlier row", "e6": "duplicate of an earlier row"}


def test_largest_remainder():
    assert E.largest_remainder(10, {"a": 1, "b": 1, "c": 1}) == {"a": 4, "b": 3, "c": 3}   # ties in key order
    assert E.largest_remainder(333, {"x": 0, "y": 2, "z": 1}) == {"x": 0, "y": 222, "z": 111}
    out = E.largest_remainder(334, {"Bangla": 955, "Mixed": 336, "English": 976, "Banglish": 524})
    assert sum(out.values()) == 334 and out == {"Bangla": 114, "Mixed": 40, "English": 117, "Banglish": 63}


def _toy_corpus(n_per_cell=40):
    rows = []
    for label in E.LABELS:
        for script in E.SCRIPTS:
            for i in range(n_per_cell):
                rows.append({"id": f"ecb{len(rows) + 1:05d}", "label": label, "script": script,
                             "key": f"{label}{script}{i}"})
    return pd.DataFrame(rows)


def test_split():
    df = _toy_corpus()
    parts = E.split(df)
    assert {k: len(v) for k, v in parts.items()} == {"train": 336, "dev": 72, "test": 72}
    keys = {k: set(v["key"]) for k, v in parts.items()}
    assert not (keys["train"] & keys["dev"] or keys["train"] & keys["test"] or keys["dev"] & keys["test"])
    assert (parts["test"].groupby(["label", "script"]).size() == 6).all()   # 15% of every stratum
    again = E.split(df)
    assert all(parts[k]["id"].tolist() == again[k]["id"].tolist() for k in parts)


def test_sample_annotation():
    test = _toy_corpus(10)
    test.loc[test["label"] == "Positive", "script"] = ["Bangla"] * 30 + ["English"] * 10   # Positive: 3 to 1
    eligible = test[test.index % 5 != 0]
    quota = {"Positive": 8, "Negative": 4, "Neutral": 6}
    sample, allocation = E.sample_annotation(test, eligible, quota)
    assert allocation["Positive"] == {"Bangla": 6, "Mixed": 0, "English": 2, "Banglish": 0}
    assert allocation["Negative"] == {s: 1 for s in E.SCRIPTS}
    assert allocation["Neutral"] == {"Bangla": 2, "Mixed": 2, "English": 1, "Banglish": 1}
    assert len(sample) == 18 and sample["id"].is_unique and sample.index.isin(eligible.index).all()
    got = sample.groupby(["label", "script"]).size()
    assert all(got.get((l, s), 0) == n for l, per in allocation.items() for s, n in per.items())
    again, _ = E.sample_annotation(test, eligible, quota)
    assert again["id"].tolist() == sample["id"].tolist()
    try:
        E.sample_annotation(test, eligible.iloc[:5], quota)
    except AssertionError:
        pass
    else:
        raise AssertionError("a pool smaller than its quota must fail")


def test_near_duplicates():
    def frame(ids, texts, label="Positive", script="Bangla"):
        tokens = [E.tokenize(E.clean(t)) for t in texts]
        return pd.DataFrame({"id": ids, "tokens": tokens, "text": [" ".join(t) for t in tokens],
                             "label": label, "script": script})
    train = frame(["t1", "t2", "t3"], ["ভালো পণ্য দাম কম", "খুব খারাপ সার্ভিস", "sound quality is very good"])
    test = frame(["s1", "s2", "s3"], ["ভালো পণ্য, দাম কম!", "delivery was late", "Sound quality is very good 😀"])
    near = E.near_duplicates(train, test)
    assert near["test_id"].tolist() == ["s1", "s3"] and near["train_id"].tolist() == ["t1", "t3"]
    assert (near["cosine"] == 1.0).all()


def test_read_reviews_ids():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "reviews.xlsx"
        with pd.ExcelWriter(src) as xl:
            pd.DataFrame({"Reviews": ["ভালো", "খারাপ"], "Sentiment": [1, -1], "Brand": ["a", "b"]}).to_excel(
                xl, sheet_name="Mouse", index=False)
            pd.DataFrame({"Reviews": ["ok"], "Sentiment": [0]}).to_excel(xl, sheet_name="Router", index=False)
        df = E.read_reviews(src)
    assert df["id"].tolist() == ["ecb00001", "ecb00002", "ecb00003"]
    assert df["category"].tolist() == ["Mouse", "Mouse", "Router"] and df["orig_row"].tolist() == [2, 3, 2]
    assert df["label_raw"].tolist() == [1, -1, 0]


def test_token_kind():
    assert [E.token_kind(t) for t in ["ভালো", "ok", "123", "!", "।", "...", "😀", "❤️"]] == [
        "word", "word", "word", "punctuation", "punctuation", "punctuation", "emoji", "emoji"]


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
