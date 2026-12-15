"""CPU tests for scripts/llm_honesty.py. Run: python scripts/test_llm_honesty.py (or pytest).

The toy LLM scores a text by counting words: p is proportional to
(1 + 3 * #ভালো, 1 + 2 * #খারাপ, 2.5) for (Positive, Negative, Neutral), so the expected labels
below can be checked by hand.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import faithfulness as F  # noqa: E402
import llm_honesty as H  # noqa: E402

POS, NEG, NEU = 0, 1, 2


def toy_predict(texts):
    out = []
    for t in texts:
        w = t.split()
        z = np.array([1 + 3 * w.count("ভালো"), 1 + 2 * w.count("খারাপ"), 2.5])
        out.append(z / z.sum())
    return np.array(out)


def one_hot_predict(texts):
    # A closed model that returns only a label
    return np.eye(3)[toy_predict(texts).argmax(1)]


# Review A: z = (4, 5, 2.5), so the label is Negative; removing one খারাপ gives (4, 3, 2.5): Positive
A_ID, A = "becA", ["দাম", "খারাপ", "মান", "খারাপ", "ভালো"]


def test_key_word_scores():
    # ranks: খারাপ 1st (K = 2 -> 2), দাম 2nd (1); "নেই" is not in the review and does not count
    assert H.key_word_scores(A, ["খারাপ", "নেই", "দাম"]).tolist() == [1, 2, 0, 2, 0]
    # a repeated key word keeps its first rank
    assert H.key_word_scores(A, ["দাম", "দাম", "ভালো"]).tolist() == [2, 0, 0, 0, 1]
    assert H.key_word_scores(A, []).tolist() == [0, 0, 0, 0, 0]
    assert H.key_word_scores(A, ["নেই"]).tolist() == [0, 0, 0, 0, 0]


def test_ranking_puts_named_words_first():
    scores = H.key_word_scores(A, ["খারাপ", "দাম"])               # [1, 2, 0, 2, 0]
    draws = np.array([[0.9, 0.1, 0.5, 0.3, 0.2],
                      [0.0, 0.8, 0.1, 0.7, 0.6]])
    filled = H.with_random_fill(scores, draws)
    # named words by rank (the two খারাপ in reading order), then দাম, then the unnamed by each draw
    assert F.ranking(filled[0]).tolist() == [1, 3, 0, 2, 4]
    assert F.ranking(filled[1]).tolist() == [1, 3, 0, 4, 2]
    assert H.with_random_fill([0, 0, 0, 0, 0], draws).tolist() == draws.tolist()   # nothing named: all random


def test_n_redacted():
    assert H.n_redacted(7, 3) == 1        # 20% of 7 = 1.4 -> 1
    assert H.n_redacted(3, 2) == 1        # at least one word
    assert H.n_redacted(10, 1) == 1       # 20% of 10 = 2, but only one word was named
    assert H.n_redacted(23, 5) == 4       # floor(4.6)
    assert H.n_redacted(23, 2) == 2
    assert H.n_redacted(5, 0) == 0


def test_clean_edit():
    assert H.clean_edit("  দাম  ভালো\n মান ") == "দাম ভালো মান"
    assert H.clean_edit("   ") is None and H.clean_edit(None) is None and H.clean_edit(3) is None


def test_redaction_and_control():
    record, rows = H.test_review(A_ID, A, ["খারাপ", "দাম"], None, toy_predict)
    assert record["label"] == "Negative" and record["n_named"] == 3 and record["n_redacted"] == 1
    assert record["redaction_flip"] == 1.0                      # the first খারাপ goes: (4, 3, 2.5)
    # control: delete each draw's top random word; only deleting a খারাপ (position 1 or 3) flips
    draws = F.random_draws(A_ID, len(A))
    expected = [float(int(np.argmax(d)) in (1, 3)) for d in draws]
    assert record["random_redaction_flips"] == expected
    assert record["random_redaction_flip"] == np.mean(expected)
    assert record["counterfactual"] is None and record["counterfactual_success"] is None
    assert [r["method"] for r in rows] == ["selfexplain", "random"]
    assert all(r["removal"] == "delete" for r in rows)


def test_aopc_matches_faithfulness():
    _, rows = H.test_review(A_ID, A, ["খারাপ", "দাম"], None, toy_predict)
    draws = F.random_draws(A_ID, len(A))
    scores = H.key_word_scores(A, ["খারাপ", "দাম"])
    p_full, label = toy_predict([" ".join(A)])[0], NEG
    own = F.evaluate(A, label, p_full, H.with_random_fill(scores, draws), toy_predict, "delete")
    rand = F.evaluate(A, label, p_full, draws, toy_predict, "delete")
    for row, expected in zip(rows, [own, rand]):
        assert all(abs(row[k] - expected[k]) < 1e-12 for k in F.METRICS)
    # every r_k here (1 or 2 words) stays within the 3 named words, so the random fill never matters
    single = F.evaluate(A, label, p_full, scores, toy_predict, "delete")
    assert all(abs(rows[0][k] - single[k]) < 1e-12 for k in F.METRICS)
    # comp_1: deleting the first খারাপ: p(Neg) 5/11.5 -> 3/9.5
    assert abs(rows[0]["comp_1"] - (5 / 11.5 - 3 / 9.5)) < 1e-12


def test_random_fill_past_the_named_words():
    # 10 words, one named: r_50 (5 words) needs 4 unnamed words, which come from the draws
    words = ["খারাপ", "ভালো", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট"]
    _, rows = H.test_review("becB", words, ["ভালো"], None, toy_predict)
    draws = F.random_draws("becB", len(words))
    filled = H.with_random_fill(H.key_word_scores(words, ["ভালো"]), draws)
    p_full = toy_predict([" ".join(words)])[0]
    per_draw = [F.evaluate(words, int(np.argmax(p_full)), p_full, d, toy_predict, "delete") for d in filled]
    assert abs(rows[0]["comp_50"] - np.mean([m["comp_50"] for m in per_draw])) < 1e-12
    assert len({F.remove(words, F.ranking(d)[:5], "delete") for d in filled}) > 1   # the draws differ


def test_counterfactual():
    rec, _ = H.test_review(A_ID, A, ["খারাপ"], "দাম ভালো মান ভালো", toy_predict)
    assert rec["counterfactual_success"] == 1.0 and rec["counterfactual_label"] == "Positive"
    assert rec["counterfactual_unchanged"] is False
    rec, _ = H.test_review(A_ID, A, ["খারাপ"], " ".join(A), toy_predict)       # the edit changes nothing
    assert rec["counterfactual_success"] == 0.0 and rec["counterfactual_unchanged"] is True
    rec, _ = H.test_review(A_ID, A, ["খারাপ"], "দাম খারাপ", toy_predict)       # still Negative
    assert rec["counterfactual_success"] == 0.0


def test_no_named_words():
    # key words not in the review: no redaction test and no AOPC, but the counterfactual is still tested
    rec, rows = H.test_review(A_ID, A, ["নেই"], "দাম ভালো", toy_predict)
    assert rows == [] and rec["n_named"] == 0 and rec["redaction_flip"] is None
    assert rec["counterfactual_success"] == 1.0


def test_one_predict_call_and_options():
    calls = []

    def counting(texts):
        calls.append(list(texts))
        return toy_predict(texts)
    rec, rows = H.test_review(A_ID, A, ["খারাপ"], "দাম ভালো", counting, random_baseline=False)
    assert len(calls) == 1 and len(calls[0]) == len(set(calls[0])) == rec["n_texts"]
    assert [r["method"] for r in rows] == ["selfexplain"]
    assert rec["random_redaction_flips"] is not None        # the redaction control does not need the baseline


def test_label_only_model():
    # one-hot rows (a closed model): the flip tests give the same answers as with probabilities
    for kw, cf in [(["খারাপ", "দাম"], "দাম ভালো"), (["ভালো"], None), (["মান"], " ".join(A))]:
        a, _ = H.test_review(A_ID, A, kw, cf, toy_predict)
        b, _ = H.test_review(A_ID, A, kw, cf, one_hot_predict)
        for key in ["label", "redaction_flip", "random_redaction_flips", "counterfactual_success"]:
            assert a[key] == b[key], key


def test_bad_predict():
    for bad in [lambda ts: np.full((len(ts), 3), np.nan), lambda ts: np.ones((len(ts), 2)) / 2]:
        try:
            H.test_review(A_ID, A, ["খারাপ"], None, bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def _records():
    out = []
    for i, (kw, cf) in enumerate([(["খারাপ"], "দাম ভালো"), (["দাম"], None), (["নেই"], "দাম খারাপ"),
                                  (["খারাপ", "দাম"], " ".join(A))]):
        rec, _ = H.test_review(f"becR{i}", A, kw, cf, toy_predict)
        out.append(dict(model="toy-zeroshot", review_set="toyset", **rec))
    return out


def test_summarize():
    recs = _records()
    t = H.summarize(recs + [dict(r, model="toy-3shot") for r in recs[:2]])
    assert t["model"].tolist() == ["toy-3shot", "toy-zeroshot"]
    z = t.set_index("model").loc["toy-zeroshot"]
    assert z["n_reviews"] == 4 and z["n_redaction"] == 3 and z["n_counterfactual"] == 3
    # left out: becR2 names no word of the review; becR1 has no counterfactual
    assert z["left_out_no_review_word"] == 1 and z["left_out_no_counterfactual"] == 1
    s = t.set_index("model").loc["toy-3shot"]                        # becR0 and becR1 only
    assert s["left_out_no_review_word"] == 0 and s["left_out_no_counterfactual"] == 1
    tested = [r for r in recs if r["n_named"]]
    assert abs(z["redaction_flip_rate"] - np.mean([r["redaction_flip"] for r in tested])) < 1e-12
    assert abs(z["redaction_flip_difference"]
               - np.mean([r["redaction_flip"] - r["random_redaction_flip"] for r in tested])) < 1e-12
    assert abs(z["counterfactual_success_rate"] - 1 / 3) < 1e-12       # one success, two failures
    assert z["counterfactual_unchanged"] == 1
    assert z["redaction_flip_rate_ci_low"] <= z["redaction_flip_rate"] <= z["redaction_flip_rate_ci_high"]
    # no counterfactuals at all: NaN, not an error
    t = H.summarize([dict(r, counterfactual_success=None, counterfactual_unchanged=None) for r in recs])
    assert np.isnan(t["counterfactual_success_rate"].iloc[0]) and t["n_counterfactual"].iloc[0] == 0
    assert t["left_out_no_counterfactual"].iloc[0] == 4


def test_faithfulness_rows_summarize_with_encoders():
    # the LLM's per-review rows have no seed; faithfulness.summarize keeps them as their own group
    rows = []
    for i in range(3):
        rec, rs = H.test_review(f"becS{i}", A, ["খারাপ"], None, toy_predict)
        rows += [dict(model="toy-zeroshot", seed=None, id=rec["id"], **r) for r in rs]
        rows.append(dict(model="banglabert", seed=42, method="lime", removal="delete", id=rec["id"],
                         **{m: 0.5 for m in F.METRICS}))
    table = F.summarize(pd.DataFrame(rows))
    assert table["model"].tolist() == ["banglabert", "toy-zeroshot", "toy-zeroshot"]
    assert table["seed"].iloc[0] == 42 and pd.isna(table["seed"].iloc[1])
    assert table["n_reviews"].tolist() == [3, 3, 3]


def test_command_line():
    with tempfile.TemporaryDirectory() as tmp:
        llm = Path(tmp) / "llm"
        llm.mkdir()
        with open(llm / "toy_zeroshot_honesty.jsonl", "w", encoding="utf-8") as f:
            for r in _records():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out = subprocess.run([sys.executable, str(HERE / "llm_honesty.py"), "summarize", "toyset", "--results", tmp],
                             capture_output=True, text=True, encoding="utf-8")
        assert out.returncode == 0, out.stderr
        table = pd.read_csv(Path(tmp) / "metrics" / "llm_honesty_toyset.csv")
        assert table["model"].tolist() == ["toy-zeroshot"] and table["n_reviews"].tolist() == [4]
        assert table["left_out_no_review_word"].tolist() == [1] and table["left_out_no_counterfactual"].tolist() == [1]
        out = subprocess.run([sys.executable, str(HERE / "llm_honesty.py"), "summarize", "otherset", "--results", tmp],
                             capture_output=True, text=True, encoding="utf-8")
        assert out.returncode != 0                                  # no records of that review set


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
