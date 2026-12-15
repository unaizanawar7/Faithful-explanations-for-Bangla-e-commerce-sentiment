"""CPU tests for scripts/faithfulness.py. Run: python scripts/test_faithfulness.py (or pytest).

The toy model scores a text by counting words: p is proportional to
(1 + 2 * #ভালো, 1 + 2 * #খারাপ, 1.5 + #[MASK]) for (Positive, Negative, Neutral),
so every expected value below can be checked by hand; the fractions are worked out in the comments.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithfulness as F  # noqa: E402

POS, NEU = 0, 2


def toy_predict(texts):
    out = []
    for t in texts:
        w = t.split()
        z = np.array([1 + 2 * w.count("ভালো"), 1 + 2 * w.count("খারাপ"), 1.5 + w.count("[MASK]")])
        out.append(z / z.sum())
    return np.array(out)


def close(a, b):
    return abs(a - b) < 1e-12


def test_n_top():
    assert [F.n_top(1, k) for k in F.KS] == [1, 1, 1, 1, 1]
    assert [F.n_top(4, k) for k in F.KS] == [1, 1, 1, 1, 2]     # 20% of 4 = 0.8 -> at least 1
    assert [F.n_top(10, k) for k in F.KS] == [1, 1, 1, 2, 5]
    assert [F.n_top(34, k) for k in F.KS] == [1, 1, 3, 6, 17]   # floor(3.4), floor(6.8), floor(17)
    assert F.n_top(200, 1) == 2


def test_ranking_sign_and_ties():
    # high to low with sign; the two 0.9s and the two 0.5s keep their order
    assert F.ranking([0.5, 0.9, 0.5, -1.0, 0.9]).tolist() == [1, 4, 0, 2, 3]


def test_remove_and_keep():
    w = ["a", "b", "c", "d"]
    assert F.remove(w, [1, 3], "delete") == "a c"
    assert F.remove(w, [1, 3], "mask", "[MASK]") == "a [MASK] c [MASK]"
    assert F.keep_only(w, [1], "delete") == "b"
    assert F.keep_only(w, [1], "mask", "<mask>") == "<mask> b <mask> <mask>"
    assert F.remove(w, [0, 1, 2, 3], "delete") == ""
    for bad in [lambda: F.remove(w, [0], "mask"), lambda: F.remove(w, [0], "drop")]:
        try:
            bad()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


WORDS = ["দাম", "ভালো", "মান", "ভালো"]   # two ভালো: p = (5, 1, 1.5) / 7.5, so p(Positive) = 2/3
SCORES = [0.1, 0.9, 0.0, 0.5]             # ranking 1, 3, 0, 2; top 1 word for k <= 20, top 2 for k = 50


def test_perturbations():
    t = F.perturbations(WORDS, SCORES, "delete")
    assert t[("comp", 1)] == t[("comp", 20)] == "দাম মান ভালো"
    assert t[("comp", 50)] == "দাম মান"
    assert t[("suff", 10)] == "ভালো" and t[("suff", 50)] == "ভালো ভালো"
    assert t[("flip",)] == "দাম মান ভালো"
    m = F.perturbations(WORDS, SCORES, "mask", "[MASK]")
    assert m[("comp", 50)] == "দাম [MASK] মান [MASK]"
    assert m[("suff", 5)] == "[MASK] ভালো [MASK] [MASK]"


def test_metrics_delete_by_hand():
    p_full = toy_predict([" ".join(WORDS)])[0]
    assert close(p_full[POS], 2 / 3)
    r = F.evaluate(WORDS, POS, p_full, SCORES, toy_predict, "delete")
    comp_small = 2 / 3 - 6 / 11   # "দাম মান ভালো": (3, 1, 1.5) -> 3/5.5 = 6/11; = 4/33
    comp_50 = 2 / 3 - 2 / 7       # "দাম মান": (1, 1, 1.5) -> 1/3.5 = 2/7; = 8/21
    suff_small = 2 / 3 - 6 / 11   # "ভালো" alone -> 6/11
    suff_50 = 0.0                 # "ভালো ভালো" -> 2/3, the same as the full review
    for k in (1, 5, 10, 20):
        assert close(r[f"comp_{k}"], comp_small) and close(r[f"suff_{k}"], suff_small)
    assert close(r["comp_50"], comp_50) and close(r["suff_50"], suff_50)
    assert close(r["aopc_comp"], (4 * comp_small + comp_50) / 5)
    assert close(r["aopc_suff"], (4 * suff_small + suff_50) / 5)
    assert r["flip"] == 0.0       # "দাম মান ভালো" is still Positive


def test_metrics_mask_by_hand():
    p_full = toy_predict([" ".join(WORDS)])[0]
    r = F.evaluate(WORDS, POS, p_full, SCORES, toy_predict, "mask", "[MASK]")
    assert close(r["comp_1"], 2 / 3 - 6 / 13)    # "দাম [MASK] মান ভালো": (3, 1, 2.5) -> 3/6.5
    assert close(r["comp_50"], 2 / 3 - 2 / 11)   # "দাম [MASK] মান [MASK]": (1, 1, 3.5) -> 1/5.5
    assert close(r["suff_1"], 2 / 3 - 6 / 17)    # "[MASK] ভালো [MASK] [MASK]": (3, 1, 4.5) -> 3/8.5
    assert close(r["suff_50"], 2 / 3 - 10 / 19)  # "[MASK] ভালো [MASK] ভালো": (5, 1, 3.5) -> 5/9.5
    assert r["flip"] == 0.0


def test_flip():
    words = ["ভালো", "দাম"]                       # (3, 1, 1.5): Positive
    p_full = toy_predict(["ভালো দাম"])[0]
    assert F.evaluate(words, POS, p_full, [1, 0], toy_predict, "delete")["flip"] == 1.0   # "দাম": Neutral
    assert F.evaluate(words, POS, p_full, [1, 0], toy_predict, "mask", "[MASK]")["flip"] == 1.0
    assert F.evaluate(words, POS, p_full, [0, 1], toy_predict, "delete")["flip"] == 0.0   # "ভালো": Positive


def test_one_word_review():
    p_full = toy_predict(["ভালো"])[0]
    r = F.evaluate(["ভালো"], POS, p_full, [0.3], toy_predict, "delete")
    assert close(r["comp_50"], p_full[POS] - 1 / 3.5)   # the empty review: (1, 1, 1.5)
    assert all(close(r[f"suff_{k}"], 0.0) for k in F.KS)
    assert r["flip"] == 1.0


def test_draws_are_averaged():
    p_full = toy_predict([" ".join(WORDS)])[0]
    draws = [[0.1, 0.9, 0.0, 0.5], [0.9, 0.0, 0.8, 0.1]]
    both = F.evaluate(WORDS, POS, p_full, draws, toy_predict, "delete")
    each = [F.evaluate(WORDS, POS, p_full, d, toy_predict, "delete") for d in draws]
    assert all(close(both[key], (each[0][key] + each[1][key]) / 2) for key in both)


def test_cached_predict():
    calls = []

    def counting(texts):
        calls.append(list(texts))
        return toy_predict(texts)

    cp = F.CachedPredict(counting)
    a = cp(["ভালো", "দাম", "ভালো"])
    b = cp(["দাম", "খারাপ"])
    assert calls == [["ভালো", "দাম"], ["খারাপ"]]
    assert np.allclose(a[0], a[2]) and np.allclose(a[1], b[0])


def test_random_draws():
    a = F.random_draws("bec00012", 6)
    assert a.shape == (5, 6) and (a >= 0).all() and (a < 1).all()
    F.random_draws("bec99999", 3)                       # another review in between
    assert np.array_equal(a, F.random_draws("bec00012", 6))
    assert not np.array_equal(a, F.random_draws("bec00013", 6))
    assert not np.array_equal(a, F.random_draws("bec00012", 6, seed=43))


def test_subwords_to_words():
    words = ["গুণগত", "মান", "ভালো"]
    spans = F.word_spans(words)
    assert spans == [(0, 5), (6, 9), (10, 14)]
    # XLM-R style, as its tokenizer splits this text: <s> '▁'(0,1) 'গুণ'(0,3) 'গত'(3,5) '▁মান'(6,9) '▁ভালো'(10,14) </s>
    offsets = [(0, 0), (0, 1), (0, 3), (3, 5), (6, 9), (10, 14), (0, 0)]
    special = [1, 0, 0, 0, 0, 0, 1]
    assert F.subword_words(offsets, special, spans) == [None, 0, 0, 0, 1, 2, None]
    # a lone piece on the space before a word (no word character) goes to the next word
    assert F.subword_words([(5, 6), (6, 9)], [0, 0], spans) == [1, 1]
    scores = F.sum_into_words([9, 0.1, 0.2, 0.3, 0.4, 0.5, 9], F.subword_words(offsets, special, spans), 3)
    assert np.allclose(scores, [0.6, 0.4, 0.5])         # special tokens' 9s are dropped


def test_ig_error_share():
    # mean |error| = 0.06, mean |gap| = 1.0; signs do not matter
    assert close(F.ig_error_share([0.1, -0.02], [1.0, -1.0]), 0.06)
    assert F.ig_error_share([0.1, -0.02], [1.0, -1.0]) > 0.05      # above 5%: rerun with 200 steps
    assert F.ig_error_share([0.01, 0.01], [0.5, -0.5]) < 0.05      # 0.02: keep 50 steps
    assert close(F.ig_error_share([0.0, 0.0, 0.09], [1.0, 1.0, 1.0]), 0.03)   # a mean, not a median (0)
    # pooled, not per review: the per-review shares are 1.0 and 0.02 (mean 0.51), but
    # mean |error| / mean |gap| = 0.0105 / 0.5005, about 0.021
    assert close(F.ig_error_share([0.001, 0.02], [0.001, 1.0]), 0.0105 / 0.5005)
    assert F.ig_error_share([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert F.ig_error_share([0.1], [0.0]) == float("inf")


def test_bootstrap_ci():
    assert F.bootstrap_ci([0.25] * 10) == (0.25, 0.25)
    v = np.r_[np.zeros(50), np.ones(50)]
    lo, hi = F.bootstrap_ci(v)
    assert lo < 0.5 < hi and 0.35 < lo and hi < 0.65
    assert F.bootstrap_ci(v) == (lo, hi)                # same seed, same interval


def test_summarize():
    rows = []
    for method, flip in [("lime", 1.0), ("random", 0.0)]:
        for i in range(4):
            r = {m: float(i) for m in F.METRICS}
            r.update(model="banglabert", seed=42, method=method, removal="delete", id=f"r{i}", flip=flip)
            rows.append(r)
    table = F.summarize(pd.DataFrame(rows))
    assert table["method"].tolist() == ["lime", "random"]
    assert table["n_reviews"].tolist() == [4, 4]
    assert table["flip_rate"].tolist() == [1.0, 0.0]
    assert np.allclose(table["aopc_comp"], 1.5) and np.allclose(table["comp_50"], 1.5)
    assert {"aopc_comp_ci_low", "aopc_suff_ci_high", "flip_rate_ci_low"} <= set(table.columns)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
