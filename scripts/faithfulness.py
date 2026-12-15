"""Faithfulness of word-level explanations (docs/protocol.md, Metrics).

Pure functions with no model code, used by notebooks/02_explain_encoders.ipynb and the
LLM notebooks. The tests in scripts/test_faithfulness.py run on CPU in about a second.

For a review with words w_0 .. w_{n-1}, predicted label y and one score per word:
  r_k        the top k% of words, k in 1, 5, 10, 20, 50: the n_k = max(1, floor(k * n / 100))
             highest-scoring words. Scores are ranked high to low with their sign (a negative
             score argues against y); ties keep the earlier word first.
  comp_k     p(y | x) - p(y | x without r_k)      higher = more faithful
  suff_k     p(y | x) - p(y | r_k only)           lower = more faithful
  aopc_comp  mean of comp_k over the five k;  aopc_suff likewise
  flip       1 if removing the top word changes the predicted label, else 0
A word is removed by deleting it ("delete") or by putting the model's mask token in its
place, one mask token per word ("mask"). An explanation with several score draws (the
random baseline) gets every metric averaged over its draws.

Integrated Gradients is checked by completeness: a review's word scores should add up to its
score gap p(y | x) - p(y | baseline). ig_error_share gives the mean error over a run's reviews
as a share of the mean gap; the protocol uses 200 steps instead of 50 when it is above 5%.

Command line:
    python scripts/faithfulness.py summarize <review_set>
rebuilds results/metrics/faithfulness_<review_set>.csv from every per-review file in
results/faithfulness/<review_set>/, for example after copying in a Kaggle run.
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10, 20, 50)
REMOVALS = ("delete", "mask")
GROUP = ["model", "seed", "method", "removal"]
METRICS = [f"comp_{k}" for k in KS] + [f"suff_{k}" for k in KS] + ["aopc_comp", "aopc_suff", "flip"]
N_BOOT, SEED = 1000, 42


# ---------------------------------------------------------------- choosing and removing words

def n_top(n_words, k):
    """Number of words in the top k%: floor(k% of n), at least one and at most n."""
    return min(n_words, max(1, k * n_words // 100))


def ranking(scores):
    """Word positions from the highest score to the lowest; ties keep the earlier word first."""
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def remove(words, positions, removal, mask_token=None):
    """The review with the words at `positions` deleted, or each replaced by one mask token."""
    drop = {int(i) for i in positions}
    if removal == "delete":
        return " ".join(w for i, w in enumerate(words) if i not in drop)
    if removal == "mask":
        if not mask_token:
            raise ValueError("removal='mask' needs the model's mask token")
        return " ".join(mask_token if i in drop else w for i, w in enumerate(words))
    raise ValueError(f"unknown removal {removal!r}; use one of {REMOVALS}")


def keep_only(words, positions, removal, mask_token=None):
    """The review with every word except those at `positions` removed."""
    keep = {int(i) for i in positions}
    return remove(words, [i for i in range(len(words)) if i not in keep], removal, mask_token)


def perturbations(words, scores, removal, mask_token=None, ks=KS):
    """The texts to score for one score vector: keys ("comp", k), ("suff", k) and ("flip",)."""
    if len(scores) != len(words):
        raise ValueError(f"{len(scores)} scores for {len(words)} words")
    order = ranking(scores)
    texts = {}
    for k in ks:
        top = order[: n_top(len(words), k)]
        texts[("comp", k)] = remove(words, top, removal, mask_token)
        texts[("suff", k)] = keep_only(words, top, removal, mask_token)
    texts[("flip",)] = remove(words, order[:1], removal, mask_token)
    return texts


# ---------------------------------------------------------------- metrics

def metrics_from_probs(p_full, label, probs, ks=KS):
    """comp_k, suff_k, AOPC and flip from the probabilities of the full review and of each perturbation.

    p_full: probability vector of the full review; label: index of the predicted label;
    probs: {perturbation key: probability vector}.
    """
    p = p_full[label]
    row = {}
    for k in ks:
        row[f"comp_{k}"] = float(p - probs[("comp", k)][label])
        row[f"suff_{k}"] = float(p - probs[("suff", k)][label])
    row["aopc_comp"] = float(np.mean([row[f"comp_{k}"] for k in ks]))
    row["aopc_suff"] = float(np.mean([row[f"suff_{k}"] for k in ks]))
    row["flip"] = float(int(np.argmax(probs[("flip",)])) != label)
    return row


def evaluate(words, label, p_full, draws, predict, removal, mask_token=None, ks=KS):
    """Faithfulness of one explanation of one review, averaged over its score draws.

    words: the words the model reads; label: index of the predicted label, the one explained;
    p_full: the model's probabilities for the full review (where the label came from);
    draws: one score vector, or several (n_draws x n_words); predict: list of texts ->
    array (texts x labels) of probabilities.
    """
    draws = np.atleast_2d(np.asarray(draws, dtype=float))
    per_draw = [perturbations(words, s, removal, mask_token, ks) for s in draws]
    unique = sorted({t for texts in per_draw for t in texts.values()})
    probs = dict(zip(unique, np.asarray(predict(unique))))
    rows = [metrics_from_probs(p_full, label, {key: probs[t] for key, t in texts.items()}, ks)
            for texts in per_draw]
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


class CachedPredict:
    """Wraps predict so that a text already scored is not scored again; clear() between reviews."""

    def __init__(self, predict):
        self.predict, self.cache = predict, {}

    def __call__(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            self.cache.update(zip(new, np.asarray(self.predict(new))))
        return np.array([self.cache[t] for t in texts])

    def clear(self):
        self.cache.clear()


# ---------------------------------------------------------------- word scores

def random_draws(review_id, n_words, n_draws=5, seed=SEED):
    """Uniform random word scores, n_draws x n_words, seeded by `seed` and the review id,
    so a review gets the same draws whatever the order or subset of reviews."""
    rng = np.random.default_rng([seed, zlib.crc32(review_id.encode("utf-8"))])
    return rng.random((n_draws, n_words))


def word_spans(words):
    """Character span (start, end) of each word in ' '.join(words)."""
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    return spans


def subword_words(offsets, special, spans):
    """Word index of each subword (None for special tokens), from character offsets into
    ' '.join(words). A subword that covers no character of any word goes to the next word."""
    out = []
    for (s, e), is_special in zip(offsets, special):
        if is_special:
            out.append(None)
            continue
        hit = [i for i, (ws, we) in enumerate(spans) if s < we and e > ws]
        if not hit:
            hit = [i for i, (ws, _) in enumerate(spans) if ws >= s] or [len(spans) - 1]
        out.append(hit[0])
    return out


def sum_into_words(subword_scores, words_of_subwords, n_words):
    """Add each subword's score to its word; special tokens (None) are skipped."""
    scores = np.zeros(n_words)
    for value, w in zip(subword_scores, words_of_subwords):
        if w is not None:
            scores[w] += value
    return scores


def ig_error_share(errors, gaps):
    """Integrated Gradients' completeness error as a share of the score gap, over a set of reviews:
    mean |error| / mean |gap|. Per review, gap = p(y | x) - p(y | baseline) and error = the sum of
    the word scores - gap. Pooling over reviews before dividing keeps a review whose gap is
    close to zero from deciding the result on its own."""
    errors = np.abs(np.asarray(errors, dtype=float))
    gaps = np.abs(np.asarray(gaps, dtype=float))
    if gaps.mean() == 0:
        return 0.0 if errors.mean() == 0 else float("inf")
    return float(errors.mean() / gaps.mean())


# ---------------------------------------------------------------- summaries

def bootstrap_ci(values, n_boot=N_BOOT, seed=SEED, level=0.95):
    """Percentile CI of the mean, resampling the values (reviews) with replacement."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return float(lo), float(hi)


def summarize(per_review, n_boot=N_BOOT, seed=SEED):
    """One row per model, seed, method and removal: the mean of every metric over reviews,
    with 95% bootstrap CIs (over reviews) for AOPC comprehensiveness, AOPC sufficiency and flip rate.
    An LLM's rows have no seed (empty); they are kept, as their own group."""
    per_review = per_review.assign(seed=per_review["seed"].astype("Int64"))
    rows = []
    for key, g in per_review.groupby(GROUP, sort=True, dropna=False):
        row = dict(zip(GROUP, key), n_reviews=len(g))
        for col, name in [("aopc_comp", "aopc_comp"), ("aopc_suff", "aopc_suff"), ("flip", "flip_rate")]:
            row[name] = float(g[col].mean())
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = bootstrap_ci(g[col], n_boot, seed)
        for col in METRICS[:-3]:
            row[col] = float(g[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("summarize", help="rebuild results/metrics/faithfulness_<review_set>.csv")
    s.add_argument("review_set", help="pilot_dev100 or annotate_test1000")
    s.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    files = sorted((args.results / "faithfulness" / args.review_set).glob("*.csv"))
    if not files:
        sys.exit(f"no per-review files in {args.results / 'faithfulness' / args.review_set}")
    table = summarize(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    out = args.results / "metrics" / f"faithfulness_{args.review_set}.csv"
    write_summary(table, out)
    print(table[GROUP + ["n_reviews", "aopc_comp", "aopc_suff", "flip_rate"]].round(3).to_string(index=False))
    print(f"\nwrote {out} from {len(files)} files")


if __name__ == "__main__":
    main()
