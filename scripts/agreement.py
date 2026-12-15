"""Agreement between human markers, from Label Studio exports.

Reads every *.json in a folder (default annotations/pilot/), one Label Studio
"JSON" export per marker, named <round>_<name>.json (pilot_<name>.json in the
pilot). Each highlight is mapped to word indices by character overlap: word i
(the i-th whitespace token of `text`) is marked if any of its characters lies
inside the highlight, so a selection that cut a word in half still marks the
whole word. A submitted review with no highlights means "nothing marked"; a
review a marker skipped or never submitted is missing for that marker.

Reports, each with a 95% bootstrap CI over reviews (1,000 resamples, seed 42):
  - Krippendorff's alpha (nominal) over all markers, one unit per (review, word),
    for all reviews and for each given label
  - for every pair of markers, token-F1 = 2|A and B| / (|A| + |B|), pooled over the
    reviews both submitted, and Cohen's kappa over the same words
plus, per marker: reviews submitted, words marked per review and flag rates.

Usage:
    python scripts/agreement.py [folder] [--set REVIEWS.jsonl] [--out CSV]

The review set defaults to data/v1/annotation/pilot_dev100.jsonl for a folder
named pilot and annotate_test1000.jsonl for one named main. Results go to
results/metrics/agreement_<folder>.csv (one row per statistic).
"""
import argparse
import itertools
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW_SETS = {"pilot": ROOT / "data/v1/annotation/pilot_dev100.jsonl",
               "main": ROOT / "data/v1/annotation/annotate_test1000.jsonl"}
LABELS = ["Positive", "Negative", "Neutral"]
FLAGS = ["Mixed sentiment", "Negation", "Sarcasm", "Reads machine-translated", "Label looks wrong"]
SEED, N_BOOT = 42, 1000


# ---------------------------------------------------------------- reading the exports

def word_spans(tokens):
    """Character span (start, end) of each word in ' '.join(tokens)."""
    spans, pos = [], 0
    for tok in tokens:
        spans.append((pos, pos + len(tok)))
        pos += len(tok) + 1
    return spans


def utf16_to_index(text, offset):
    """Label Studio counts offsets in UTF-16 code units (JavaScript); Python counts code points."""
    units = 0
    for i, ch in enumerate(text):
        if units >= offset:
            return i
        units += 2 if ord(ch) > 0xFFFF else 1
    return len(text)


def words_in_selection(text, spans, value, where, notes):
    start, end = value["start"], value["end"]
    shown = (value.get("text") or "").strip()
    if shown and text[start:end].strip() != shown:
        s16, e16 = utf16_to_index(text, start), utf16_to_index(text, end)
        if text[s16:e16].strip() == shown:
            start, end = s16, e16
        else:
            notes["offset_mismatch"].append(
                f"{where}: offsets {start}-{end} give {text[start:end]!r} but the export says {shown!r}")
    words = [i for i, (ws, we) in enumerate(spans) if start < we and end > ws]
    notes["selections"] += 1
    if any(ws < start < we or ws < end < we for ws, we in spans):
        notes["cut_words"] += 1
    if not words:
        notes["no_words"].append(where)
    return words


def read_export(path, reviews, notes):
    """{review_id: {"words": set of word indices, "flags": set}} for every submitted review."""
    try:
        tasks = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"{path.name}: not valid JSON ({e})")
    if not isinstance(tasks, list) or not all(isinstance(t, dict) and "annotations" in t and "data" in t
                                              for t in tasks):
        sys.exit(f"{path.name}: not a Label Studio JSON export. Re-export with Export > JSON "
                 f"(not JSON-MIN or CSV): every task must carry an 'annotations' list.")

    latest = {}  # review_id -> (timestamp, annotation)
    for task in tasks:
        rid = task["data"].get("review_id")
        if rid not in reviews:
            sys.exit(f"{path.name}: review {rid!r} is not in the review set; wrong project or wrong --set?")
        if task["data"].get("text") != reviews[rid]["text"]:
            sys.exit(f"{path.name}: the text of {rid} differs from data/v1; was the task file edited?")
        for ann in task["annotations"]:
            if ann.get("was_cancelled"):
                continue
            stamp = ann.get("updated_at") or ann.get("created_at") or ""
            if rid in latest:
                notes["repeated"].append(f"{path.name}: {rid}")
            if rid not in latest or stamp > latest[rid][0]:
                latest[rid] = (stamp, ann)

    marks = {}
    for rid, (_, ann) in latest.items():
        text, spans = reviews[rid]["text"], word_spans(reviews[rid]["tokens"])
        words, flags = set(), set()
        for item in ann.get("result", []):
            if item.get("type") == "labels":
                words.update(words_in_selection(text, spans, item["value"], f"{path.name}: {rid}", notes))
            elif item.get("type") == "choices":
                flags.update(item["value"].get("choices", []))
        marks[rid] = {"words": words, "flags": flags}
    return marks


# ---------------------------------------------------------------- statistics
# Each statistic is a function of per-review sums, so the bootstrap resamples reviews
# and adds up their parts.

def alpha_parts(X):
    """X: (words, markers), 1 marked, 0 not, nan missing. Returns sums for nominal alpha."""
    m = (~np.isnan(X)).sum(1)
    n1 = np.nansum(X, 1)
    ok = m >= 2  # only words seen by two or more markers are pairable
    m, n1 = m[ok], n1[ok]
    n0 = m - n1
    return np.array([(n1 * n0 / (m - 1)).sum(), n1.sum(), n0.sum(), ok.sum()], dtype=float)


def alpha(s):
    disagree, n1, n0 = s[0], s[1], s[2]
    n = n1 + n0
    return 1 - (n - 1) * disagree / (n1 * n0) if n1 * n0 > 0 else np.nan


def pair_parts(a, b):
    """a, b: 0/1 arrays over one review's words. Returns [both, a, b, words]."""
    return np.array([(a * b).sum(), a.sum(), b.sum(), len(a)], dtype=float)


def token_f1(s):
    both, na, nb, _ = s
    return 2 * both / (na + nb) if na + nb > 0 else np.nan


def cohen_kappa(s):
    both, na, nb, n = s
    observed = (n - na - nb + 2 * both) / n
    expected = (na * nb + (n - na) * (n - nb)) / n ** 2
    return (observed - expected) / (1 - expected) if expected < 1 else np.nan


def with_ci(parts, stat):
    parts = np.asarray(parts, dtype=float)
    value = stat(parts.sum(0))
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(parts), np.full(len(parts), 1 / len(parts)), size=N_BOOT)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        boot = np.array([stat(s) for s in weights @ parts])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return value, lo, hi


# ---------------------------------------------------------------- main

def main(folder, set_path, out_path):
    with open(set_path, encoding="utf-8") as f:
        reviews = {r["id"]: r for r in map(json.loads, f)}
    for r in reviews.values():
        assert r["text"].split(" ") == r["tokens"], f"{r['id']}: text is not its tokens joined by single spaces"

    files = sorted(folder.glob("*.json"))
    if len(files) < 2:
        sys.exit(f"Found {len(files)} export(s) in {folder}; agreement needs at least two markers.")
    notes = {"selections": 0, "cut_words": 0, "no_words": [], "offset_mismatch": [], "repeated": []}
    marks = {}
    for path in files:
        name = path.stem.split("_", 1)[1] if "_" in path.stem else path.stem
        if name in marks:
            sys.exit(f"Two exports for marker {name!r} in {folder}")
        marks[name] = read_export(path, reviews, notes)
    markers = list(marks)

    ids = [rid for rid in reviews if any(rid in m for m in marks.values())]
    matrix = {}  # review_id -> (words, markers) array
    for rid in ids:
        X = np.full((len(reviews[rid]["tokens"]), len(markers)), np.nan)
        for j, name in enumerate(markers):
            if rid in marks[name]:
                X[:, j] = 0
                X[sorted(marks[name][rid]["words"]), j] = 1
        matrix[rid] = X

    rows = []

    def add(scope, statistic, a, b, value, lo=np.nan, hi=np.nan, n_reviews=None, n_units=None):
        rows.append(dict(scope=scope, statistic=statistic, marker_a=a, marker_b=b,
                         value=float(value), ci_low=float(lo), ci_high=float(hi),
                         n_reviews=n_reviews, n_units=n_units))

    for scope in ["all"] + LABELS:
        scoped = [rid for rid in ids if scope == "all" or reviews[rid]["label"] == scope]
        parts = [alpha_parts(matrix[rid]) for rid in scoped]
        if parts:
            add(scope, "krippendorff_alpha", "all", "", *with_ci(parts, alpha),
                n_reviews=len(scoped), n_units=int(sum(p[3] for p in parts)))

    for a, b in itertools.combinations(markers, 2):
        shared = [rid for rid in ids if rid in marks[a] and rid in marks[b]]
        if not shared:
            continue
        ia, ib = markers.index(a), markers.index(b)
        parts = [pair_parts(matrix[rid][:, ia], matrix[rid][:, ib]) for rid in shared]
        n_words = int(sum(p[3] for p in parts))
        add("all", "token_f1", a, b, *with_ci(parts, token_f1), n_reviews=len(shared), n_units=n_words)
        add("all", "cohen_kappa", a, b, *with_ci(parts, cohen_kappa), n_reviews=len(shared), n_units=n_words)

    for name in markers:
        done = marks[name]
        n = len(done)
        add("all", "reviews_submitted", name, "", n, n_reviews=n)
        add("all", "words_marked_per_review", name, "", np.mean([len(m["words"]) for m in done.values()]), n_reviews=n)
        add("all", "share_nothing_marked", name, "", np.mean([not m["words"] for m in done.values()]), n_reviews=n)
        for flag in FLAGS:
            add("all", f"flag_rate:{flag}", name, "", np.mean([flag in m["flags"] for m in done.values()]), n_reviews=n)

    table = pd.DataFrame(rows).astype({"n_reviews": "Int64", "n_units": "Int64"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Round once, on writing; the printed report rounds the unrounded values (no double rounding)
    table.round({"value": 4, "ci_low": 4, "ci_high": 4}).to_csv(out_path, index=False, encoding="utf-8")
    report(folder, set_path, reviews, ids, markers, marks, table, notes, out_path)


def report(folder, set_path, reviews, ids, markers, marks, table, notes, out_path):
    def ci(r):
        return f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"

    print(f"{folder}: {len(markers)} markers ({', '.join(markers)}), "
          f"{len(ids)} of {len(reviews)} reviews in {set_path.name} marked by at least one\n")

    per = table[table.statistic.isin(["reviews_submitted", "words_marked_per_review", "share_nothing_marked"])
                | table.statistic.str.startswith("flag_rate:")]
    per = per.pivot(index="marker_a", columns="statistic", values="value").loc[markers]
    per = per.rename(columns=lambda c: c.replace("flag_rate:", "")).rename_axis(None).rename_axis(None, axis=1)
    order = ["reviews_submitted", "words_marked_per_review", "share_nothing_marked"] + FLAGS
    per = per.astype({"reviews_submitted": int})
    print("Per marker (flag columns: share of submitted reviews with the flag ticked)")
    print(per[order].rename(columns={"reviews_submitted": "submitted", "words_marked_per_review": "words/review",
                                     "share_nothing_marked": "nothing marked"}).to_string(
        float_format=lambda x: f"{x:.2f}"), "\n")
    for name in markers:
        missing = [rid for rid in reviews if rid not in marks[name]]
        if missing:
            print(f"  {name} has not submitted {len(missing)}: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")

    print("\nKrippendorff's alpha, nominal, one unit per (review, word); 95% bootstrap CI over reviews")
    for r in table[table.statistic == "krippendorff_alpha"].itertuples():
        print(f"  {r.scope:<9} {ci(r)}   {r.n_reviews} reviews, {r.n_units} words")

    print("\nPairs: token-F1 = 2|A and B| / (|A| + |B|) pooled over shared reviews; Cohen's kappa over the same words")
    f1 = table[table.statistic == "token_f1"].set_index(["marker_a", "marker_b"])
    kappa = table[table.statistic == "cohen_kappa"].set_index(["marker_a", "marker_b"])
    width = max(len(f"{a} - {b}") for a, b in f1.index) if len(f1) else 0
    for key in f1.index:
        print(f"  {' - '.join(key):<{width}}   token-F1 {ci(f1.loc[key])}   "
              f"kappa {ci(kappa.loc[key])}   {f1.loc[key].n_reviews} reviews")

    print(f"\nMapping: {notes['selections']} highlights; {notes['cut_words']} cut through a word "
          f"(counted as the whole word); {len(notes['no_words'])} covered no word")
    for kind, label in [("offset_mismatch", "Highlights whose offsets do not match their text"),
                        ("repeated", "Reviews submitted more than once (the latest is used)"),
                        ("no_words", "Highlights on spaces only")]:
        if notes[kind]:
            print(f"  {label}: {len(notes[kind])}")
            for line in notes[kind][:10]:
                print(f"    {line}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT / "annotations/pilot")
    ap.add_argument("--set", type=Path, help="the reviews that were marked (.jsonl from data/v1/annotation)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    set_path = args.set or REVIEW_SETS.get(args.folder.resolve().name)
    if set_path is None:
        ap.error(f"cannot tell which reviews {args.folder} holds: pass --set")
    main(args.folder, set_path, args.out or ROOT / "results/metrics" / f"agreement_{args.folder.resolve().name}.csv")
