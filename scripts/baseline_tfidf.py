"""TF-IDF + logistic regression baseline (protocol, Models table, first row).

Word unigrams and bigrams of the `text` field. Features come from splitting on
whitespace, so a feature is always whole words: scikit-learn's default token
pattern breaks Bangla words apart at vowel signs (ডিজাইনটি -> ইনট). C is chosen
by dev macro-F1 (ties go to the smaller C); the chosen model, trained on train
only, is scored once on test.

Usage:
    python scripts/baseline_tfidf.py [--splits data/v1/splits] [--results results]

Writes:
    results/metrics/baselines.csv          one row per model and seed (an older row for the same model and seed is replaced)
    results/predictions/tfidf_lr_42.jsonl  test predictions: id, predicted label, three probabilities
"""
import argparse
import inspect
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Positive", "Negative", "Neutral"]
MODEL = "tfidf_lr"
SEED = 42  # one run (protocol); lbfgs is deterministic, the seed names the output files
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]


def logreg(C):
    """Logistic regression with inverse regularisation strength C.

    scikit-learn 1.10 replaced C with alpha = 1/C (same model); use whichever this version has.
    """
    kw = dict(solver="lbfgs", max_iter=5000, random_state=SEED)
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1 / C, **kw)
    return LogisticRegression(C=C, **kw)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main(splits, results):
    data = {name: load(splits / f"{name}.jsonl") for name in ["train", "dev", "test"]}
    text = {k: [r["text"] for r in v] for k, v in data.items()}
    gold = {k: [r["label"] for r in v] for k, v in data.items()}

    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(1, 2))
    X = {"train": vec.fit_transform(text["train"])}
    X["dev"], X["test"] = vec.transform(text["dev"]), vec.transform(text["test"])
    print(f"features: {X['train'].shape[1]:,} (word unigrams and bigrams from train)")

    best = None
    for C in C_GRID:
        clf = logreg(C).fit(X["train"], gold["train"])
        dev_f1 = f1_score(gold["dev"], clf.predict(X["dev"]), labels=LABELS, average="macro")
        print(f"C={C:<6} dev macro-F1 {dev_f1:.4f}")
        if best is None or dev_f1 > best[1]:
            best = (C, dev_f1, clf)
    C, dev_f1, clf = best

    proba = clf.predict_proba(X["test"])
    proba = proba[:, [list(clf.classes_).index(lab) for lab in LABELS]]  # columns in LABELS order
    pred = [LABELS[i] for i in proba.argmax(1)]
    row = {
        "model": MODEL, "seed": SEED, "C": C,
        "dev_macro_f1": round(dev_f1, 4),
        "test_accuracy": round(accuracy_score(gold["test"], pred), 4),
        "test_macro_f1": round(f1_score(gold["test"], pred, labels=LABELS, average="macro"), 4),
        "n_test": len(pred),
    }

    pred_dir = results / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    with open(pred_dir / f"{MODEL}_{SEED}.jsonl", "w", encoding="utf-8") as f:
        for r, p, pr in zip(data["test"], pred, proba):
            rec = {"id": r["id"], "pred_label": p}
            rec.update({f"prob_{lab.lower()}": round(float(x), 6) for lab, x in zip(LABELS, pr)})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    metrics_path = results / "metrics" / "baselines.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([row])
    if metrics_path.exists():
        old = pd.read_csv(metrics_path)
        old = old[~((old["model"] == MODEL) & (old["seed"] == SEED))]
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(metrics_path, index=False)

    print(f"\nchosen C={C}: dev macro-F1 {row['dev_macro_f1']}, "
          f"test accuracy {row['test_accuracy']}, test macro-F1 {row['test_macro_f1']}")
    print(f"wrote {metrics_path} and {pred_dir / f'{MODEL}_{SEED}.jsonl'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=Path, default=ROOT / "data/v1/splits")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    main(args.splits, args.results)
