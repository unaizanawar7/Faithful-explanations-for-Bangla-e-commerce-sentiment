"""Turn filled Excel marking workbooks into Label Studio JSON exports.

The workbooks come from scripts/make_marking_workbook.py. The output has the same
shape as a Label Studio "JSON" export, so scripts/agreement.py reads it unchanged:
one task per finished review, with one highlight per run of marked words and the
ticked boxes as choices.

A review counts as finished when at least one word is marked or "Nothing to mark"
holds 1. Unfinished reviews are left out, which agreement.py treats as missing.

Usage:
    python scripts/excel_to_labelstudio.py annotations/pilot/pilot_rafi.xlsx [more .xlsx ...]
        [--set data/v1/annotation/pilot_dev100.jsonl] [--out annotations/pilot]

The marker's name and the round come from the file name, <round>_<name>.xlsx; the
JSON is written next to it as <round>_<name>.json unless --out says otherwise.
"""
import argparse
import datetime as dt
import glob
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
REVIEW_SETS = {"pilot": ROOT / "data/v1/annotation/pilot_dev100.jsonl",
               "main": ROOT / "data/v1/annotation/annotate_test1000.jsonl"}
FIRST_WORD_COL = 11  # column K
NOTHING_COL = 5      # column E
FLAG_COLS = {6: "Mixed sentiment", 7: "Negation", 8: "Sarcasm", 9: "Reads machine-translated", 10: "Label looks wrong"}
TICKS = {"1", "1.0", "x", "✓", "true", "yes", "y"}


def ticked(value):
    return value is not None and str(value).strip().lower() in TICKS


def word_spans(tokens):
    spans, pos = [], 0
    for tok in tokens:
        spans.append((pos, pos + len(tok)))
        pos += len(tok) + 1
    return spans


def runs(indices):
    """[1, 2, 4] -> [(1, 2), (4, 4)]"""
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def convert(path, set_path, out_dir):
    reviews = {}
    with open(set_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            reviews[r["id"]] = r
    ws = load_workbook(path)["Mark"]
    stamp = dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")

    # check the header so a file from another tool or an edited layout fails loudly
    expected = ["Nothing to mark"] + list(FLAG_COLS.values())
    found = [ws.cell(row=1, column=c).value for c in range(NOTHING_COL, NOTHING_COL + len(expected))]
    if found != expected:
        sys.exit(f"{path.name}: columns E to J are {found}, expected {expected}. Was the layout changed?")

    tasks, warnings, n_rows = [], [], 0
    row = 2
    while ws.cell(row=row, column=2).value is not None:
        rid = ws.cell(row=row, column=2).value
        n_rows += 1
        if rid not in reviews:
            sys.exit(f"{path.name}: review {rid} (row {row}) is not in {set_path.name}; wrong --set?")
        review = reviews[rid]
        tokens = review["tokens"]
        shown = [ws.cell(row=row, column=FIRST_WORD_COL + j).value for j in range(len(tokens))]
        if shown != tokens:
            sys.exit(f"{path.name}: the words of {rid} (row {row}) were changed; use a fresh copy of the workbook")
        marked = [j for j in range(len(tokens)) if ticked(ws.cell(row=row + 1, column=FIRST_WORD_COL + j).value)]
        extra = [c for c in range(FIRST_WORD_COL + len(tokens), FIRST_WORD_COL + 40)
                 if ticked(ws.cell(row=row + 1, column=c).value)]
        if extra:
            warnings.append(f"{rid}: marks beyond the last word were ignored")
        nothing = ticked(ws.cell(row=row, column=NOTHING_COL).value)
        flags = [name for col, name in FLAG_COLS.items() if ticked(ws.cell(row=row, column=col).value)]
        if nothing and marked:
            warnings.append(f"{rid}: 'Nothing to mark' and marked words both set; the marked words are kept")
        if not marked and not nothing:
            if flags:
                warnings.append(f"{rid}: boxes ticked but no words and no 'Nothing to mark'; counted as unfinished")
            row += 2
            continue

        text, spans = review["text"], word_spans(tokens)
        result = []
        for a, b in runs(marked):
            start, end = spans[a][0], spans[b][1]
            result.append({"from_name": "rationale", "to_name": "text", "type": "labels",
                           "value": {"start": start, "end": end, "text": text[start:end], "labels": ["Key word"]}})
        if flags:
            result.append({"from_name": "flags", "to_name": "text", "type": "choices", "value": {"choices": flags}})
        tasks.append({"data": {"review_id": rid, "text": text, "label": review["label"]},
                      "annotations": [{"id": len(tasks) + 1, "result": result, "was_cancelled": False,
                                       "created_at": stamp, "updated_at": stamp}]})
        row += 2

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}.json"
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{path.name}: {len(tasks)} of {n_rows} reviews finished -> {out}")
    for w in warnings:
        print("  warning:", w)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--set", type=Path, help="the review set the workbooks were made from (.jsonl)")
    ap.add_argument("--out", type=Path, help="folder for the JSON files (default: next to each workbook)")
    args = ap.parse_args()
    # Windows shells pass *.xlsx through unexpanded, so expand patterns here
    paths = []
    for p in args.files:
        matches = sorted(glob.glob(str(p)))
        paths += [Path(m) for m in matches] if matches else [p]
    for path in paths:
        round_name = path.stem.split("_", 1)[0]
        set_path = args.set or REVIEW_SETS.get(round_name)
        if set_path is None:
            ap.error(f"{path.name}: cannot tell the round from the file name; name it pilot_<name>.xlsx or main_<name>.xlsx, or pass --set")
        convert(path, set_path, args.out or path.parent)


if __name__ == "__main__":
    main()
