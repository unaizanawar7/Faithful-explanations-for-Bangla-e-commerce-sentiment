"""Build an Excel marking workbook from a review set (replaces Label Studio).

Each review takes two rows on the Mark sheet: a grey row with its words, one per
cell, and a white row underneath where the marker types 1 under every word that
supports the label. A marked word turns yellow. Flags and "Nothing to mark" are
typed as 1 in their own columns. Column D shows a tick when a review is finished.

Usage:
    python scripts/make_marking_workbook.py data/v1/annotation/pilot_dev100.jsonl pilot data/v1/marking/pilot_marking.xlsx

Read filled workbooks back with scripts/excel_to_labelstudio.py.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 42
FIRST_WORD_COL = 11  # column K
FLAG_COLS = {  # column letter -> header (the header text is read back by the converter)
    "E": "Nothing to mark",
    "F": "Mixed sentiment",
    "G": "Negation",
    "H": "Sarcasm",
    "I": "Reads machine-translated",
    "J": "Label looks wrong",
}
UI = "Arial"
BANGLA = "Nirmala UI"  # ships with Windows; other systems fall back to their Bangla font

GREY = PatternFill("solid", fgColor="EDEDED")
DARK = PatternFill("solid", fgColor="BFBFBF")
HEAD = PatternFill("solid", fgColor="D9E1F2")
YELLOW = PatternFill("solid", fgColor="FFE066")
GREEN = PatternFill("solid", fgColor="C6EFCE")
THIN = Side(style="thin", color="BFBFBF")
THICK = Side(style="medium", color="7F7F7F")
EXAMPLE = {  # a real dev review that is not in the pilot or the annotation set (guidelines example 7)
    "id": "bec00179", "label": "Neutral",
    "tokens": ["ফ্যাব্রিক", "ভালো", "কিন্তু", "খুব", "টেকসই", "নয়"],
    "marked": [1, 4, 5], "flags": ["F", "G"],
}


def write_header(ws, row, n_words):
    heads = ["#", "Review ID", "Label", "Done"] + list(FLAG_COLS.values()) + [f"Word {i}" for i in range(1, n_words + 1)]
    for col, text in enumerate(heads, start=1):
        c = ws.cell(row=row, column=col, value=text)
        c.font = Font(name=UI, bold=True, size=10)
        c.fill = HEAD
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = Border(bottom=THICK)
    ws.row_dimensions[row].height = 42


def write_review(ws, r, number, rid, label, tokens, n_words, unlock):
    """Words on row r, marks on row r + 1. Returns nothing; formats both rows."""
    last = get_column_letter(FIRST_WORD_COL + n_words - 1)
    for col, value in zip("ABC", [number, rid, label]):
        ws.merge_cells(f"{col}{r}:{col}{r + 1}")
        c = ws[f"{col}{r}"]
        c.value = value
        c.font = Font(name=UI, size=10, bold=(col == "C"))
        c.alignment = Alignment(horizontal="center", vertical="center")
    ws.merge_cells(f"D{r}:D{r + 1}")
    ws[f"D{r}"] = f'=IF(OR(E{r}=1,COUNTIF(K{r + 1}:{last}{r + 1},1)>0),"✓","")'
    ws[f"D{r}"].font = Font(name=UI, size=14, bold=True, color="2E7D32")
    ws[f"D{r}"].alignment = Alignment(horizontal="center", vertical="center")
    for col in FLAG_COLS:
        ws.merge_cells(f"{col}{r}:{col}{r + 1}")
        c = ws[f"{col}{r}"]
        c.font = Font(name=UI, size=12, bold=True)
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.protection = Protection(locked=not unlock)
    for j in range(n_words):
        col = FIRST_WORD_COL + j
        word = ws.cell(row=r, column=col)
        mark = ws.cell(row=r + 1, column=col)
        if j < len(tokens):
            word.value = tokens[j]
            word.font = Font(name=BANGLA, size=12)
            word.fill = GREY
            word.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            mark.font = Font(name=UI, size=11, bold=True)
            mark.alignment = Alignment(horizontal="center", vertical="center")
            mark.protection = Protection(locked=not unlock)
        else:
            word.fill = DARK
            mark.fill = DARK
    for col in range(1, FIRST_WORD_COL + n_words):
        ws.cell(row=r, column=col).border = Border(top=THICK, left=THIN, right=THIN)
        ws.cell(row=r + 1, column=col).border = Border(bottom=THICK, left=THIN, right=THIN, top=THIN)
    ws.row_dimensions[r].height = 30
    ws.row_dimensions[r + 1].height = 22


def add_rules(ws, first_row, last_row, n_words):
    last = get_column_letter(FIRST_WORD_COL + n_words - 1)
    words = f"K{first_row}:{last}{last_row}"
    # word rows are even when first_row is even: the word lights up when the cell below holds 1
    parity_word = "ISEVEN" if first_row % 2 == 0 else "ISODD"
    parity_mark = "ISODD" if first_row % 2 == 0 else "ISEVEN"
    ws.conditional_formatting.add(words, FormulaRule(
        formula=[f"AND({parity_word}(ROW()),K{first_row + 1}=1)"], fill=YELLOW, font=Font(bold=True)))
    ws.conditional_formatting.add(words, FormulaRule(
        formula=[f"AND({parity_mark}(ROW()),K{first_row}=1)"], fill=YELLOW))
    ws.conditional_formatting.add(f"E{first_row}:J{last_row}", FormulaRule(
        formula=[f"E{first_row}=1"], fill=GREEN))


def set_widths(ws, n_words):
    for col, width in {"A": 5, "B": 11, "C": 10, "D": 6, "E": 9, "F": 9, "G": 9, "H": 9, "I": 11, "J": 9}.items():
        ws.column_dimensions[col].width = width
    for j in range(n_words):
        ws.column_dimensions[get_column_letter(FIRST_WORD_COL + j)].width = 14


def main(set_path, round_name, out_path):
    rows = [json.loads(line) for line in open(set_path, encoding="utf-8")]
    df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    n = len(df)
    n_words = max(len(t) for t in df["tokens"])

    wb = Workbook()
    how = wb.active
    how.title = "How to"
    mark = wb.create_sheet("Mark")

    # ---------------- Mark sheet ----------------
    write_header(mark, 1, n_words)
    for k, r in enumerate(df.itertuples()):
        write_review(mark, 2 + 2 * k, k + 1, r.id, r.label, r.tokens, n_words, unlock=True)
    last_row = 1 + 2 * n
    add_rules(mark, 2, last_row, n_words)
    set_widths(mark, n_words)
    dv = DataValidation(type="whole", operator="equal", formula1="1", allow_blank=True,
                        showErrorMessage=True, errorTitle="Type 1 or leave empty",
                        error="Type 1 to mark a word or tick a box. To undo, select the cell and press Delete.")
    mark.add_data_validation(dv)
    last = get_column_letter(FIRST_WORD_COL + n_words - 1)
    dv.add(f"E2:J{last_row}")
    for k in range(n):
        dv.add(f"K{3 + 2 * k}:{last}{3 + 2 * k}")
    mark.freeze_panes = "K2"
    mark.protection.sheet = True
    mark.protection.formatColumns = False
    mark.protection.formatRows = False

    # ---------------- How to sheet ----------------
    how.sheet_view.showGridLines = False
    how.column_dimensions["A"].width = 3
    how.column_dimensions["B"].width = 100
    title = "Marking sheet: pilot round (100 reviews)" if round_name == "pilot" else f"Marking sheet: main round ({n} reviews)"
    how["B1"] = title
    how["B1"].font = Font(name=UI, size=16, bold=True)
    how["B2"] = f'="Reviews done: "&COUNTIF(Mark!D2:D{last_row},"✓")&" of {n}"'
    how["B2"].font = Font(name=UI, size=12, bold=True, color="2E7D32")
    steps = [
        ("What to do", True),
        (f"1. Save a copy of this file named {round_name}_<yourname>.xlsx, and work only in that copy.", False),
        ("2. Open the Mark tab. Each review takes two rows: the grey row shows its words, one per cell; the white row under it is where you mark.", False),
        ("3. Type 1 under every word that supports the label in column C. The word turns yellow.", False),
        ("4. Type 1 in any box that applies: Mixed sentiment, Negation, Sarcasm, Reads machine-translated, Label looks wrong.", False),
        ("5. If nothing in a review should be marked, type 1 under Nothing to mark.", False),
        ("6. A green tick appears under Done when a review is finished. Your count is at the top of this page.", False),
        ("7. To undo, select the cell and press Delete. Never change the words, the label or the order of the rows.", False),
        ("8. When every review has a tick, save and send the file to Unaiza.", False),
        ("", False),
        ("The rules in short (full rules and 12 examples: Annotation_guidelines.pdf)", True),
        ("• Mark opinion words: ভালো, বাজে, ত্রুটি, দ্রুত, মাঝারি, and wishes or actions such as বড় হলে ভালো হত.", False),
        ("• Don't mark the thing being talked about (প্রোডাক্ট, ডেলিভারি, কাপড়); mark what is said about it.", False),
        ("• Mark না or নয় together with the word it changes: ভাল নয়, ঘোরে না.", False),
        ("• Skip helper words: খুব, অনেক, এত, একটু, কিন্তু, তবে, হয়েছে, ছিল.", False),
        ("• Half good, half bad: if the label is Neutral, mark both sides; if it is Positive or Negative, mark only the matching side.", False),
        ("• No opinion at all (a plain fact or a question): mark nothing, and type 1 under Nothing to mark.", False),
        ("• Never change a label. If it looks wrong, type 1 under Label looks wrong.", False),
        ("• Work alone, don't discuss reviews, and don't look at any AI results until you have finished.", False),
        ("", False),
        ("Example: open the Example tab to see a finished review.", True),
    ]
    row = 4
    for text, bold in steps:
        c = how.cell(row=row, column=2, value=text)
        c.font = Font(name=BANGLA if any("ঀ" <= ch <= "৿" for ch in text) else UI, size=11, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        row += 1
    # the example block, laid out exactly like the Mark sheet
    ex = wb.create_sheet("Example")
    write_header(ex, 1, len(EXAMPLE["tokens"]))
    write_review(ex, 2, "e.g.", EXAMPLE["id"], EXAMPLE["label"], EXAMPLE["tokens"], len(EXAMPLE["tokens"]), unlock=False)
    for j in EXAMPLE["marked"]:
        ex.cell(row=3, column=FIRST_WORD_COL + j, value=1)
    for col in EXAMPLE["flags"]:
        ex[f"{col}2"] = 1
    add_rules(ex, 2, 3, len(EXAMPLE["tokens"]))
    set_widths(ex, len(EXAMPLE["tokens"]))
    ex.protection.sheet = True
    ex["A5"] = "A Neutral review that is half good, half bad: both sides are marked, and Mixed sentiment and Negation are ticked."
    ex["A5"].font = Font(name=UI, size=11, italic=True)

    wb.move_sheet("Example", offset=-1)  # order: How to, Example, Mark
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"wrote {out_path}: {n} reviews, up to {n_words} words each")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
