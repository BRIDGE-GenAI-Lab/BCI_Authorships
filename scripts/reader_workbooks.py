"""The two Excel files for two readers of decoded messages, and the rates their answers give.

Each reader judges every version of every message that came out with an error; versions with the same text are read once.
The sheets of ``reader_kit.py`` follow one another, so that two versions of one message stand at least 40 lines apart, and
the two readers meet the versions in a different order. The right message stays hidden until the reader has said whether the
decoded one reads like a normal message. The files do not say how a line was made.

    python scripts/reader_workbooks.py --write FOLDER    writes the two files
    python scripts/reader_workbooks.py --score FOLDER    reads the two filled files and prints the rates
    python scripts/reader_workbooks.py --table FOLDER    writes their answers to results/inputs/message_reading.csv

One of the authors filled in the first file and a language model the second one; ``message_reading.py`` counts them separately.
Needs openpyxl, and the sheets and the key that ``reader_kit.py`` wrote to output/reader_kit/.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from message_reading import RATERS, TABLE as ANSWERED  # noqa: E402
from reader_kit import ANSWERS, FOLDER, decoded_messages, kappa, scores  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402

PARTS = {1: (1, 2, 3), 2: (5, 6, 4)}  # the sheets behind each file; sheets 4 to 6 hold the versions of sheets 1 to 3 again
FILES = {number: f"Message_reading_Reader_{number}.xlsx" for number in PARTS}
APART, FIRST_ROW, SHORT = 40, 4, {"y": "yes", "n": "no", "p": "partly"}
GUIDE, TABLE = "Read me first", "Messages"
MEANING = (("1. Does it read like a normal message?", "yes", "You would take it for a normal message and not notice that anything went wrong."),
           ("", "no", "You would notice that something went wrong."),
           ("2. Is the meaning kept?", "yes", "You would understand the right message, even if there are typing errors."),
           ("", "partly", "You would understand part of it, but something important is missing, wrong or unclear."),
           ("", "no", "You would not understand it, or you would understand something else."))
EXAMPLES = (("CAN YOU CLOSE THE WIMDOW", "no", "yes"), ("CAN YOU CLOSE THAT WINDOW", "yes", "yes"), ("CAN YOU CLOSE THE WIND", "no", "partly"),
            ("CAN YOU CLEAN THE WINDOW", "yes", "no"), ("CQN YKU LL3WE T2E PINBOR", "no", "no"))
RIGHT = "CAN YOU CLOSE THE WINDOW"


def reading_order(pages, parts, seed) -> pd.DataFrame:
    """The lines of one file: every text once, sheet after sheet, two versions of a message at least APART lines apart."""
    table = pd.concat([pages[r].assign(part=i) for i, r in enumerate(parts)], ignore_index=True).drop_duplicates(["wanted", "came_out"])
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        ordered, last, before = [], {}, 0
        for _, part in table.groupby("part", sort=True):
            start = sum(map(len, ordered))
            due = np.array([last[w] if last.get(w, -1) >= before else rng.uniform(before, start) for w in part["wanted"]]) + rng.uniform(0, APART, len(part))
            ordered.append(part.iloc[np.argsort(due)])
            last.update({w: start + i for i, w in enumerate(ordered[-1]["wanted"])})
            before = start
        lines = pd.concat(ordered, ignore_index=True)
        lines.insert(0, "line", np.arange(1, len(lines) + 1))
        if not (lines.groupby("wanted")["line"].diff() < APART).any():
            return lines[["line", "wanted", "came_out"]]
    raise ValueError(f"no order keeps two versions of a message {APART} lines apart")


def two_files(pages, seed=SEED) -> tuple[dict, pd.DataFrame]:
    """({file: lines}, link). ``link`` gives, for every line of the six sheets, the file and the line where its text is read."""
    files, link = {}, []
    for number, parts in PARTS.items():
        files[number] = reading_order(pages, parts, seed + number)
        for r in parts:
            found = pages[r][["item", "wanted", "came_out"]].merge(files[number], on=["wanted", "came_out"], validate="many_to_one")
            link.append(found.assign(reader=r, file=number)[["reader", "item", "file", "line"]])
    return files, pd.concat(link, ignore_index=True)


def write_workbook(path, lines, number):
    """One file: a page with instructions and the table, where only the answers can be changed."""
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    fill, font = (lambda c: PatternFill("solid", start_color=c, end_color=c)), (lambda **k: Font(name="Arial", **{"size": 12, **k}))
    line = Side(style="thin", color="BFBFBF")
    box, wrap = Border(left=line, right=line, top=line, bottom=line), Alignment(wrap_text=True, vertical="center")
    centre, inset = (Alignment(horizontal=side, vertical="center", wrap_text=True, indent=i) for side, i in (("center", 0), ("left", 1)))
    head, opened, done, plain = "1F3864", "FFF2CC", "E2EFDA", "F7F7F7"
    tall = lambda text, width: 10 + 16 * max(1, len(textwrap.wrap(text, width)))  # noqa: E731

    book = Workbook()
    book.properties.creator, book.properties.title = "Reading study", f"Message reading, reader {number}"
    guide, table = book.active, book.create_sheet(TABLE)
    guide.title, n = GUIDE, len(lines)
    last = FIRST_ROW + n - 1

    def say(row, text, **style):
        guide.merge_cells(start_row=row, end_row=row, start_column=1, end_column=4)
        guide.cell(row, 1, text).font = font(**style)
        guide.cell(row, 1).alignment = wrap
        guide.row_dimensions[row].height = 28 if style else tall(text, 118) - 4

    def cells(sheet, row, values, heading=False, centred=()):
        for c, value in enumerate(values, 1):
            cell = sheet.cell(row, c, value)
            cell.font, cell.border = font(bold=heading, color="FFFFFF" if heading else "000000"), box
            cell.alignment = centre if heading or c in centred else inset
            if heading:
                cell.fill = fill(head)

    for column, width in zip("ABCD", (44, 22, 50, 22)):
        guide.column_dimensions[column].width = width
    say(1, "Can these messages still be understood?", bold=True, size=16)
    say(2, f"Reader {number} of {len(PARTS)}, {n} lines")
    say(4, "What this is about", bold=True)
    say(5, "A computer typed short everyday messages from recorded brain signals, and some letters came out wrong. We want to know whether people would still understand these messages.")
    say(7, "What to do", bold=True)
    for row, text in enumerate((f'1. Open the sheet "{TABLE}" (tab at the bottom). Fill in the two yellow columns, line by line. Nothing else needs to be changed.',
                                '2. Read "What came out" and answer the first question. The right message then appears beside it.',
                                "3. Compare the two and answer the second question. Please do not change your first answer after that.",
                                "4. Please answer every line. You can stop at any time, save the file and go on later."), 8):
        say(row, text)
    cells(guide, 13, ("Question", "Answer", "Choose it when"), heading=True)
    for row, values in enumerate(MEANING, 14):
        cells(guide, row, values, centred=(2,))
        guide.row_dimensions[row].height = tall(values[2], 48)
    say(20, "Examples", bold=True)
    cells(guide, 21, ("What came out", "1. Reads like a normal message?", "What it should say", "2. Is the meaning kept?"), heading=True)
    guide.row_dimensions[21].height = 36
    for row, (came_out, normal, kept) in enumerate(EXAMPLES, 22):
        cells(guide, row, (came_out, normal, RIGHT, kept), centred=(2, 4))
        guide.row_dimensions[row].height = 22
    say(28, "Good to know", bold=True)
    for row, text in enumerate(("There is no punctuation and there are no apostrophes, so THATS FINE is normal.",
                                "The same message can come up to three times, typed differently. Judge each line on its own.",
                                "Some of the right messages contain small slips themselves. Take them as they are.",
                                "Your first impression counts. Please do not talk about the lines with the other reader until you have both finished.",
                                "The Tab key jumps to the next yellow cell. You can type the answer or choose it from the list."), 29):
        say(row, text)
    say(35, "When you are done", bold=True)
    say(36, f'The counter above the table says "Done: {n} of {n}". Save the file and send it back under the same name.')
    guide["A37"], guide["A37"].font, guide["A37"].alignment = "Your initials:", font(), Alignment(horizontal="right", vertical="center")
    guide["B37"].fill, guide["B37"].border, guide["B37"].protection, guide["B37"].font = fill(opened), box, Protection(locked=False), font()
    guide.row_dimensions[37].height = 22

    for column, width in zip("ABCDE", (7, 58, 19, 58, 19)):
        table.column_dimensions[column].width = width
    table["A1"], table["A1"].font = f"Reader {number}", font(bold=True, size=14)
    table["A2"], table["A2"].font = "Yellow cells are still open and turn green when you answer. The Tab key jumps to the next one.", font(size=11)
    table["D1"] = f'="Done: "&SUMPRODUCT((C{FIRST_ROW}:C{last}<>"")*(E{FIRST_ROW}:E{last}<>""))&" of "&COUNTA(B{FIRST_ROW}:B{last})'
    table["D1"].font, table.row_dimensions[1].height = font(bold=True, size=14), 24
    cells(table, FIRST_ROW - 1, ("Line", "What came out", "1. Does it read like a normal message?\nyes / no",
                                 "What it should say\n(appears after question 1)", "2. Is the meaning kept?\nyes / partly / no"), heading=True)
    table.row_dimensions[FIRST_ROW - 1].height = 68
    for row, (item, wanted, came_out) in enumerate(lines[["line", "wanted", "came_out"]].itertuples(index=False), FIRST_ROW):
        cells(table, row, (int(item), came_out, None, wanted, None), centred=(1, 3, 5))
        table.cell(row, 4).fill = fill(plain)
        for c in (3, 5):
            table.cell(row, c).fill, table.cell(row, c).protection = fill(opened), Protection(locked=False)
        table.row_dimensions[row].height = max(tall(wanted, 36), tall(came_out, 36))
    table.conditional_formatting.add(f"D{FIRST_ROW}:D{last}", FormulaRule(formula=[f"LEN($C{FIRST_ROW})=0"], font=Font(color=plain), fill=PatternFill("solid", start_color=plain, end_color=plain, bgColor=plain)))
    for column, answers in (("C", "$B$14:$B$15"), ("E", "$B$16:$B$18")):
        cover = f"{column}{FIRST_ROW}:{column}{last}"
        table.conditional_formatting.add(cover, FormulaRule(formula=[f"LEN({column}{FIRST_ROW})>0"], fill=PatternFill("solid", start_color=done, end_color=done, bgColor=done)))
        rule = DataValidation(type="list", formula1=f"'{GUIDE}'!{answers}", allow_blank=True, showErrorMessage=True, errorTitle="Please choose from the list",
                              error="Please answer yes or no." if column == "C" else "Please answer yes, partly or no.")
        rule.add(cover)
        table.add_data_validation(rule)
    table.freeze_panes = f"A{FIRST_ROW}"
    for chosen in table.sheet_view.selection:
        chosen.activeCell = chosen.sqref = f"C{FIRST_ROW}"
    for sheet in (guide, table):
        sheet.protection.sheet, sheet.protection.formatColumns, sheet.protection.formatRows = True, False, False
        sheet.page_setup.orientation, sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = "landscape", 1, 0
        sheet.sheet_properties.pageSetUpPr.fitToPage, sheet.sheet_view.showGridLines = True, False
    guide.page_setup.fitToHeight = 1
    table.print_title_rows = f"{FIRST_ROW - 1}:{FIRST_ROW - 1}"
    book.save(path)


def read_file(path, lines) -> pd.DataFrame:
    """The answers of one filled file. Stops and names the lines where an answer is missing or unknown or a text was changed."""
    from openpyxl import load_workbook

    found = {int(row[0]): row for row in load_workbook(path, data_only=True)[TABLE].iter_rows(min_row=FIRST_ROW, max_col=5, values_only=True) if isinstance(row[0], (int, float))}
    same, wrong, out = (lambda a, b: str(a).split() == str(b).split()), [], []
    for line, wanted, came_out in lines[["line", "wanted", "came_out"]].itertuples(index=False):
        _, seen, normal, right, kept = found.get(line, (line, None, None, None, None))
        if not (same(seen, came_out) and same(right, wanted)):
            wrong.append(f"line {line} (text changed)")
        given = {name: str(value or "").strip().lower() for name, value in (("meaning_kept", kept), ("reads_normally", normal))}
        given = {name: SHORT.get(value, value) for name, value in given.items()}
        wrong += [f"line {line} ({name}: {value or 'no answer'})" for name, value in given.items() if value not in ANSWERS[name]]
        out.append({"line": line, **given})
    if wrong:
        raise ValueError(f"{Path(path).name}: {len(wrong)} to check: {'; '.join(wrong[:15])}")
    return pd.DataFrame(out)


def filled_pages(folder, files, link) -> dict:
    """The six sheets of ``reader_kit.py`` with the answers of the two filled files."""
    answers = pd.concat([read_file(Path(folder) / FILES[number], lines).assign(file=number) for number, lines in files.items()])
    table = link.merge(answers, on=["file", "line"], validate="many_to_one")
    return {int(r): page[["item", *ANSWERS]].reset_index(drop=True) for r, page in table.groupby("reader")}


def answered_table(folder, files, link, key, pages, wanted) -> pd.DataFrame:
    """One line per message and way of decoding: the text wanted (``wanted``: message -> text), the text that came out, and the answers of the author and of the language model."""
    texts = pd.concat([page[["item", "wanted", "came_out"]].assign(reader=r) for r, page in pages.items()])
    answers = pd.concat([page.assign(reader=r) for r, page in filled_pages(folder, files, link).items()])
    rows = key.merge(texts, on=["reader", "item"], how="left").merge(answers, on=["reader", "item"], how="left")
    right = rows["message"].map(wanted)
    if (rows["wanted"].fillna(right) != right).any():
        raise ValueError("a sheet holds another text than the message had")
    rows["wanted"], rows["came_out"] = right, rows["came_out"].where(rows["item"] > 0, right)
    rows[list(ANSWERS)] = rows[list(ANSWERS)].fillna("")
    table = None
    for rater, parts in zip(RATERS, PARTS.values()):
        mine = rows[rows["reader"].isin(parts)].rename(columns={name: f"{rater}_{name}" for name in ANSWERS}).drop(columns=["reader", "item"])
        table = mine if table is None else table.merge(mine, on=["person", "message", "way", "wanted", "came_out"], validate="one_to_one")
    return table[["person", "message", "way", "wanted", "came_out", *(f"{r}_{name}" for r in RATERS for name in ("reads_normally", "meaning_kept"))]].sort_values(["message", "way"]).reset_index(drop=True)


def agreement(folder, files) -> dict:
    """How often the two readers gave the same answer; every line counts once."""
    first, second = (read_file(Path(folder) / FILES[number], lines).merge(lines, on="line") for number, lines in files.items())
    both = first.merge(second, on=["wanted", "came_out"], suffixes=("_1", "_2"), validate="one_to_one")
    pairs = {name: (both[f"{name}_1"].to_numpy(), both[f"{name}_2"].to_numpy()) for name in ANSWERS}
    return {name: {"items": len(both), "same_answer": float(100 * np.mean(a == b)), "kappa": kappa(a, b)} for name, (a, b) in pairs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", type=Path, metavar="FOLDER", help="write the two files into this folder")
    action.add_argument("--score", type=Path, metavar="FOLDER", help="folder with the two filled files")
    action.add_argument("--table", type=Path, metavar="FOLDER", help="folder with the two filled files; writes their answers as one table")
    args = parser.parse_args(argv)
    pages = {r: pd.read_csv(FOLDER / f"reader_{r}.csv", keep_default_na=False) for parts in PARTS.values() for r in parts}
    files, link = two_files(pages)
    if args.table:
        table = answered_table(args.table, files, link, pd.read_csv(FOLDER / "key.csv"), pages, decoded_messages().set_index("message")["target"])
        ANSWERED.write_text("# Decoded messages and what an author and a language model answered about them. Written by scripts/reader_workbooks.py.\n" + table.to_csv(index=False))
        print(f"{len(table)} lines written to {ANSWERED.relative_to(PROJECT)}")
        return 0
    if args.score:
        rates = scores(filled_pages(args.score, files, link), pd.read_csv(FOLDER / "key.csv"), N_BOOTSTRAP, SEED)
        print(json.dumps({**rates, "readers": len(files), "agreement": agreement(args.score, files)}, indent=1))
        return 0
    args.write.mkdir(parents=True, exist_ok=True)
    for number, lines in files.items():
        path = args.write / FILES[number]
        if path.exists():
            raise SystemExit(f"{path} is already there and may hold answers; move it first")
        write_workbook(path, lines, number)
        gaps = lines.groupby("wanted")["line"].diff().min()
        print(f"{path.name}: {len(lines)} lines, two versions of one message at least {int(gaps)} lines apart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
