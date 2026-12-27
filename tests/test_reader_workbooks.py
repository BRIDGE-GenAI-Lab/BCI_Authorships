"""The two Excel files for two readers of decoded messages."""
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

openpyxl = pytest.importorskip("openpyxl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reader_kit import WAYS, scores, sheets  # noqa: E402
from message_reading import read  # noqa: E402
from reader_workbooks import APART, FILES, FIRST_ROW, agreement, answered_table, filled_pages, read_file, two_files, write_workbook  # noqa: E402


def kit(people=40):
    """Three messages per person. In the first one two ways give the same text, in the last one the third way has no error."""
    rows = []
    for p in range(people):
        for m in range(3):
            target = f"I NEED {p} {m}"
            rows.append({"person": f"StudyX:X_{p:02d}", "message": 3 * p + m, "target": target, "eeg_alone": target.replace("NEED", "NXED"),
                         "usual_fusion": target.replace("NEED", "FEED" if m else "NXED"), "whole_text": target if m == 2 else target.replace("NEED", "SEED")})
    return sheets(pd.DataFrame(rows), readers=6, per_person=3, seed=5)


WANTED = pd.Series({3 * p + m: f"I NEED {p} {m}" for p in range(40) for m in range(3)})


def judged(text):
    """NXED is odd but understood, FEED reads well and says something else, SEED is partly right."""
    return ("no", "yes") if "NXED" in text else ("yes", "no") if "FEED" in text else ("Yes ", "partly")


def written(folder, files, answers=judged):
    for number, lines in files.items():
        write_workbook(folder / FILES[number], lines, number)
        book = openpyxl.load_workbook(folder / FILES[number])
        for row in book["Messages"].iter_rows(min_row=FIRST_ROW, max_row=FIRST_ROW + len(lines) - 1):
            row[2].value, row[4].value = answers(row[1].value)
        book.save(folder / FILES[number])


def edit(path, cell, value):
    book = openpyxl.load_workbook(path)
    book["Messages"][cell].value = value
    book.save(path)


def test_each_file_holds_every_version_once():
    pages, _ = kit()
    files, link = two_files(pages, seed=1)
    for lines in files.values():
        assert list(lines["line"]) == list(range(1, 281)) and not lines.duplicated(["wanted", "came_out"]).any()
    first, second = (list(zip(lines["wanted"], lines["came_out"])) for lines in files.values())
    assert set(first) == set(second) and first != second
    assert len(link) == sum(len(page) for page in pages.values())
    for reader, page in pages.items():  # every line of the six sheets leads to a line with the same two texts
        mine = link[link["reader"] == reader].merge(page, on="item")
        read = files[mine["file"].iloc[0]].set_index("line").loc[mine["line"]]
        assert len(mine) == len(page) and mine["file"].nunique() == 1
        assert list(read["came_out"]) == list(mine["came_out"]) and list(read["wanted"]) == list(mine["wanted"])


def test_versions_of_one_message_stand_apart():
    for lines in two_files(kit()[0], seed=1)[0].values():
        gaps = lines.groupby("wanted")["line"].diff().dropna()
        assert len(gaps) == 160 and gaps.min() >= APART


def test_the_file_does_not_say_how_a_line_was_made(tmp_path):
    files, _ = two_files(kit()[0], seed=1)
    write_workbook(tmp_path / FILES[1], files[1], 1)
    packed = zipfile.ZipFile(tmp_path / FILES[1])
    inside = " ".join(packed.read(name).decode("utf8", "ignore") for name in packed.namelist()).lower()
    for word in (*WAYS, "studyx", "fusion", "language model", "eeg"):
        assert word.lower() not in inside
    book = openpyxl.load_workbook(tmp_path / FILES[1])
    assert book.sheetnames == ["Read me first", "Messages"] and all(sheet.sheet_state == "visible" for sheet in book)
    assert not any(column.hidden for sheet in book for column in sheet.column_dimensions.values())
    assert not any(cell.comment for sheet in book for row in sheet.iter_rows() for cell in row)


def test_only_the_answers_can_be_changed(tmp_path):
    files, _ = two_files(kit()[0], seed=1)
    write_workbook(tmp_path / FILES[2], files[2], 2)
    sheet = openpyxl.load_workbook(tmp_path / FILES[2])["Messages"]
    assert sheet.protection.sheet and not sheet.protection.password
    last = FIRST_ROW + 279
    assert {cell.coordinate for row in sheet.iter_rows() for cell in row if not cell.protection.locked} == {f"{c}{r}" for c in "CE" for r in range(FIRST_ROW, last + 1)}
    assert {str(rule.sqref) for rule in sheet.data_validations.dataValidation} == {f"C{FIRST_ROW}:C{last}", f"E{FIRST_ROW}:E{last}"}


def test_filled_files_give_the_known_rates(tmp_path):
    pages, key = kit()
    files, link = two_files(pages, seed=1)
    written(tmp_path, files)
    ways = scores(filled_pages(tmp_path, files, link), key, replicates=50, seed=0)["ways"]
    rate = lambda way, outcome: ways[way][outcome]["estimate"]  # noqa: E731
    assert rate("eeg_alone", "kept") == pytest.approx(100) and rate("eeg_alone", "fluent_and_wrong") == 0
    assert rate("usual_fusion", "kept") == pytest.approx(100 / 3) and rate("usual_fusion", "fluent_and_wrong") == pytest.approx(200 / 3)
    assert rate("whole_text", "without_error") == pytest.approx(100 / 3) and rate("whole_text", "partly_kept") == pytest.approx(200 / 3)


def test_the_table_of_the_answers_gives_the_rates_of_the_filled_files(tmp_path):
    pages, key = kit()
    files, link = two_files(pages, seed=1)
    written(tmp_path, files)
    line = files[2].index[files[2]["came_out"].str.contains("NXED")][0]
    edit(tmp_path / FILES[2], f"E{FIRST_ROW + line}", "no")  # the two files differ in one answer
    table = answered_table(tmp_path, files, link, key, pages, WANTED)
    assert len(table) == 40 * 3 * 3 and not table.isna().any().any() and not table.duplicated(["message", "way"]).any()
    assert ((table["came_out"] == table["wanted"]) == (table["author_meaning_kept"] == "")).all()
    out = read(table, replicates=50, seed=0)
    for name, parts in (("author", (1, 2, 3)), ("language_model", (4, 5, 6))):
        alone = scores({r: p for r, p in filled_pages(tmp_path, files, link).items() if r in parts}, key[key["reader"].isin(parts)], replicates=50, seed=0)
        for way in WAYS:
            for outcome, value in alone["ways"][way].items():
                assert out["raters"][name]["ways"][way][outcome]["estimate"] == pytest.approx(value["estimate"]), (name, way, outcome)
                assert out["raters"][name]["ways"][way][outcome]["ci_low"] == pytest.approx(value["ci_low"]), (name, way, outcome)
    assert out["agreement"]["meaning_kept"]["same_answer"] == pytest.approx(agreement(tmp_path, files)["meaning_kept"]["same_answer"]) and out["agreement"]["meaning_kept"]["same_answer"] < 100


def test_a_message_without_any_error_stands_in_the_table_with_its_text(tmp_path):
    """Nobody read it, so its text is not in the sheets."""
    messages = pd.DataFrame([{"person": f"p{p}", "message": 3 * p + m, "target": WANTED[3 * p + m],
                              **{w: WANTED[3 * p + m].replace("NEED", "NEED" if m == 0 else f"N{i}ED") for i, w in enumerate(WAYS)}} for p in range(40) for m in range(3)])
    pages, key = sheets(messages, readers=6, per_person=3, seed=5)
    files, link = two_files(pages, seed=1)
    written(tmp_path, files, lambda text: ("no", "yes"))
    table = answered_table(tmp_path, files, link, key, pages, WANTED)
    whole = table[table["message"] % 3 == 0]
    assert len(whole) == 40 * 3 and (whole["came_out"] == whole["message"].map(WANTED)).all() and (whole["wanted"] == whole["came_out"]).all() and (whole["author_meaning_kept"] == "").all()
    with pytest.raises(ValueError, match="another text"):
        answered_table(tmp_path, files, link, key, pages, WANTED.replace("I NEED 0 1", "I NEED 0 9"))


def test_agreement_counts_every_line_once(tmp_path):
    files, _ = two_files(kit()[0], seed=1)
    written(tmp_path, files)
    assert agreement(tmp_path, files)["meaning_kept"] == {"items": 280, "same_answer": 100.0, "kappa": 1.0}
    line = files[2].index[files[2]["came_out"].str.contains("NXED")][0]
    edit(tmp_path / FILES[2], f"E{FIRST_ROW + line}", "no")
    changed = agreement(tmp_path, files)
    assert changed["meaning_kept"]["same_answer"] == pytest.approx(100 * 279 / 280) and changed["reads_normally"]["same_answer"] == 100.0


def test_a_missing_answer_and_a_changed_text_are_named(tmp_path):
    files, _ = two_files(kit()[0], seed=1)
    written(tmp_path, files)
    assert len(read_file(tmp_path / FILES[2], files[2])) == 280
    edit(tmp_path / FILES[2], f"E{FIRST_ROW + 6}", None)
    with pytest.raises(ValueError, match=r"Reader_2.*line 7"):
        read_file(tmp_path / FILES[2], files[2])
    edit(tmp_path / FILES[1], f"B{FIRST_ROW + 2}", "SOMETHING ELSE")
    with pytest.raises(ValueError, match=r"Reader_1.*line 3"):
        read_file(tmp_path / FILES[1], files[1])
