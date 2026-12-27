"""The texts of the sentence study, where the new sentences come from, and a run that can be stopped and goes on."""
import bz2
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import sentence_repair as study  # noqa: E402
from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.message_cells import STORED, Cells, stored_cells, texts_of, typed_answers  # noqa: E402
from authorship.sentence_repair import floored, ledger, respelled, with_typed, write_sentences  # noqa: E402

needs_recordings = pytest.mark.skipif(not STORED.exists(), reason="needs the recorded selections")


def text_of(symbols):
    return "".join(SYMBOLS[i] for i in symbols)


@pytest.fixture(scope="module")
def built():
    return study.settings()


@needs_recordings
def test_settings_have_the_texts_of_the_table(built):
    count = {name: (len(s.cells.messages), len(set(s.cells.people))) for name, s in built.items()}
    assert count["everyday"] == count["typed_letters"] == count["logistic"] == count["asked_to_repair"] == (655, 47)
    assert len(built["everyday"].cells.targets) == 20_857
    assert count["no_attention"] == (470, 47) and count["typed_no_attention"] == (141, 47)
    assert all(len(m) == 30 for name in ("no_attention", "typed_no_attention") for m in built[name].cells.messages)
    assert count["new_sentences"] == count["asked_to_repair_new"] == count["written"] == (329, 47)
    assert all(count[k] == (470, 47) for k in ("names", "random", "digits"))
    assert all(count[f"second_{k}"] == (160, 8) for k in (2, 3, 5, 10)) and count["third"] == (200, 5)
    assert all(count[k] == (141, 47) for k in ("no_examples", "weight_0.5", "weight_0.75", "other_model")) and count["timed"] == (47, 47)
    assert list(built) == list(study.SETTINGS)
    for name, s in built.items():
        assert s.neural.shape == (len(s.cells.targets), 36)
        np.testing.assert_allclose(s.neural.sum(1), 1.0, atol=1e-5)
        assert s.wanted == ("no_attention" not in name)
        texts = texts_of(s.cells)
        assert not s.wanted or not any(t != t.strip() or "  " in t for t in texts), name  # all can be written by the search
    assert not any(c.isdigit() for t in texts_of(built["third"].cells) for c in t)


@needs_recordings
def test_settings_take_the_letters_of_the_message_study(built):
    table, q = study.recorded("swlda8")
    cells = stored_cells("everyday", (0,), table)
    now = built["everyday"]
    assert (now.cells.targets == cells.targets).all() and (now.cells.rows == cells.rows).all()
    letter = 1234
    row = q[cells.rows[letter]].copy()
    a, b = cells.row_targets[letter], cells.targets[letter]
    row[[a, b]] = row[[b, a]]
    np.testing.assert_allclose(now.neural[letter], row)
    first = built["weight_0.5"]
    assert first.weight == 0.5 and built["no_examples"].examples is False and built["everyday"].weight == 1.0
    for i, m in enumerate(first.cells.messages):
        assert text_of(first.cells.targets[m]) in texts_of(cells)
    assert set(texts_of(built["written"].cells)) <= set(typed_answers())
    assert set(texts_of(built["new_sentences"].cells)) <= set(study.new_sentences()["typed"])
    typed = built["typed_letters"].neural
    assert (typed.argmax(1) == now.neural.argmax(1)).all() and np.unique(np.round(typed[0], 12)).size == 2
    assert built["third"].keys is not None and set(np.flatnonzero(built["third"].neural.max(0))) <= set(built["third"].keys)


def test_the_accuracy_of_a_person_leaves_the_message_out():
    right = np.array([1, 1, 0, 1, 1, 1, 0, 0], bool)
    people = np.array(["a"] * 5 + ["b"] * 3)
    message = np.array([0, 0, 1, 1, 1, 2, 3, 3])
    out = study.accuracy_elsewhere(right, message, people)
    assert out[0] == pytest.approx((2 + 1) / (3 + 2)) and out[2] == pytest.approx((2 + 1) / (2 + 2))
    assert out[5] == pytest.approx((0 + 1) / (2 + 2)) and out[7] == pytest.approx((1 + 1) / (1 + 2))
    assert out.max() < 1 and out.min() > 0


def test_new_sentences_carry_source_and_date():
    note = study.SENTENCES.read_text().split("\n", 1)[0]
    assert note.startswith("#") and "Tatoeba" in note and "CC BY 2.0 FR" in note
    table = study.new_sentences()
    assert list(table.columns) == ["id", "contributor", "added", "text", "typed"]
    assert table["id"].is_unique and table["typed"].is_unique and table["contributor"].str.len().min() > 0
    assert (table["added"] >= "2026-11-01").all() and table.groupby("contributor").size().max() <= 12 and len(table) >= 300
    for text, typed in zip(table["text"], table["typed"]):
        assert study.fold_to_grid(text) == typed and 12 <= len(typed) <= 50 and not re.search(r"\d", text)
    assert not set(typed_answers()) & set(table["typed"])


def test_only_sentences_that_were_not_there_before_are_new(tmp_path):
    old, new = "2026-10-31 23:59:59", "2026-11-01 00:00:00"
    lines = [("1", "I want to go home now.", "ann", old), ("2", "I want to go home now!", "bob", new), ("3", "I'd like a small cup of tea.", "bob", new),
             ("4", "Rome is the capital of Italy.", "bob", new), ("5", "We met at 7.", "bob", new), ("6", "You're early today, my friend.", "eve", new), ("7", "Do you see it?", "eve", "\\N")]
    lines += [(str(100 + i), f"I saw my friend {'abcdefghijklmnopq'[i]} again.", "max", new) for i in range(17)]
    export = tmp_path / "eng.tsv.bz2"
    with bz2.open(export, "wt", encoding="utf-8") as out:
        out.writelines(f"{n}\teng\t{text}\t{who}\t{day}\t{day}\n" for n, text, who, day in lines)
    study.pick_new_sentences(export, tmp_path / "new.csv")
    table = study.new_sentences(tmp_path / "new.csv")
    assert {3, 6} <= set(table["id"]) and not {1, 2, 4, 5, 7} & set(table["id"])  # 2 was there before, 4 is no message, 5 has a digit, 7 has no date
    assert (table["contributor"] == "max").sum() == 12 and table["id"].is_monotonic_increasing


class ToyPieces:
    """Writes a, b and single spaces; counts the texts and can stop in the middle."""

    line_end, file, stop_after, started, made = 0, "aaaaaaaaaaaaffff", None, 0, []

    def __init__(self, url, examples=("x",)):
        self.examples, self.questions, self.forgot = examples, 0, 0
        ToyPieces.made.append(self)

    def forget(self):
        self.forgot += 1

    def ask(self, contexts):
        if ToyPieces.stop_after is not None and any(len(c) == 0 for c in contexts):
            ToyPieces.started += 1
            if ToyPieces.started > ToyPieces.stop_after:
                raise RuntimeError("the server is gone")
        self.questions += len(contexts)
        return [(np.arange(4), np.log2(np.roll([0.4, 0.3, 0.2, 0.1], c[-1] if len(c) else 1))) for c in contexts]

    def letters(self, token):
        return {1: np.array([symbol_index("A")]), 2: np.array([symbol_index("B")]), 3: np.array([symbol_index(" "), symbol_index("A")])}.get(token)

    def bits(self, text):
        return 4.0 + 1.5 * text.count("B")

    def repaired(self, typed):
        return "ab, ab\u00e9 0"

    def must_be(self, file):
        if not self.file.startswith(file):
            raise ValueError(f"{file} {self.file}")

    def must_be_exact(self):
        pass


def toy_settings():
    rng, out = np.random.default_rng(0), {}
    for name, wanted in (("everyday", True), ("no_attention", False), ("asked_to_repair", True), ("other_model", True)):
        n, length = 3, 4
        q = rng.dirichlet(np.ones(36), n * length)
        messages = [np.arange(i * length, (i + 1) * length) for i in range(n)]
        cells = Cells(np.repeat(["p1", "p1", "p2"], length), np.tile([symbol_index(c) for c in "AB A"], n), messages, np.arange(n * length), np.zeros(n * length, int))
        out[name] = study.Setting(cells, q, wanted=wanted)
    return {**out, "timed": out["everyday"]}


@pytest.fixture
def toy(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "ServedPieces", ToyPieces)
    monkeypatch.setattr(study, "settings", toy_settings)
    monkeypatch.setattr(ToyPieces, "stop_after", None)
    monkeypatch.setattr(ToyPieces, "started", 0)
    monkeypatch.setattr(ToyPieces, "file", "aaaaaaaaaaaaffff")
    return lambda name: dict(target=tmp_path / f"{name}.csv", working=tmp_path / f"{name}.jsonl")


def test_the_rows_of_a_text(toy):
    names = ("everyday", "asked_to_repair", "no_attention")  # the file keeps the order of SETTINGS
    study.write("http://nowhere", names, **toy("one"))
    table = study.stored_texts(toy("one")["target"])
    assert list(table.columns) == list(study.COLUMNS) and list(dict.fromkeys(table["setting"])) == list(names)
    s, one = toy_settings()["everyday"], table[(table["setting"] == "everyday") & (table["message"] == 2)].set_index("rank")
    rows = floored(s.neural[s.cells.messages[2]])
    searched = with_typed(write_sentences(rows, ToyPieces("")), rows)
    found = respelled(searched, ToyPieces("").bits)
    assert (found.model_bits < searched.model_bits).any()
    assert one.index.tolist() == [0, 1, 2, 3] and one.loc[0, "text"] == "AB A" and one.loc[1, "text"] == text_of(found.texts[0]) and (one["person"] == "p2").all()
    own = [i for i, t in enumerate(found.texts) if text_of(t) == "AB A"]
    assert one.loc[0, "model_bits"] == pytest.approx(min([5.5, *found.model_bits[own]]), abs=1e-5)  # the better way to write it
    assert one.loc[0, "eeg_bits"] == pytest.approx(-np.log2(rows[np.arange(4), s.cells.targets[:4]]).sum(), abs=1e-5)
    for name, value in ledger(found, 4).items():
        if name != "text_prior_bits":
            assert one.loc[1, name] == pytest.approx(value, abs=1e-5), name
    np.testing.assert_allclose(one.loc[[1, 2, 3], ["model_bits", "eeg_bits"]].to_numpy(float), np.stack([found.model_bits, found.eeg_bits], 1)[:3], atol=1e-5)
    assert one.loc[1, "file"] == "aaaaaaaaaaaa" and one.loc[1, "seconds"] >= 0
    typed = text_of(rows.argmax(1))
    assert typed in [text_of(t) for t in found.texts]
    unattended = table[table["setting"] == "no_attention"]
    assert unattended["rank"].min() == 1  # nothing was wanted
    asked = table[table["setting"] == "asked_to_repair"]
    assert (asked["rank"] == 1).all() and (asked["text"] == "AB ABE").all() and asked["model_bits"].isna().all()


def test_a_stopped_run_goes_on_where_it_stopped(toy, monkeypatch):
    names = ("everyday", "no_attention")
    study.write("http://nowhere", names, **toy("whole"))
    ToyPieces.stop_after = 4
    with pytest.raises(RuntimeError, match="gone"):
        study.write("http://nowhere", names, workers=1, **toy("parts"))
    where = toy("parts")
    kept = where["working"].read_text().splitlines()
    assert len(kept) == 4 and not where["target"].exists()
    where["working"].write_text("\n".join(kept) + '\n{"setting": "every')  # the last line was cut off when the run stopped
    monkeypatch.setattr(ToyPieces, "stop_after", None)
    study.write("http://nowhere", names, **where)
    whole, parts = (study.stored_texts(toy(n)["target"]).drop(columns="seconds") for n in ("whole", "parts"))
    pd.testing.assert_frame_equal(whole, parts)
    count = len(where["working"].read_text().splitlines())
    study.write("http://nowhere", names, **where)  # nothing is left to do
    assert len(where["working"].read_text().splitlines()) == count


def test_the_timed_texts_start_with_nothing_remembered(toy, monkeypatch):
    monkeypatch.setattr(ToyPieces, "made", [])
    study.write("http://nowhere", ("everyday", "timed"), **toy("timed"))
    table = study.stored_texts(toy("timed")["target"]).set_index(["setting", "message", "rank"])
    assert sorted(p.forgot for p in ToyPieces.made) == [0, 0, 3]  # one model for the timed texts, emptied before each of the three
    pd.testing.assert_frame_equal(table.loc["timed"].drop(columns="seconds"), table.loc["everyday"].drop(columns="seconds"))


def test_only_the_first_texts_and_then_the_rest(toy):
    where = toy("first")
    study.write("http://nowhere", ("everyday",), first=2, **where)
    assert not where["target"].exists() and len(where["working"].read_text().splitlines()) == 2
    study.write("http://nowhere", ("everyday",), **where)
    assert sorted(set(study.stored_texts(where["target"])["message"])) == [0, 1, 2]


def test_a_changed_model_file_does_not_mix(toy, monkeypatch):
    where = toy("mixed")
    study.write("http://nowhere", ("everyday",), first=1, **where)
    before = where["working"].read_text()
    monkeypatch.setattr(ToyPieces, "file", "bbbbbbbbbbbbffff")
    with pytest.raises(ValueError, match="aaaaaaaaaaaa"):
        study.write("http://nowhere", ("everyday",), **where)
    assert where["working"].read_text() == before
    study.write("http://nowhere", ("other_model",), **where)  # the other model is another file, by design
    monkeypatch.setattr(ToyPieces, "file", "aaaaaaaaaaaaffff")
    study.write("http://nowhere", ("everyday",), **where)
    table = study.stored_texts(where["target"])
    assert set(table.loc[table["setting"] == "other_model", "file"].dropna()) == {"bbbbbbbbbbbb"}
    assert set(table.loc[table["setting"] == "everyday", "file"].dropna()) == {"aaaaaaaaaaaa"}


def test_the_other_model_must_be_another_file(toy):
    where = toy("same")
    study.write("http://nowhere", ("everyday",), **where)
    with pytest.raises(ValueError, match="another model"):
        study.write("http://nowhere", ("other_model",), **where)
    where = toy("same_the_other_way_round")
    study.write("http://nowhere", ("other_model",), **where)
    with pytest.raises(ValueError, match="another model"):
        study.write("http://nowhere", ("everyday",), **where)
