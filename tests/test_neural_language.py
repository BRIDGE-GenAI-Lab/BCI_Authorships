"""The pipe to a language model on another machine and the store of its answers, without another machine."""
import base64
import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import authorship.neural_language as nl
import authorship.remote_scorer as rs
from authorship.grid import SYMBOLS


def row_of(text):
    row = np.ones(len(SYMBOLS), np.float32)
    row[len(text) % len(SYMBOLS)] += 9
    return row / row.sum()


class FakeScorer:
    made = []

    def __init__(self, host, python, model):
        self.asked, self.texts = 0, []
        FakeScorer.made.append(self)

    def __call__(self, texts):
        self.asked += len(texts)
        self.texts.extend(texts)
        return np.array([row_of(t) for t in texts])

    def close(self):
        pass


@pytest.fixture
def language(monkeypatch, tmp_path):
    FakeScorer.made = []
    monkeypatch.setattr(nl, "RemoteScorer", FakeScorer)
    monkeypatch.setattr(nl, "stored_priors", lambda models: ({m: np.ones((1, len(SYMBOLS))) / len(SYMBOLS) for m in models}, {}))
    return lambda host="somewhere": nl.NeuralLanguage(["maker/model"], host, folder=tmp_path)


def test_no_text_is_asked_twice_and_answers_survive(language, tmp_path):
    run = language()
    contexts = run.contexts("maker/model")
    texts = ["", "A", "AB", "AB "]
    contexts.add(texts, run._ask("maker/model", texts))
    run.close()
    assert (tmp_path / "maker_model.npz").exists() and not list(tmp_path.glob("*.part.npz"))
    again = language(host=None)  # no machine is needed once the answers are stored
    kept_texts, rows = again.contexts("maker/model").scored()
    assert sorted(kept_texts) == sorted(texts)
    for text, row in zip(kept_texts, rows):
        assert row == pytest.approx(row_of(text), abs=1e-6)
    with pytest.raises(LookupError):
        again._ask("maker/model", ["NEW"])


def test_answers_are_saved_when_the_other_machine_is_needed_by_somebody(language, tmp_path):
    run = language()
    contexts = run.contexts("maker/model")
    contexts.add(["A"], run._ask("maker/model", ["A"]))

    def busy(texts):
        raise rs.GpuInUse("another program")

    scorer = run._scorers["maker/model"]
    run._scorers["maker/model"] = type("Busy", (), {"asked": scorer.asked, "__call__": lambda self, t: busy(t), "close": lambda self: None})()
    with pytest.raises(rs.GpuInUse):
        run._ask("maker/model", ["B"])
    assert (tmp_path / "maker_model.npz").exists()


PROGRAM = textwrap.dedent("""
    import sys, json, base64, struct
    config = json.loads(base64.b64decode(sys.stdin.readline())); sys.stdin.readline()
    print(json.dumps({"pid": 7}), flush=True)
    for line in sys.stdin:
        r = json.loads(line)
        if r.get("stop"): break
        n = len(config["symbols"])
        rows = b"".join(struct.pack("<%df" % n, *[float(len(t))] * n) for t in r["texts"])
        print("a line of chatter", flush=True)
        print(json.dumps({"seconds": 0.0, "rows": base64.b64encode(rows).decode()}), flush=True)
""")


def scorer(monkeypatch, tmp_path, listing):
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    real = subprocess.Popen
    monkeypatch.setattr(rs.subprocess, "Popen", lambda command, **kw: real([sys.executable, "-u", str(program)], **kw))
    monkeypatch.setattr(rs.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, stdout=listing[0], stderr=""))
    return rs.RemoteScorer("somewhere", "python3", "maker/model", chunk=2)


def test_texts_go_out_in_parts_and_come_back_in_order(monkeypatch, tmp_path):
    s = scorer(monkeypatch, tmp_path, ["12, /usr/lib/xorg/Xorg\n"])
    rows = s(["", "A", "ABCD", "AB", "ABC"])
    assert rows.shape == (5, len(SYMBOLS)) and rows[:, 0].tolist() == [0, 1, 4, 2, 3] and s.asked == 5 and s.pid == 7
    s.close()
    assert s.process.poll() == 0


def test_stops_when_another_program_computes(monkeypatch, tmp_path):
    listing = ["7, python\n"]
    s = scorer(monkeypatch, tmp_path, ["12, /usr/lib/xorg/Xorg\n"])
    monkeypatch.setattr(rs.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, stdout=listing[0], stderr=""))
    s.checked = 0.0
    assert len(s(["A"])) == 1  # its own process does not count
    listing[0], s.checked = "7, python\n99, python\n", 0.0
    with pytest.raises(rs.GpuInUse):
        s(["A"])
    assert s.process.poll() is not None


def test_the_program_sent_away_is_valid_and_writes_no_file():
    source = rs.WORKER.read_text()
    compile(source, "worker", "exec")
    assert "open(" not in source and "save" not in source and "to_csv" not in source
    assert json.loads(base64.b64decode(base64.b64encode(json.dumps({"a": 1}).encode()))) == {"a": 1}
