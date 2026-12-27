"""A language model that writes in pieces of words: which pieces can be typed, and what a local model server answers."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from authorship import word_pieces as wp
from authorship.grid import SYMBOLS
from authorship.message_cells import KINDS, STORED, stored_cells, texts_of, typed_answers
from authorship.speller_systems import selections

PIECES = {1: "\n", 2: "at", 3: " at", 4: " ", 5: "6", 6: "At", 7: " \n", 8: "c", 10: "<head>"}
TOKENS = {v: k for k, v in PIECES.items()}


def written(symbols):
    return "".join(SYMBOLS[i] for i in symbols)


@pytest.mark.parametrize("piece, text", [("at", "AT"), (" at", " AT"), (" ", " "), ("6", "6"), (" 6", " 6")])
def test_pieces_that_can_be_typed(piece, text):
    assert written(wp.grid_letters(piece)) == text


@pytest.mark.parametrize("piece", ["", " \n", "at\n", "\n", "  ", "At", "0", "10", "é", "a-b", "a" * 17])
def test_pieces_that_cannot_be_typed(piece):
    assert wp.grid_letters(piece) is None


def test_examples_are_in_no_text_of_the_study():
    examples = {line.upper() for line in wp.EXAMPLES}
    assert len(examples) == 12 and all(wp.grid_letters(word) is not None for line in wp.EXAMPLES for word in line.split())
    assert not examples & set(typed_answers())
    if STORED.exists():
        table = selections("swlda8")
        assert not examples & {t for kind in KINDS for t in texts_of(stored_cells(kind, (0, 1), table))}


class Server(BaseHTTPRequestHandler):
    """Answers like llama-server for a model with nine pieces; the likeliest piece depends on the last one."""

    asked, rough = [], 0.0  # rough: how far the answers to grouped questions are from those to single ones

    def log_message(self, *args):
        pass

    def answer(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.answer({"model_path": str(self.server.model)})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).asked.append((self.path, body))
        if self.path == "/tokenize":
            text = body["content"]
            pieces = [TOKENS["<head>"]] if text.startswith(wp.HEADING) else [TOKENS[p] for p in {"a\n": ["\n"], "\n": ["\n"], "at 6": ["at", " ", "6"]}[text]]
            return self.answer({"tokens": pieces})
        if self.path == "/detokenize":
            return self.answer({"content": "".join(PIECES[t] for t in body["tokens"])})
        if self.path == "/v1/chat/completions":
            return self.answer({"choices": [{"message": {"content": "HOW ARE YOU"}}]})
        answers = []
        for context in body["prompt"]:
            p = dict(zip((1, 2, 3, 4, 5, 6), np.roll([0.4, 0.3, 0.15, 0.1, 0.04, 0.01], context[-1])))
            forced = body.get("logit_bias")
            if forced:
                answers.append({"completion_probabilities": [{"id": forced[0][0], "logprob": float(np.log(p[forced[0][0]])), "top_logprobs": []}]})
                continue
            top = sorted(p.items(), key=lambda kv: -kv[1])[:body["n_probs"]]
            off = type(self).rough * (len(body["prompt"]) > 1)
            answers.append({"completion_probabilities": [{"top_logprobs": [{"id": t, "token": PIECES[t], "logprob": float(np.log(v)) + off} for t, v in top]}]})
        self.answer(answers if len(answers) > 1 else answers[0])


@pytest.fixture
def url(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    server.model, Server.asked, Server.rough = tmp_path / "small.gguf", [], 0.0
    server.model.write_bytes(b"weights")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_answers_come_back_in_bits_and_in_order(url):
    pieces = wp.ServedPieces(url, likeliest=4)
    contexts = [[2], [2, 4], []]
    found = pieces.ask(contexts)
    sent = Server.asked[-1][1]
    assert sent["prompt"] == [[10, 2], [10, 2, 4], [10]] and sent["n_probs"] == 4 and sent["temperature"] == 0
    for context, (tokens, bits) in zip(contexts, found):
        p = dict(zip((1, 2, 3, 4, 5, 6), np.roll([0.4, 0.3, 0.15, 0.1, 0.04, 0.01], ([10] + context)[-1])))
        order = sorted(p, key=lambda t: -p[t])[:4]
        assert tokens.tolist() == order
        np.testing.assert_allclose(bits, np.log2([p[t] for t in order]), atol=1e-12)
    assert pieces.line_end == 1 and pieces.ask([]) == []


def test_letters_of_a_piece_seen_or_not_seen_before(url):
    pieces = wp.ServedPieces(url)
    pieces.ask([[2]])
    asked = len(Server.asked)
    assert written(pieces.letters(3)) == " AT" and pieces.letters(1) is None and pieces.letters(6) is None
    assert len(Server.asked) == asked  # these pieces came with the answer
    assert written(pieces.letters(8)) == "C" and pieces.letters(7) is None  # these had to be looked up


def test_bits_of_a_text_are_those_of_its_pieces_and_line_end(url):
    pieces = wp.ServedPieces(url)
    contexts = [[], [2], [2, 4], [2, 4, 5]]
    wanted = sum(-dict(zip(*map(np.ndarray.tolist, answer)))[token] for answer, token in zip(pieces.ask(contexts), (2, 4, 5, 1)))
    assert pieces.bits("AT 6") == pytest.approx(wanted, abs=1e-12)
    assert wp.ServedPieces(url, likeliest=1).bits("AT 6") == pytest.approx(wanted, abs=1e-12)  # pieces that are not listed are asked for one by one


def test_without_examples_the_text_follows_a_line_break(url):
    pieces = wp.ServedPieces(url, examples=())
    pieces.ask([[2]])
    assert Server.asked[-1][1]["prompt"] == [[1, 2]]


def test_a_question_is_sent_once_and_the_oldest_answers_are_forgotten(url):
    pieces = wp.ServedPieces(url, remembered=2)
    first = pieces.ask([[2], [2], [3]])
    assert Server.asked[-1][1]["prompt"] == [[10, 2], [10, 3]] and pieces.questions == 2
    count = len(Server.asked)
    again = pieces.ask([[3], [2]])
    assert len(Server.asked) == count and (again[1][1] == first[0][1]).all() and (again[0][0] == first[2][0]).all()
    pieces.ask([[4]])
    pieces.ask([[2]])
    pieces.ask([[3]])
    assert pieces.questions == 4  # 4 was new, 3 had been forgotten, 2 was asked for last and is still there
    pieces.forget()
    pieces.ask([[3]])
    assert pieces.questions == 5


def test_a_server_whose_answers_depend_on_the_grouping_is_refused(url):
    pieces = wp.ServedPieces(url)
    pieces.must_be_exact()
    Server.rough = 1e-6  # rounding
    pieces.must_be_exact()
    Server.rough = 0.01
    with pytest.raises(ValueError, match="--no-repack -ub 8"):
        wp.ServedPieces(url).must_be_exact()


def test_asked_to_repair_a_text(url):
    assert wp.ServedPieces(url).repaired("HQW ARE YOU") == "HOW ARE YOU"
    path, body = Server.asked[-1]
    said = body["messages"]
    assert said[0] == {"role": "system", "content": wp.REPAIR} and said[-1] == {"role": "user", "content": "HQW ARE YOU"}
    assert [(a["content"], b["content"]) for a, b in zip(said[1:-1:2], said[2:-1:2])] == list(wp.PAIRS) and len(wp.PAIRS) == 6
    assert all(len(a) == len(b) for a, b in wp.PAIRS)
    assert body["temperature"] == 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert set(body["stop"]) == {"\n", " (", "→", "</think>", "Wait"}  # what follows the message when the model starts to reason about it


def test_another_model_file_is_refused(url):
    pieces = wp.ServedPieces(url)
    pieces.must_be(pieces.file)
    pieces.must_be(pieces.file[:12])
    with pytest.raises(ValueError, match="abc") as stop:
        pieces.must_be("abc")
    assert pieces.file[:12] in str(stop.value)


def test_no_server_gives_a_clear_message():
    with pytest.raises(LookupError, match="llama-server --model"):
        wp.ServedPieces("http://127.0.0.1:9")


def test_a_real_model_answers_in_order_and_adds_up():
    """Only with a server on port 11988, started as START says."""
    try:
        pieces = wp.ServedPieces("http://127.0.0.1:11988")
    except LookupError:
        pytest.skip("no language model is running")
    tokens = pieces._tokens("at 6")
    assert [written(pieces.letters(t)) for t in tokens] == ["AT", " ", "6"]
    contexts = [tokens[:i] for i in range(4)]
    together, alone = pieces.ask(contexts), [wp.ServedPieces(pieces.url).ask([c])[0] for c in contexts]
    total = 0.0
    for (a, x), (b, y), token in zip(together, alone, [*tokens, pieces.line_end]):
        assert (a == b).all() and (x == y).all()
        total -= y[b == token][0]
    assert pieces.bits("AT 6") == pytest.approx(total, abs=1e-9)
    assert wp.ServedPieces(pieces.url, likeliest=3).bits("AT 6") == pytest.approx(total, abs=1e-3)
    pieces.must_be_exact()
