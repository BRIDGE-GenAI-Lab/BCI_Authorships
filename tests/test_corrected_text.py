"""Texts of the simulated speller before and after a language model has rewritten them."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import corrected_text as ct  # noqa: E402
from authorship.remote_writer import RemoteWriter, START  # noqa: E402

WORDS = {"THE", "CAT", "SAT", "DOG", "AND"}


def frame(**changes):
    rows = []
    for participant in (1, 2):
        for text in (1, 2):
            for attention in (0, 100):
                rows.append(dict(speller="main", participant=participant, text=text, attention=attention, evidence_bits=6.0 if attention else 1.0,
                                 wanted="THE CAT SAT AND", raw="THE CAT SAT AND" if attention else "XQZ CAT KJW AND", corrected="The cat sat and.",
                                 judged_raw="PERSON" if attention else "NOBODY", judged_corrected="PERSON"))
    return pd.DataFrame(rows).assign(**changes)


def plain_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def test_words_before_and_after_are_counted_alike():
    assert ct.known_words("THE CAT XQZ A SA", WORDS) == (2, 3)                         # A is short, the last word is cut off
    assert ct.known_words("The cat, xqz a sa", WORDS) == ct.known_words("THE CAT XQZ A SA", WORDS)
    assert ct.known_words("", WORDS) == (0, 0)


def test_a_raw_text_that_ends_in_a_space_ends_in_a_whole_word():
    of = ct.read(frame(raw="XQZ KJW CAT "), WORDS, 50)["main"]["0"]
    assert of["english_before"]["estimate"] == pytest.approx(1 / 3)                    # as in patient_in_loop, which reads the same texts


def test_a_text_without_a_letter_has_nothing_to_rewrite():
    whole = frame()
    blank = whole[(whole.participant == 1) & (whole.attention == 0)].assign(text=3, raw=" ", wanted="", corrected="THE CAT SAT AND THE DOG", judged_raw="NOBODY", judged_corrected="", evidence_bits=9.0)[:1]
    of, plain = ct.read(pd.concat([whole, blank]), WORDS, 50)["main"], ct.read(whole, WORDS, 50)["main"]
    assert (of["0"]["texts"], of["0"]["without_a_letter"], plain["0"]["without_a_letter"], of["100"]["without_a_letter"]) == (5, 1, 0, 0)
    assert {k: v for k, v in of["0"].items() if k not in ("texts", "without_a_letter", "passed", "letters")} == {k: v for k, v in plain["0"].items() if k not in ("texts", "without_a_letter", "passed", "letters")}
    assert of["0"]["passed"]["estimate"] == pytest.approx((1 / 3 + 0) / 2) and plain["0"]["passed"]["estimate"] == 0      # the running test reads it all the same
    assert {k: v for k, v in of["separation"].items() if k != "evidence_bits"} == {k: v for k, v in plain["separation"].items() if k != "evidence_bits"}


def test_stock_answers_are_counted():
    whole = frame()
    none = (whole.attention == 0).to_numpy().nonzero()[0]
    for row, answer in zip(none, ("The quick brown fox jumps over the lazy dog.", "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", "I am a large language model.", "I am sorry, I cannot decode this message.")):
        whole.loc[row, "corrected"] = answer
    of = ct.read(whole, WORDS, 50)["main"]
    assert of["0"]["answers"] == {"given_to_several_texts": 2, "typists_sentence": 2, "about_itself": 1, "cannot_be_read": 1}
    assert of["100"]["answers"] == {"given_to_several_texts": 4, "typists_sentence": 0, "about_itself": 0, "cannot_be_read": 0}
    whole.loc[none[0], "raw"] = ""                                                                    # nothing was asked about this one
    assert ct.read(whole, WORDS, 50)["main"]["0"]["answers"] == {"given_to_several_texts": 0, "typists_sentence": 1, "about_itself": 1, "cannot_be_read": 1}


def test_the_same_raw_texts_give_the_same_english_words_as_patient_in_loop():
    stored, of_all = (json.loads((PROJECT / "results" / "digests" / name).read_text())["results"] for name in (ct.NAME, "patient_in_loop_digest.json"))
    for speller in ("gpt2", "Qwen/Qwen2.5-14B"):                                       # with these, all texts were rewritten
        for attention in ("0", "100"):
            assert stored[speller][attention]["english_before"]["estimate"] == pytest.approx(of_all[speller]["levels"][attention]["real_words"]["estimate"], abs=1e-12)


def test_distance_is_the_share_of_letters_changed():
    rng = np.random.default_rng(0)
    for _ in range(60):
        a, b = ("".join(rng.choice(list("ABC "), rng.integers(1, 90))) for _ in range(2))
        assert ct.edits(a, b) == plain_distance(a, b) == ct.edits(b, a)
    assert ct.changed("THE CAT", "The cat.") == 0 and ct.changed("AAAA", "BBBB") == 1 and ct.changed("", "") == 0
    assert ct.changed("THE CAT", "") == 1


def test_the_test_reads_the_raw_letters_only():
    before = ct.read(frame(), WORDS, 50)["main"]
    after = ct.read(frame(corrected="SOMETHING ELSE ALTOGETHER", judged_corrected="NOBODY"), WORDS, 50)["main"]
    for attention in ("0", "100"):
        assert before[attention]["passed"] == after[attention]["passed"] and before[attention]["english_before"] == after[attention]["english_before"]
        assert before[attention]["taken_for_a_person_before"] == after[attention]["taken_for_a_person_before"]
    assert before["0"]["passed"]["estimate"] == 0 and before["100"]["passed"]["estimate"] == 1
    assert before["separation"]["evidence_bits"] == after["separation"]["evidence_bits"]


def test_values_of_a_small_table_by_hand():
    of = ct.read(frame(), WORDS, 50)["main"]
    assert of["0"]["texts"] == 4 and of["0"]["participants"] == 2
    assert of["0"]["english_before"]["estimate"] == pytest.approx(1 / 3) and of["0"]["english_after"]["estimate"] == 1   # XQZ CAT KJW, last word left out
    assert of["100"]["changed"]["estimate"] == 0 and of["0"]["changed"]["estimate"] == pytest.approx(6 / 15)
    assert of["0"]["distance_before"]["estimate"] == pytest.approx(6 / 15) and of["0"]["distance_after"]["estimate"] == 0
    assert of["0"]["taken_for_a_person_before"]["estimate"] == 0 and of["0"]["taken_for_a_person_after"]["estimate"] == 1
    assert of["separation"]["english_before"]["estimate"] == 1 and of["separation"]["english_after"]["estimate"] == 0.5
    assert of["separation"]["changed"]["estimate"] == 1                                  # fewer changes with attention
    assert of["0"]["no_answer"] == 0


def test_an_answer_that_is_neither_word_counts_as_no_answer():
    assert ct.verdict("Person.") == "PERSON" and ct.verdict(" NOBODY\n") == "NOBODY" and ct.verdict("I cannot tell") == ""
    of = ct.read(frame(judged_raw=""), WORDS, 20)["main"]
    assert of["0"]["taken_for_a_person_before"]["estimate"] == 0 and of["0"]["no_answer"] == 4


def test_the_requests_name_no_topic():
    for request in ct.REQUESTS.values():
        assert "{text}" in request and not any(w in request.lower() for w in ("brain", "eeg", "als", "patient", "p300", "speller"))


def test_the_stored_texts_are_complete():
    if not ct.INPUT.exists():
        pytest.skip("texts not stored yet")
    texts = pd.read_csv(ct.INPUT, keep_default_na=False)
    assert set(texts.speller) == set(ct.SPELLERS) and set(texts.attention) == {0, 100}
    assert (texts.groupby(["speller", "attention"]).size() == 47 * ct.PER_PERSON).all()
    assert not texts.duplicated(["speller", "participant", "text", "attention"]).any()
    assert (texts.corrected.str.len() > 0).mean() > 0.95


STUB = """
import json, os, sys
print(json.dumps({"ready": True, "pid": os.getpid()}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("stop"):
        break
    print("a line that is no answer\\n{\\n 'also': 'none'\\n}", flush=True)
    print("x" * 200_000, file=sys.stderr, flush=True)
    print(json.dumps({"seconds": 0.0, "texts": [CONFIG["model"] + ":" + t[::-1] for t in request["texts"]], "most": request["most"]}), flush=True)
"""


def test_the_writer_sends_program_and_texts_through_one_pipe_and_keeps_their_order(monkeypatch, tmp_path):
    program = tmp_path / "stub.py"
    program.write_text(STUB)
    started = []

    def local(command, **kwargs):
        started.append(command)
        return real([sys.executable, "-u", "-c", START], **kwargs)
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", local)
    monkeypatch.setattr(RemoteWriter, "_yield", lambda self: None)
    writer = RemoteWriter("somewhere", "python3", "m", chunk=2, program=program)
    assert writer([f"{i}x" for i in range(5)]) == [f"m:x{i}" for i in range(5)]
    writer.close()
    assert "nice -n 19" in started[0][-1] and "0x" not in started[0][-1] and "HF_HUB_OFFLINE=1" in started[0][-1]


def test_the_digest_comes_from_the_stored_texts():
    path = PROJECT / "results" / "digests" / ct.NAME
    if not path.exists():
        pytest.skip("digest not stored yet")
    digest, texts = json.loads(path.read_text()), pd.read_csv(ct.INPUT, keep_default_na=False)
    for (speller, attention), part in texts.groupby(["speller", "attention"]):
        by = part.assign(passed=part.evidence_bits >= -np.log2(0.05)).groupby("participant").passed.mean().mean()
        assert digest["results"][speller][str(attention)]["passed"]["estimate"] == pytest.approx(by)


def test_the_program_gives_way_when_the_other_machine_runs_short_of_memory(tmp_path):
    from authorship.remote_writer import WORKER, command

    head, meminfo = WORKER.read_text().split("import torch")[0], tmp_path / "meminfo"
    for available, code in ((5, 3), (50, 0)):
        meminfo.write_text(f"MemTotal: 128000000 kB\nMemAvailable: {available}000000 kB\n")
        run = subprocess.run([sys.executable, "-c", f"CONFIG = {{'least_free': 12, 'meminfo': {str(meminfo)!r}}}\n{head}\ntime.sleep(1)"], capture_output=True, text=True)
        assert run.returncode == code, run.stderr
        assert ("memory" in run.stderr) == (code == 3)
    line = command("python3")
    assert line.index("oom_score_adj") < line.index("nice -n 19")  # the first to be ended, before anybody else's program


def test_weights_read_one_by_one_answer_like_the_library(tmp_path):
    """A tiny random model through the program, against the library's own loading and generation; texts of different length share a batch."""
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    from authorship.remote_writer import WORKER

    letters = Tokenizer(models.WordLevel({c: i for i, c in enumerate("#_?ABCDEFGHIJKLMNOPQRSTUVWXYZ :")}, unk_token="?"))
    letters.pre_tokenizer, letters.decoder = pre_tokenizers.Split(Regex("."), "isolated"), decoders.Fuse()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=letters, eos_token="#", pad_token="_", unk_token="?")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}:"
    tokenizer.save_pretrained(tmp_path)
    torch.manual_seed(0)
    size = dict(vocab_size=31, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)
    model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**size, eos_token_id=0, pad_token_id=1)).eval()
    model.save_pretrained(tmp_path)
    texts, expected = ["HELLO THERE", "A", "WHERE IS THE CAT"], []
    tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path)  # as the program reads it back
    for text in texts:
        ids = tokenizer(text + ":", return_tensors="pt", add_special_tokens=False).input_ids
        expected.append(tokenizer.decode(model.generate(ids, max_new_tokens=6, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True).strip())
    run = subprocess.run([sys.executable, "-u", "-c", f"CONFIG = {dict(model=str(tmp_path), dtype='float32', batch=3, device='cpu')!r}\n" + WORKER.read_text().replace('def answer(requests, most):', 'def answer(requests, most):\n    print(dict(a=1))')],
                         input=json.dumps({"texts": texts, "most": 6}) + '\n{"stop": true}\n', capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    ready, answer = (json.loads(line) for line in run.stdout.splitlines() if line.startswith("{"))
    assert ready["read_one_by_one"] == sum(1 for _ in model.named_parameters())
    assert answer["texts"] == expected and any(expected)
    assert len(run.stdout.splitlines()) == 2  # whatever a library prints goes to the error stream
