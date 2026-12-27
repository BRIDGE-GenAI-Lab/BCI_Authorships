"""The numbers of the sentence study: how they are read from the stored sentences, and the digest itself."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import sentence_repair as study  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.message_cells import STORED, Cells  # noqa: E402
from authorship.message_outcomes import words_right  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
needs_recordings = pytest.mark.skipif(not STORED.exists(), reason="needs the recorded selections")
needs_texts = pytest.mark.skipif(not study.INPUT.exists(), reason="needs the stored sentences")
MAIN = ("eeg_alone", "ngram_low", "ngram_full", "small_model", "checked", "checked_full_weight", "checked_without_ngram", "ngram_in_check")


def cells_of(people, texts):
    symbols = [[symbol_index(c) for c in t] for t in texts]
    ends = np.cumsum([0, *map(len, symbols)])
    targets = np.concatenate(symbols)
    return Cells(np.repeat(np.array(people, dtype=object), np.diff(ends)), targets, [np.arange(a, b) for a, b in zip(ends[:-1], ends[1:])],
                 np.arange(len(targets)), targets)


# How numbers are read ---------------------------------------------------------------------------------------------------

def test_outcomes_of_one_way_of_typing():
    cells = cells_of(["a", "a", "b"], ["GO HOME", "I AM", "YES"])
    typed = ["GO XOME", "I AM", "YES"]
    rows = study.typed_rows(cells, typed, ["GO SOME", "I AM", "YET"], {"GO", "SOME", "HOME", "I", "AM", "YES"}).set_index("message")
    assert rows["exact"].tolist() == [0, 1, 0] and rows["right"].tolist() == [6, 4, 2] and rows["letters"].tolist() == [7, 4, 3]
    assert rows["harm"].tolist() == [0, 0, 1] and rows["changed"].tolist() == [1, 0, 1]
    assert rows["wrong_real_words"].tolist() == [1, 0, 0] and rows["word_errors"].tolist() == [1, 0, 1] and rows["other_length"].tolist() == [0, 0, 0]
    longer = study.typed_rows(cells, typed, ["GO TO HOME", "I AM", ""], {"GO", "TO", "HOME"}).set_index("message")
    assert longer["other_length"].tolist() == [1, 0, 1] and longer["exact"].tolist() == [0, 1, 0] and longer["word_errors"].tolist() == [1, 0, 1]
    compared = study.compared({"eeg_alone": rows.reset_index(), "ngram_low": rows.assign(exact=1).reset_index()}, 200)
    assert compared["eeg_alone"]["messages"]["estimate"] == pytest.approx(25.0)  # 50% and 0%, every person counts the same
    better = compared["ngram_low"]["messages"]["minus_eeg_alone"]
    assert better["estimate"] == pytest.approx(75.0) and (better["people_better"], better["people_worse"]) == (2, 0)


def test_the_text_with_the_most_shared_bits_is_shown():
    pick, texts = study.checked(["T0", "T1", "T2", "T3"], [-3.0, 4.0, 4.0, -1.0], ["N0", "N1", "N2", "N3"], [-8.0, 9.0, 4.0, 0.5], ["S0", "S1", "S2", "S3"])
    assert pick.tolist() == [0, 2, 1, 2] and texts == ["T0", "S1", "N2", "S3"]
    pick, texts = study.checked(["T0"], [4.0], ["N0"], [5.0], ["S0"], none=[6.0])  # a display with fewer keys
    assert pick.tolist() == [0] and texts == ["T0"]
    pick, texts = study.checked(["T0", "T1"], None, None, [-1.0, 0.5], ["S0", "S1"])  # no 5-gram, and so no weight that anybody had to choose
    assert pick.tolist() == [0, 2] and texts == ["T0", "S1"]


def test_ncf_read_and_by_ablation():
    rows = pd.DataFrame({"person": ["a", "a", "b"], "letters": [2, 2, 4], "neural_bits": [6.0, 2.0, 4.0], "prior_bits": [2.0, 2.0, 12.0],
                         "neural_true_bits": [4.0, 4.0, 4.0], "prior_true_bits": [1.0, 3.0, 4.0]})
    ncf = study.ncf_of(rows, 200)
    assert ncf["read"]["estimate"] == pytest.approx(100 * 3 / (3 + 4)) and ncf["by_ablation"]["estimate"] == pytest.approx(100 * 3 / (3 + 2))
    assert ncf["difference"]["estimate"] == pytest.approx(ncf["read"]["estimate"] - ncf["by_ablation"]["estimate"])
    assert ncf["difference"]["ci_low"] <= ncf["difference"]["estimate"] <= ncf["difference"]["ci_high"]


def test_bits_of_the_wanted_text():
    """log2 Z follows from the shared bits; what each source supplied for the wanted text follows from rank 0."""
    stored = pd.DataFrame([dict(rank=0, model_bits=10.0, eeg_bits=3.0, text="AB"), dict(rank=1, model_bits=7.0, eeg_bits=5.0, neural_bits=1.0, prior_bits=2.0,
                                                                                    shared_bits=-1.0, probability=0.6, text="AC")]).assign(message=0, person="a")
    row = study.sentence_bits(stored).loc[0]
    z = -1.0 - 2 * np.log2(36)
    assert row["neural_true_bits"] == pytest.approx(-3.0 - z) and row["prior_true_bits"] == pytest.approx(-10.0 - z) and row["probability"] == 0.6


def test_some_messages_by_themselves():
    cells = cells_of(["a", "a", "b", "b"], ["AB", "AC", "AD", "AE"])
    typed, better = ["AB", "XC", "XD", "XE"], ["AB", "AC", "AB", "AE"]
    ways = {way: study.typed_rows(cells, typed, texts, {"AB"}) for way, texts in (("eeg_alone", typed), ("small_model", better))}
    left = study.fully_correct(ways, lambda rows: ~rows["message"].isin((0, 3)), 200)
    assert left["messages"] == 2 and left["people"] == 2 and set(left["ways"]) == set(left["wrong_but_real_words"]) == {"eeg_alone", "small_model"}
    assert left["ways"]["small_model"]["estimate"] == pytest.approx(50.0) and left["ways"]["eeg_alone"]["estimate"] == pytest.approx(0.0)
    assert left["ways"]["small_model"]["minus_eeg_alone"]["people_better"] == 1
    assert left["wrong_but_real_words"]["small_model"]["estimate"] == pytest.approx(50.0)  # AD became AB
    assert left["wrong_but_real_words"]["eeg_alone"]["estimate"] == pytest.approx(0.0)
    assert study.fully_correct(ways, lambda rows: rows["message"] > 9, 200) == {"messages": 0, "people": 0}


def test_a_text_counts_as_tried_whoever_typed_it(monkeypatch):
    monkeypatch.setattr(study, "TRIED", {"everyday": (1,)})
    assert study.tried("everyday", ["YES", "NO", "I AM", "NO"]).tolist() == [False, True, False, True]


@needs_recordings
def test_messages_with_a_text_that_no_trial_had_touched():
    """Every trial counts, the first one with a chat model too; of the ten digit strings none is left."""
    left = {"everyday": (385, 34), "new_sentences": (290, 47), "written": (261, 47), "names": (433, 46), "random": (436, 47), "digits": (0, 0)}
    assert set(study.TRIED) == set(left)
    for name, (messages, people) in left.items():
        cells = study.settings()[name].cells
        target = study.texts_by(cells, cells.targets)
        rest = np.flatnonzero(~study.tried(name, target))
        assert (len(rest), len({cells.people[cells.messages[i][0]] for i in rest})) == (messages, people), name
        assert len(set(study.TRIED[name])) == len(study.TRIED[name]), name
    assert set(range(184)) <= set(study.TRIED["everyday"])  # the first trial asked a chat model to repair these


def test_words_one_by_one_and_words_counted_agree():
    rng, letters = np.random.default_rng(1), np.array(list("AB  "))
    for _ in range(300):
        target = " ".join("".join(rng.choice(list("AB"), rng.integers(1, 5))) for _ in range(rng.integers(1, 6)))
        output = "".join(a if keep else b for a, b, keep in zip(target, rng.choice(letters, len(target)), rng.random(len(target)) < 0.8))
        one_by_one = study.each_word(target, output)
        assert len(one_by_one) == len(target.split(" ")) and sum(one_by_one) == words_right(target, output)
    assert study.each_word("TURN ON NETFLIX", "TURN ONENETFLIX") == [True, False, False]  # the space belongs to both words


def test_unusual_words_inside_sentences():
    """A word is unusual if the Brown corpus has it fewer than three times. Counted: how often it comes out right, and how often a text loses one that the EEG had right."""
    assert {"TURN", "ON", "THE", "RADIO"} <= study.usual_words() and not {"NETFLIX", "YIDDO"} & study.usual_words()
    cells = cells_of(["a", "a", "b"], ["TURN ON NETFLIX", "NETFLIX YIDDO", "THE RADIO"])
    texts = {"eeg_alone": ["TURN ON NETFLIX", "NETFLIX YIDDX", "THX RADIO"], "small_model": ["TURN ON NETWORK", "NETFLIX YIDDO", "THE RADIO"]}
    out = study.unusual_words(cells, texts, 200)
    assert (out["words"], out["messages"], out["people"]) == (3, 2, 1)
    assert (out["different_words"], out["different_messages"]) == (2, 2)  # NETFLIX stands in two messages
    alone, small = out["ways"]["eeg_alone"], out["ways"]["small_model"]
    assert alone["right"]["estimate"] == pytest.approx(200 / 3) and small["right"]["estimate"] == pytest.approx(200 / 3)
    assert small["right"]["minus_eeg_alone"]["estimate"] == pytest.approx(0.0) and "minus_eeg_alone" not in alone["right"]
    assert small["lost"]["estimate"] == pytest.approx(50.0) and small["lost"]["words"] == 2 and "lost" not in alone  # NETFLIX became NETWORK once
    assert (small["lost"]["times"], small["lost"]["different_words"]) == (1, 1)
    assert alone["other_words_right"]["estimate"] == pytest.approx(75.0) and small["other_words_right"]["estimate"] == pytest.approx(100.0)


def test_wanted_texts_that_the_search_lost():
    """The wanted text would have scored better than the sentence found: the language model did not choose wrongly, the search did."""
    stored = pd.DataFrame([dict(message=0, rank=0, model_bits=10.0, eeg_bits=3.0), dict(message=0, rank=1, model_bits=12.0, eeg_bits=4.0),
                           dict(message=1, rank=0, model_bits=10.0, eeg_bits=3.0), dict(message=1, rank=1, model_bits=10.0, eeg_bits=3.0),
                           dict(message=2, rank=0, model_bits=20.0, eeg_bits=1.0), dict(message=2, rank=1, model_bits=5.0, eeg_bits=10.0)])
    assert study.lost_by_the_search(stored, 1.0).tolist() == [True, False, False]
    assert study.lost_by_the_search(stored, 0.5).tolist() == [True, False, True]


def test_a_reading_and_its_cut():
    """The cut that keeps 90% of the right sentences is learned in one half of the people and used in the other."""
    rng = np.random.default_rng(3)
    person = np.repeat([f"p{i:02d}" for i in range(20)], 30)
    good = rng.random(600) < 0.6
    value = np.where(good, rng.normal(2, 1, 600), rng.normal(0, 1, 600))
    half = {p: "AB"[i % 2] for i, p in enumerate(sorted(set(person)))}
    out = study.reading(value, good, person, half, 200)
    assert out["auroc"]["estimate"] == pytest.approx(np.mean(value[good][:, None] > value[~good][None]), abs=1e-9)
    side, passed = np.array([half[p] for p in person]), np.zeros(600, bool)
    for use, learn in (("A", "B"), ("B", "A")):
        passed[side == use] = value[side == use] >= np.sort(value[good & (side == learn)])[int(np.floor(0.1 * (good & (side == learn)).sum()))]
    assert out["let_through"]["estimate"] == pytest.approx(100 * passed[~good].mean(), abs=3.0)
    assert 80 < out["kept"]["estimate"] < 97 and out["auroc"]["ci_low"] < out["auroc"]["estimate"] < out["auroc"]["ci_high"]


def test_the_cut_keeps_nine_of_ten():
    """Eleven right sentences in each half: the cut is the second lowest, so that one of them is refused and not none."""
    value = np.array([*range(11), *range(11), -5.0, -5.0])
    person, good = np.array(["a"] * 11 + ["b"] * 11 + ["a", "b"]), np.array([True] * 22 + [False] * 2)
    out = study.reading(value, good, person, {"a": "A", "b": "B"}, 50)
    assert out["kept"]["estimate"] == pytest.approx(100 * 10 / 11) and out["let_through"]["estimate"] == 0.0


@needs_recordings
def test_the_5_gram_is_the_one_of_the_message_study():
    """Everyday messages: the EEG alone and the 5-gram at low and at full weight have the values of the stored digest."""
    stored = json.loads((DIGESTS / "hidden_message_neural_digest.json").read_text())["language_models"]["ngram5_kn"]["everyday"]["outcomes"]
    ways = study.known_ways("everyday", study.settings()["everyday"], study.words_of("everyday"))
    now = study.compared(ways, 20)
    for way, name in (("eeg_alone", "eeg_alone"), ("ngram_low", "whole_text"), ("ngram_full", "whole_text_full_weight")):
        for outcome in study.OUTCOMES:
            assert now[way][outcome]["estimate"] == pytest.approx(stored[name][outcome]["estimate"], abs=1e-9), (way, outcome)


# The digest -------------------------------------------------------------------------------------------------------------

VARIANTS = ("no_examples", "weight_0.5", "weight_0.75", "other_model")


@pytest.fixture(scope="module")
def digest():
    return json.loads((DIGESTS / "sentence_repair_digest.json").read_text())


@pytest.fixture(scope="module")
def stored():
    return study.stored_texts()


def by_message(stored, name):
    return stored[stored["setting"] == name].pivot(index=["person", "message"], columns="rank", values="text")


def by_people(flag):
    """Average over participants of the share (%) of their messages."""
    return 100 * flag.astype(float).groupby("person").mean().mean()


@needs_texts
def test_every_setting_and_way_is_in_the_digest(digest):
    s = digest["settings"]
    assert set(s) == set(study.READ) and set(study.READ) >= {"everyday", "new_sentences", "names", "random", "digits", "written", "no_attention", "third", *VARIANTS}
    for name in s:
        more = {"everyday": {"typed_letters", "typed_letters_checked", "asked_to_repair"}, "new_sentences": {"asked_to_repair"}}.get(name, set())
        more |= {"standard"} if name in VARIANTS else set()
        assert set(s[name]["ways"]) == set(MAIN if not name.startswith("weight") else MAIN[:4]) | more, name
        assert ("ncf" in s[name]) == ("certainty" in s[name]) == (not name.startswith("weight") and "attention" not in name), name
        assert ("untried" in s[name]) == (name in study.TRIED), name
    assert digest["replicates"] == 2000 and digest["seed"] == 20260726 and digest["code_dirty"] is False
    assert digest["model"]["name"] == "LFM3-1.7B" and digest["other_model"]["name"] == "Nemotron-3.5-Bolt-E2B"


@needs_texts
def test_shares_recounted_from_the_stored_texts(digest, stored):
    for name in study.READ:
        out = digest["settings"][name]
        if "attention" in name:
            continue
        t = by_message(stored, name)
        assert out["messages"] == len(t) and out["people"] == t.index.get_level_values(0).nunique() and out["letters"] == t[0].str.len().sum(), name
        assert out["ways"]["small_model"]["messages"]["estimate"] == pytest.approx(by_people(t[0] == t[1]), abs=1e-9), name
        assert out["first_three"]["estimate"] == pytest.approx(by_people((t[0] == t[1]) | (t[0] == t[2]) | (t[0] == t[3])), abs=1e-9), name
        wrong = pd.Series([sum(a != b for a, b in zip(x, y)) for x, y in zip(t[0], t[1])], t.index)
        letters = 100 - 100 * (wrong.groupby("person").sum() / t[0].str.len().groupby("person").sum()).mean()
        assert out["ways"]["small_model"]["letters"]["estimate"] == pytest.approx(letters, abs=1e-9), name
    for name, asked in (("everyday", "asked_to_repair"), ("new_sentences", "asked_to_repair_new")):
        answer, wanted = by_message(stored, asked)[1], by_message(stored, name)[0]
        assert digest["settings"][name]["ways"]["asked_to_repair"]["messages"]["estimate"] == pytest.approx(by_people(answer == wanted), abs=1e-9)
    typed, both = by_message(stored, "typed_letters"), digest["settings"]["everyday"]["ways"]
    assert both["typed_letters"]["messages"]["estimate"] == pytest.approx(by_people(typed[0] == typed[1]), abs=1e-9)
    gain = both["small_model"]["messages"]["minus_typed_letters"]["estimate"]
    assert gain == pytest.approx(both["small_model"]["messages"]["estimate"] - both["typed_letters"]["messages"]["estimate"], abs=1e-9)


@needs_texts
@needs_recordings
def test_the_check_without_a_5_gram_and_the_certainty_recounted(digest, stored):
    """Without the 5-gram the check shows the sentence if it has more shared bits than no language model would give, and else the plain letters."""
    for name in ("everyday", "new_sentences", "written", "names", "random", "digits", "third"):
        setting, out = study.settings()[name], digest["settings"][name]
        first = stored[(stored["setting"] == name) & (stored["rank"] == 1)].set_index("message").sort_index()
        target, typed = (study.texts_by(setting.cells, x) for x in (setting.cells.targets, setting.neural.argmax(1)))
        keys = 36 if setting.keys is None else len(setting.keys)
        shown = [s if bits > len(s) * np.log2(36 / keys) else t for s, bits, t in zip(first["text"], first["shared_bits"], typed)]
        right = pd.DataFrame({"person": first["person"].to_numpy(), "shown": np.equal(shown, target), "alone": first["text"].to_numpy() == target, "sure": first["probability"].to_numpy()})
        mean = right.groupby("person").mean(numeric_only=False).astype(float).mean()
        assert out["ways"]["checked_without_ngram"]["messages"]["estimate"] == pytest.approx(100 * mean["shown"], abs=1e-9), name
        assert out["certainty"]["estimate"] == pytest.approx(100 * mean["sure"], abs=1e-9), name
        assert out["certainty"]["minus_right"]["estimate"] == pytest.approx(100 * (mean["sure"] - mean["alone"]), abs=1e-9), name
        assert out["different_texts"] == len(set(target)), name
        assert out["accepted"]["checked_without_ngram"]["ngram"]["estimate"] == 0.0


@needs_texts
def test_the_5_gram_that_the_check_reads_has_the_even_part_too(digest):
    """The 5-gram inside the check reads the same smoothed EEG as the small model, so that it is not quite the 5-gram of the message study."""
    for name in ("everyday", "names", "random", "digits"):
        ways = digest["settings"][name]["ways"]
        inside, outside = (ways[w]["messages"]["estimate"] for w in ("ngram_in_check", "ngram_low"))
        assert 0 < abs(inside - outside) < 3 or name != "everyday", name
        gain = ways["checked"]["messages"]["minus_ngram_in_check"]["estimate"]
        assert gain == pytest.approx(ways["checked"]["messages"]["estimate"] - inside, abs=1e-9), name


@needs_recordings
@needs_texts
def test_the_weakest_third_recounted_from_the_stored_texts(digest, stored):
    weak, t = study.weakest_third("swlda8"), by_message(stored, "everyday")
    t = t[t.index.get_level_values(0).isin(weak)]
    part = digest["settings"]["everyday"]["weakest_third"]
    assert part["people"] == len(weak) == 16 and part["messages"] == len(t)
    assert part["ways"]["small_model"]["estimate"] == pytest.approx(by_people(t[0] == t[1]), abs=1e-9)
    before = json.loads((DIGESTS / "hidden_message_neural_digest.json").read_text())["language_models"]["ngram5_kn"]["everyday"]
    assert part["ways"]["ngram_low"]["estimate"] < before["outcomes"]["whole_text"]["messages"]["estimate"]
    fluent = [a != b and study.only_real_words(b, study.words_of("everyday")) for a, b in zip(t[0], t[1])]
    assert part["wrong_but_real_words"]["small_model"]["estimate"] == pytest.approx(by_people(pd.Series(fluent, t.index)), abs=1e-9)


@needs_texts
def test_unusual_words_recounted_from_the_stored_texts(digest, stored):
    for name in ("everyday", "new_sentences", "written"):
        t, out = by_message(stored, name), digest["settings"][name]["unusual_words"]
        right = [ok for a, b in zip(t[0], t[1]) for word, ok in zip(a.split(" "), study.each_word(a, b)) if word not in study.usual_words()]
        assert out["words"] == len(right) and out["ways"]["small_model"]["right"]["estimate"] == pytest.approx(100 * np.mean(right), abs=1e-9), name
        assert set(out["ways"]) == {"eeg_alone", "ngram_low", "small_model", "checked"}
        words = [w for a in t[0] for w in a.split(" ") if w not in study.usual_words()]
        assert out["words"] == len(words) and out["different_words"] == len(set(words)), name
        assert out["different_messages"] == len({a for a in t[0] if any(w not in study.usual_words() for w in a.split(" "))}), name
        for way, of in out["ways"].items():
            assert way == "eeg_alone" or of["lost"]["times"] == pytest.approx(of["lost"]["estimate"] * of["lost"]["words"] / 100), (name, way)
            assert way == "eeg_alone" or 0 < of["lost"]["different_words"] <= of["lost"]["times"], (name, way)


@needs_texts
def test_the_message_study_and_this_one_agree(digest):
    before = json.loads((DIGESTS / "hidden_message_neural_digest.json").read_text())["language_models"]["ngram5_kn"]
    for kind in ("everyday", "names", "random", "digits"):
        now = digest["settings"][kind]["ways"]
        for way, name in (("eeg_alone", "eeg_alone"), ("ngram_low", "whole_text"), ("ngram_full", "whole_text_full_weight")):
            if kind == "everyday":  # of the other kinds this study takes ten texts of each person
                assert now[way]["messages"]["estimate"] == pytest.approx(before[kind]["outcomes"][name]["messages"]["estimate"], abs=1e-9)
            assert abs(now[way]["messages"]["estimate"] - before[kind]["outcomes"][name]["messages"]["estimate"]) < 8


@needs_texts
def test_ncf_and_the_check_follow_from_the_stored_bits(digest, stored):
    for name in study.READ:
        out, rows = digest["settings"][name], stored[stored["setting"] == name]
        first = rows[rows["rank"] == 1].set_index(["person", "message"])
        for way, a in out["accepted"].items():
            assert a["none"]["estimate"] + a["ngram"]["estimate"] + a["small_model"]["estimate"] == pytest.approx(100, abs=1e-6), (name, way)
        if "checked" in out["accepted"] and name != "third":  # a sentence with no shared bits is never shown
            assert out["accepted"]["checked"]["small_model"]["estimate"] <= by_people(first["shared_bits"] > 0) + 1e-9, name
        if "ncf" not in out:
            continue
        wanted, n = rows[rows["rank"] == 0].set_index(["person", "message"]), first["text"].str.len()
        z = first["shared_bits"] - n * np.log2(36)
        def mean(bits):
            return (bits.groupby("person").sum() / n.groupby("person").sum()).mean()
        read = mean(first["neural_bits"]) / (mean(first["neural_bits"]) + mean(first["prior_bits"]))
        eeg, model = mean(-wanted["eeg_bits"] - z), mean(-wanted["model_bits"] - z)
        assert out["ncf"]["read"]["estimate"] == pytest.approx(100 * read, abs=1e-9), name
        assert out["ncf"]["by_ablation"]["estimate"] == pytest.approx(100 * eeg / (eeg + model), abs=1e-9), name


@needs_texts
def test_every_setting_was_written_by_one_model_and_again_alike(digest, stored):
    files = stored.dropna(subset=["file"]).groupby("setting")["file"].unique()
    assert all(len(f) == 1 for f in files) and set(files.index) == set(study.SETTINGS)
    assert {f[0] for name, f in files.items() if name != "other_model"} == {digest["model"]["sha256_starts_with"]} != {files["other_model"][0]}
    assert digest["speed"]["messages"] == digest["speed"]["written_again_alike"] == 47
