"""Forecast against count in typed text: the same letters as in the main analysis, read with the text as it was typed."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import audit_typed as at  # noqa: E402
from authorship.audit import FACE_VALUE, GRID, letter_terms, powered, read  # noqa: E402
from authorship.audit_text import Readers, letters_of, tables  # noqa: E402
from authorship.free_text import MEASURES, NgramContexts, type_messages  # noqa: E402
from authorship.message_cells import Cells  # noqa: E402

K, WEIGHTS = 36, np.array([0.3, 1.0])
CROWDS, DRAWS = np.array([[1.0, 1, 1], [0, 1, 1]]), np.array([[2.0, 1, 0], [0, 0, 3]])


def rows(n, strength, rng):
    x = rng.normal(0, strength, (n, K))
    x = np.exp(x - x.max(1, keepdims=True))
    return x / x.sum(1, keepdims=True)


class Small:
    """A bigram language with made-up rows."""

    models = ("made_up",)

    def __init__(self, rng) -> None:
        self.table = rows(K + 1, 1.5, rng)

    def row(self, text):
        return self.table[0 if not text else 1 + ord(text[-1]) % K]

    def contexts(self, model):
        return NgramContexts(self.row, 2)


@pytest.fixture(scope="module")
def small():
    rng = np.random.default_rng(0)
    targets, people = rng.integers(0, K, 120), np.repeat(["a", "b", "c"], 40)
    cells = Cells(people, targets, [np.arange(i, i + 8) for i in range(0, 120, 8)], np.arange(120), targets)
    q = []
    for strength in (1.0, 2.5):
        score = rng.normal(0, 1, (120, K))
        score[np.arange(120), targets] += strength
        logs = strength * score
        q.append(np.exp(logs - logs.max(1, keepdims=True)))
    neural = np.stack([x / x.sum(1, keepdims=True) for x in q])
    sets = np.vstack([np.arange(120) % 16 < 8, np.arange(120) % 16 >= 8, np.arange(120) < 40, np.ones(120, bool)])  # the third holds one person only
    language, finer = Small(rng), 0.9 * neural + 0.1 / K
    found = at.audited(neural, cells, sets, language, {"made_up": 1.4}, WEIGHTS, finer=finer, read_sets=(3, 0, 2), crowds=CROWDS, draws=DRAWS, light=2)
    return neural, cells, sets, language, found


def test_rates_equal_those_of_the_main_analysis(small):
    from share_level import typed
    neural, cells, sets, language, found = small
    assert np.array_equal(found["rates"], typed(neural, cells, sets, language, {"made_up": 1.4}, WEIGHTS), equal_nan=True)


def test_terms_equal_a_direct_reading_of_the_typed_letters(small):
    neural, cells, sets, language, found = small
    emitted = np.zeros((2, 2, 120), int)

    def keep(r, values, symbols):
        emitted[:, :, r] = symbols
    type_messages(neural, cells.targets, cells.messages, cells.person_code, sets, language.contexts("made_up"), WEIGHTS / 1.4, per_letter=keep)
    from authorship.grid import SYMBOLS
    for s, w in np.ndindex(2, 2):
        p = np.zeros((120, K))
        for m in cells.messages:
            text = ""
            for i in m:
                p[i] = language.row(text)
                text += SYMBOLS[emitted[s, w, i]]
        own = neural[s].argmax(1)
        terms = letter_terms(neural[s], powered(np.log2(p) / 1.4), emitted[s, w], own)
        fused = neural[s] * p ** (WEIGHTS[w] / 1.4)
        fused /= fused.sum(1, keepdims=True)
        said = np.stack([fused[np.arange(120), emitted[s, w]], fused[np.arange(120), own]], 1) * (emitted[s, w] != own)[:, None]
        finer = letter_terms(0.9 * neural[s] + 0.1 / K, powered(np.log2(p) / 1.4), emitted[s, w], own)
        for (at_, k), person in ((x, y) for x in enumerate((3, 0, 2)) for y in range(3)):
            use = sets[k] & (cells.person_code == person)
            if use.any():
                assert np.allclose(found["terms"][s, w, at_, person], terms[use].mean(0), atol=1e-6)
                assert np.allclose(found["finer"][s, w, at_, person], finer[use].mean(0), atol=1e-6)
                assert np.allclose(found["stated"][s, w, at_, person], said[use].mean(0), atol=1e-9)
            else:
                assert all(np.isnan(found[x][s, w, at_, person]).all() for x in ("terms", "finer", "stated"))
        # following the text: the finer EEG at every weight, the speller's own at the last; there all sets and crowds, before it the first two sets
        full, raised = w == 1, powered(np.log2(p) / 1.4)
        readers = Readers(cells.messages, sets[[3, 0, 2]] if full else sets[[3, 0]], cells.person_code, CROWDS if full else None, DRAWS, 1)
        for label, q in (("", 0.9 * neural[s] + 0.1 / K), ("_speller_eeg", neural[s])):
            direct = readers.read(tables(letters_of(q, raised, emitted[s, w], own), K, readers.order))
            for k, x in direct.items():
                ours = found[k + label][s, w]
                here = tuple(map(slice, x.shape))  # what was read at this weight
                assert np.isnan(ours).all() if label and not full else np.allclose(ours[here], x, atol=1e-5, equal_nan=True), (k, label, w)
                rest = np.ones(ours.shape, bool)
                rest[here] = False
                assert np.isnan(ours[rest]).all() and rest.any() == (not full and k != "follows_draws"), (k, label, w)


def test_the_speller_s_own_posterior_is_the_trust_at_face_value(small):
    found = small[-1]
    assert np.allclose(found["stated"][:, 1, 0], found["terms"][:, 1, 0, :, FACE_VALUE, 1:], atol=1e-6)


def test_shared_bits_count_the_symbols_that_a_speller_offers(small):
    """With 27 keys the flat prior is 1/27: at full weight the measure equals the shared bits of the trust at face value."""
    neural, cells, sets, language, _ = small
    keys, targets = np.arange(27), cells.targets % 27
    q = neural * (np.arange(K) < 27)
    fewer = Cells(cells.people, targets, cells.messages, cells.rows, targets)
    of_keys = Small(np.random.default_rng(1))
    of_keys.table = of_keys.table * (np.arange(K) < 27)
    of_keys.table /= of_keys.table.sum(1, keepdims=True)
    found = at.audited(q / q.sum(-1, keepdims=True), fewer, sets[3:], of_keys, {"made_up": 1.0}, np.ones(1), keys=keys)
    assert np.allclose(found["rates"][:, 0, 0, :, MEASURES.index("shared_bits")], found["terms"][:, 0, 0, :, FACE_VALUE, 0], atol=1e-5)


def test_as_spellers_puts_every_column_where_the_archive_comparison_expects_it(small):
    from audit_archive import COLUMNS, averages
    found = small[-1]
    data = at.as_spellers(found, 3)
    assert data["measures"].shape == (2, 2, 3, len(COLUMNS)) and data["terms"].shape == data["finer"].shape == (2, 2, 3, len(GRID), 3)
    assert np.array_equal(data["terms"], found["terms"][:, :, 0].swapaxes(0, 1)) and np.array_equal(data["letters_of"], [40, 40, 40])
    m = averages(data, 1)
    everyone = found["rates"][:, 1, 3].mean(1)
    for ours, theirs in (("capture", "harm"), ("rescue", "rescue"), ("changed", "changed"), ("eeg_right", "neural_correct"), ("neural_top", "neural_top"),
                         ("shared_bits", "shared_bits"), ("neural_entropy", "neural_entropy"), ("prior_entropy", "prior_entropy")):
        assert np.allclose(m[ours], everyone[:, MEASURES.index(theirs)]), ours
    assert data["follows"].shape == (2, 2, 2, 2) and np.array_equal(data["follows"], found["follows"][:, :, 0].swapaxes(0, 1), equal_nan=True)
    assert data["follows_alone"].shape == data["follows_common"].shape == (2, 2, 3, 2) and data["follows_fit"].shape == (2, 2, 3) and np.array_equal(data["crowds"], CROWDS)
    assert np.array_equal(m["audit"]["capture"], found["follows"][:, 1, 0, 0, 1]) and np.array_equal(averages(data, 1, CROWDS[1])["audit"]["rescue"], found["follows"][:, 1, 0, 1, 0])
    assert not {"terms", "follows"} & set(at.as_spellers(found, 1))  # only counted


def test_a_weight_that_was_read_in_part_offers_what_was_read(small):
    """Before the last weight there is no forecast that follows the text with the speller's own EEG temperature."""
    from audit_archive import averages
    data = at.as_spellers(small[-1], 3)
    first, last = (averages(at.one_weight(data, w), 0) for w in (0, 1))
    assert "audit_speller_eeg" not in first and {"audit", "audit_one_trust", "audit_one_trust_speller_eeg"} <= set(first)
    assert {"audit", "audit_speller_eeg", "audit_one_trust", "audit_one_trust_speller_eeg"} <= set(last)


def test_the_weight_that_is_read_in_full_need_not_be_the_last(small):
    neural, cells, sets, language, found = small
    weights, finer = (WEIGHTS[0], WEIGHTS[-1], 3.0), 0.9 * neural + 0.1 / K
    more = at.audited(neural, cells, sets, language, {"made_up": 1.4}, weights, finer=finer, read_sets=(3, 0, 2), crowds=CROWDS, draws=DRAWS, light=2, full=1)
    for k in [k for k in found if k.startswith("follows")]:
        np.testing.assert_allclose(more[k][:, 1], found[k][:, -1], rtol=1e-5, atol=1e-6, err_msg=k)  # the same weight, read in full both times
    np.testing.assert_array_equal(more["crowds"], CROWDS)
    assert np.isnan(more["follows"][:, 2, :, 1:]).all() and np.isfinite(more["follows"][:, 2, :2, 0]).all()  # the largest weight: everybody together only
    assert np.isnan(more["follows_speller_eeg"][:, [0, 2]]).all()


def test_each_person_becomes_a_speller_of_their_own(small):
    from audit_archive import averages
    data = at.as_spellers(small[-1], 3)
    alone = at.each_person(data, 1)
    assert alone["capture"].shape == alone["audit"]["capture"].shape == (2 * 3,)
    one = averages({"measures": data["measures"][:, :, 1:2], "terms": data["finer"][:, :, 1:2]}, 1)  # the second person's letters with the finer EEG
    assert np.allclose(alone["capture"].reshape(2, 3)[:, 1], one["capture"]) and np.allclose(alone["audit_one_trust"]["capture"].reshape(2, 3)[:, 1], one["audit"]["capture"])
    assert np.array_equal(alone["audit"]["rescue"].reshape(2, 3), data["follows_alone"][1, :, :, 0]) and np.array_equal(alone["audit_speller_eeg"]["capture"].reshape(2, 3), data["follows_alone_speller_eeg"][1, :, :, 1])


def test_everybody_and_everybody_but_one():
    crowds = at.crowds_of(["StudyA:1", "StudyB:1", "StudyB:2", "StudyC:1"])
    assert crowds[0].tolist() == [1, 1, 1, 1] and [0, 1, 1, 1] in crowds.tolist() and [1, 0, 0, 1] in crowds.tolist() and [1, 0, 0, 0] in crowds.tolist()


def test_drawn_participants_are_the_same_wherever_they_are_needed():
    a, b = at.participants_drawn("apply", "A", 23, 10), at.participants_drawn("apply", "A", 23, 40)
    assert a.shape == (10, 23) and (a.sum(1) == 23).all() and np.array_equal(a, b[:10])
    assert not np.array_equal(a, at.participants_drawn("apply", "B", 23, 10)) and not np.array_equal(a, at.participants_drawn("learn", "A", 23, 10))


def test_measures_between_two_typed_weights():
    data = {"measures": np.stack([np.zeros((2, 3, 1)), np.ones((2, 3, 1)), np.full((2, 3, 1), 3.0)]), "letters": 5.0}
    weights = np.array([0.1, 0.2, 0.4])
    assert np.allclose(at.between(data, weights, 0.2)["measures"], 1.0)
    assert np.allclose(at.between(data, weights, np.sqrt(0.08))["measures"], 2.0)  # half-way in the logarithm
    assert at.between(data, weights, 0.5) is None and at.between(data, weights, 0.05) is None


def test_two_sets_that_share_no_recorded_selection():
    rng = np.random.default_rng(2)
    rows, people = np.concatenate([rng.integers(0, 10, 60), rng.integers(10, 13, 60)]), np.repeat(["a", "b"], 60)
    cells = Cells(people, np.zeros(120, int), [np.arange(120)], rows, np.zeros(120, int))
    first, second = at.without_shared_recordings(cells, rng)
    assert not (first & second).any() and (first | second).all()
    assert not set(rows[first]) & set(rows[second]) and all(s[people == who].any() for s in (first, second) for who in "ab")


def test_letters_whose_recordings_had_no_part_in_the_weight():
    rng = np.random.default_rng(3)
    people, targets = np.repeat(["a", "b"], 200), rng.integers(0, 5, 400)
    rows = np.where(people == "a", rng.integers(0, 60, 400), rng.integers(60, 140, 400))
    cells = Cells(people, targets, [np.arange(i, i + 5) for i in range(0, 400, 5)], rows, np.where(rng.random(400) < 0.5, targets, 7))
    base = np.zeros((6, 400), bool)
    base[0], base[1], base[2, ::40], base[3, ::20], base[4, ::10], base[5, ::4] = np.arange(400) % 10 < 5, np.arange(400) % 10 >= 5, True, True, True, True
    sets = at.more_sets(cells, base, np.random.default_rng(0))
    assert sets.shape == (15, 400) and np.array_equal(sets[:6], base) and sets[at.ALL].all()
    assert np.array_equal(sets[at.SAME_SYMBOL], cells.row_targets == targets) and np.array_equal(sets[at.EXCHANGED], ~sets[at.SAME_SYMBOL])
    for k in range(4):
        left, setting = sets[at.APART[k]], sets[at.FIRST[k]]
        assert left.any() and not (left & ~base[1]).any() and not set(rows[left]) & set(rows[setting])
        assert set(np.flatnonzero(base[1] & ~left)) == {i for i in np.flatnonzero(base[1]) if rows[i] in set(rows[setting])}


def test_misfitting_texts_never_include_the_text_that_is_read():
    for kind in ("everyday", *at.OTHER_TEXTS):
        assert kind not in at.misfit_for(kind) and set(at.misfit_for(kind)) <= set(at.OTHER_TEXTS)
    assert set(at.misfit_for("everyday")) == set(at.OTHER_TEXTS)


def test_missed_harm_and_false_alarms_are_counted_per_pair():
    """Two spellers, four people; the forecast sees harm in one of the two harmed people and in none of the helped."""
    def made(rescue, capture):
        measures = np.zeros((1, 2, 4, len(at.COLUMNS)))
        measures[0, :, :, 0], measures[0, :, :, 1] = rescue, capture
        measures[..., 2], measures[..., 3], measures[..., 4] = measures[..., 0] + measures[..., 1], 0.5 + measures[..., 0], 1 - measures[..., 1]
        measures[..., 5], measures[..., 6] = 0.1 + measures[..., 0], 0.4
        terms = np.zeros((1, 2, 4, len(GRID), 3))
        terms[..., 5, 0] = 1.0  # one trust is supported
        terms[..., 1], terms[..., 2] = 0.05, np.array([0.10, 0.02, 0.02, 0.02])[None, None, :, None]
        return {"measures": measures, "terms": terms, "letters": 400.0, "letters_of": np.full(4, 100.0)}
    counted = made(np.array([0.05, 0.05, 0.05, 0.05]), np.array([0.09, 0.07, 0.01, 0.02]))
    found = at.one_person_at_a_time([counted], [counted], [counted], 20)
    assert found["pairs"] == 8 and found["participants"] == 4
    of = found["net_harm"]["readings"]["audit"]
    assert of["harm_found"]["estimate"] == pytest.approx(0.5) and of["false_alarms"]["estimate"] == 0.0
    assert found["net_harm"]["counted"]["estimate"] == pytest.approx(0.5)
    assert "own_count_elsewhere" not in found["net"]["readings"] and "disagreement|misfit_seen" in found["net"]["readings"]
    # the count of the same speller in other people who typed the same kind of text: one value for all four of them
    beside = at.one_person_at_a_time([counted], [counted], [counted], 20, [made(np.array([0.06, 0.08, 0.06, 0.08]), np.array([0.03, 0.03, 0.05, 0.05]))])
    assert beside["rescue"]["readings"]["same_text_elsewhere"]["mean_error"]["estimate"] == pytest.approx(0.02) and "same_text_elsewhere" not in found["net"]["readings"]
    # the same forecast against a count from other letters, in which only the third person is harmed
    other = made(np.array([0.05, 0.05, 0.05, 0.05]), np.array([0.01, 0.02, 0.09, 0.02]))
    apart = at.one_person_at_a_time([counted], None, [at.counted_elsewhere(counted, other)], 20)
    assert apart["net_harm"]["counted"]["estimate"] == pytest.approx(0.25) and apart["net_harm"]["readings"]["audit"]["harm_found"]["estimate"] == 0.0
    assert apart["net_harm"]["readings"]["audit"]["false_alarms"]["estimate"] == pytest.approx(1 / 3)
    own = apart["capture"]["readings"]["own_count_elsewhere"]["mean_error"]["estimate"]
    assert own == pytest.approx(np.abs(np.array([0.09, 0.07, 0.01, 0.02]) - np.array([0.01, 0.02, 0.09, 0.02])).mean())


@pytest.mark.parametrize("kind", ["everyday", "random"])
def test_stored_outputs_give_the_stored_counts(kind):
    if not at.stored_files(kind, 0).exists():
        pytest.skip("stored outputs are not on this computer")
    data, table = at.stored_outputs(kind)
    assert (data["output"] == data["stored_output"]).mean() > 0.999
    assert data["follows"].shape == (1, 1, len(data["crowds"]), 2) and np.allclose(np.nanmean(data["follows_common"][0, 0], 0), data["follows"][0, 0, 0], atol=1e-5)
    means = table.groupby("participant")[["prior_capture", "phantom_agreement"]].mean()
    from audit_archive import COLUMNS
    assert np.allclose(data["measures"][0, 0, :, COLUMNS.index("capture")], means["prior_capture"], atol=2e-3)
    assert np.allclose(data["measures"][0, 0, :, COLUMNS.index("rescue")], means["phantom_agreement"], atol=2e-3)
