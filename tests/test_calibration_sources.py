"""Temperatures from the calibration phase and from ordinary text."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    sys.path.insert(0, str(entry))

import calibration_sources as cs  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.message_cells import Cells  # noqa: E402
from authorship.speller_systems import INTERMEDIATE, neural_posteriors, scaled  # noqa: E402

DATA = pytest.mark.skipif(not (INTERMEDIATE / "calibration_swlda8.parquet").exists(), reason="the calibration letters are not stored here")


def letters(n, temperature, rng, strength=2.0):
    """Posteriors that have to be divided by ``temperature`` to be right, with targets drawn accordingly."""
    logs = rng.normal(0, strength, (n, 36))
    truth = np.exp(logs - logs.max(1, keepdims=True))
    truth /= truth.sum(1, keepdims=True)
    targets = (truth.cumsum(1) > rng.random((n, 1))).argmax(1)
    return scaled(truth, 1 / temperature), targets


def test_the_smallest_loss_is_that_of_fit_temperature():
    rng = np.random.default_rng(0)
    for t in (0.6, 1.0, 3.0):
        rows, targets = letters(600, t, rng)
        assert cs.warmest(cs.losses(rows, targets).sum(0)) == pytest.approx(fit_temperature(rows, targets), rel=2e-3)


def test_perfect_calibration_letters_give_a_moderate_temperature():
    """All of a person's letters decoded with certainty: alone they would ask for the lowest temperature there is."""
    rng = np.random.default_rng(1)
    others = cs.losses(*letters(2000, 2.0, rng))
    targets = rng.integers(0, 36, 20)
    perfect = np.full((20, 36), 1e-6)
    perfect[np.arange(20), targets] = 1 - 35e-6
    own = cs.losses(perfect, targets)
    assert cs.warmest(own.sum(0)) < 0.2
    assert 0.8 < cs.smoothed_temperature(own, others) < 2.0
    assert cs.smoothed_temperature(own[:0], others) == pytest.approx(cs.warmest(others.sum(0)))  # nobody's own letters: the others'


def test_many_own_letters_outweigh_the_others():
    rng = np.random.default_rng(2)
    own, others = cs.losses(*letters(3000, 3.0, rng)), cs.losses(*letters(2000, 1.0, rng))
    assert cs.smoothed_temperature(own, others) == pytest.approx(3.0, rel=0.08)
    assert cs.smoothed_temperature(own[:20], others) < 2.4


def test_every_letter_gets_the_temperature_of_its_number_of_sequences():
    of = {"everybody": np.arange(1.0, 11.0), "s1": np.arange(11.0, 21.0)}
    recorded = np.array([1, 4, 11, 4])
    groups = np.array(["everybody", "everybody", "s1", "unknown"], dtype=object)
    assert cs.per_letter(of, groups, recorded, 3).tolist() == [1, 3, 13, 3]  # a group without own letters gets everybody's
    assert cs.per_letter(of, groups, recorded, 99).tolist() == [1, 4, 20, 4]  # eleven sequences: the temperature of ten


def test_the_exponent_with_the_most_shared_bits_undoes_overconfidence():
    rng = np.random.default_rng(3)
    p, _ = letters(6000, 2.0, rng)  # twice as sure as it should be
    truth = scaled(p, 2.0)
    targets = (truth.cumsum(1) > rng.random((6000, 1))).argmax(1)
    score = rng.normal(0, 1, (6000, 36))
    score[np.arange(6000), targets] += 2.0  # log-likelihood ratio of a unit normal shifted by 2 is 2 x - 2
    q = np.exp(2 * score - (2 * score).max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    found = cs.most_shared(np.stack([q, np.full_like(q, 1 / 36)]), p, np.full((1, 6000), 1 / 6000))
    assert found[0] == pytest.approx(2.0, rel=0.1)
    assert found[1] == 1.0  # an EEG that says nothing cannot tell: the model as it is


def test_corrections_are_counted_on_calibration_letters():
    q = np.full((3, 36), 0.4 / 35)
    q[[0, 1, 2], [0, 1, 2]] = 0.6
    p = np.full((3, 36), 0.05 / 35)
    p[[0, 1, 2], [5, 1, 7]] = 0.95
    found = cs.counted_letters(q[None], p, np.array([5, 1, 2]))  # corrected, unchanged, overturned
    assert found[0].tolist() == [[1, 0], [0, 0], [0, 1]]


def test_counts_of_the_setup_are_found_by_name():
    rival = {"values": np.arange(24.0).reshape(3, 4, 2), "names": [("d", 1, "x"), ("d", 1, "y"), ("d", 2, "x")], "people": ["a", "b", "c", "d"]}
    found = cs.of_the_setup(rival, [("d", 2, "x"), ("d", 1, "x")], ["d", "a"])
    assert found.tolist() == [[[22, 23], [16, 17]], [[6, 7], [0, 1]]]
    with pytest.raises(KeyError):
        cs.of_the_setup(rival, [("d", 5, "x")], ["a"])


def test_messages_are_divided_by_their_text():
    targets = np.array([0, 1, 0, 1, 2, 3, 2, 3])
    c = Cells(np.array(["a", "a", "b", "b", "a", "a", "b", "b"]), targets, [np.array([0, 1]), np.array([2, 3]), np.array([4, 5]), np.array([6, 7])], np.arange(8), targets)
    some = cs.of_texts(c, {"CD"})
    assert some.targets.tolist() == [2, 3, 2, 3] and [m.tolist() for m in some.messages] == [[0, 1], [2, 3]]
    assert some.rows.tolist() == [4, 5, 6, 7] and some.people.tolist() == ["a", "a", "b", "b"]


@DATA
@pytest.mark.parametrize("decoder", ["swlda8", "logistic"])
def test_letters_are_read_as_those_of_the_test_phase(decoder):
    flash = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet", columns=["flash_scores", "flash_masks", "artifact_free", "sequence_index"])
    found = cs.evidence(flash.iloc[:300], decoder)
    for amount, q in zip((1, 3, 99), neural_posteriors(decoder, (1, 3, 99))):
        assert np.allclose(cs.normalised(found[:, min(amount, found.shape[1]) - 1]), q[:300], atol=1e-12)


@DATA
def test_test_phase_targets_do_not_reach_the_calibration_temperatures():
    table = cs.selections("swlda8")
    blind = table.drop(columns=[c for c in table if "target" in c or "correct" in c])
    raw, phase = neural_posteriors("swlda8")[:, :400], cs.phase_temperatures("swlda8")
    for source in cs.SETUP:
        q, finer = cs.from_setup(raw, blind.iloc[:400], phase, source, np.arange(400))
        again = cs.from_setup(raw, table.iloc[:400], phase, source, np.arange(400))
        assert np.array_equal(q, again[0]) and np.array_equal(finer, again[1])
        assert np.allclose(q.sum(-1), 1) and np.array_equal(q.argmax(-1), raw.argmax(-1))


@DATA
def test_one_job_reads_one_eeg_source_with_every_model_source():
    half, found, quality = cs.ledgers_of(("A", cs.SETUP[2], ("swlda8",)))
    assert half == "A" and quality is None and set(found) == {(cs.SETUP[2], m) for m in cs.MODEL_FROM}


@DATA
def test_the_forecast_can_use_a_temperature_for_every_speller():
    """With the exponents of the shared bits every decoder and amount of EEG has its own temperature for a language model."""
    from audit_archive import read_spellers, recordings
    found = cs.read_forecasts((cs.SETUP[2], "most_shared_bits", "A", ("swlda8",)))
    table, _, priors, index = recordings()
    eeg = cs.calibrated_eeg(cs.SETUP[2], "A", ("swlda8",))
    context = table["context_prefix"].map(index).to_numpy(int)[eeg.rows]
    t = cs.most_shared(eeg.q, priors["gpt2"][context], eeg.mean)
    assert len(found["names"]) == 5 * len(priors) and np.ptp(t) > 0
    for i in (0, 4):
        alone = read_spellers(eeg, context[:, None], {"gpt2": priors["gpt2"]}, {"model": {"gpt2": t[i]}}, cs.WEIGHTS[-1:])
        at = found["names"].index((*eeg.spellers[i], "gpt2"))
        for k in ("measures", "terms", "finer"):
            assert np.allclose(found[k][0, at], alone[k][0, i], atol=1e-6), k


@DATA
def test_folds_reproduce_the_stored_errors():
    """With the temperatures of the main analysis, the errors are those of Table 2(a)."""
    stored = json.loads((PROJECT / "results" / "digests" / "information_account_digest.json").read_text())
    ledgers = {h: cs.read_ledgers(h, eeg_from=("test_letters_of_others",), model_from=("test_letters_of_others",)) for h in "AB"}
    pair = ("test_letters_of_others", "test_letters_of_others")
    found = cs.share_errors({h: x[pair] for h, x in ledgers.items()})
    for h, way in (("A", "B_to_A"), ("B", "A_to_B")):
        assert found[f"read_in_{h}"]["ncf"]["mean_error"] == pytest.approx(stored["share"][h]["mean_error"]["kl"], abs=1e-9)
        for ours, theirs in (("disagreement", "disagreement"), ("neural_confidence", "neural_confidence"), ("posterior_entropy", "posterior_entropy"), ("same_speller_elsewhere", "measured_in_the_other_half")):
            assert found[f"read_in_{h}"][ours]["mean_error"] == pytest.approx(stored["turned_into_the_share"][way]["measures"][theirs]["mean_error"], abs=1e-9)
        assert found[f"read_in_{h}"]["three_measures"]["mean_error"] == pytest.approx(stored["turned_into_the_share"][way]["together"]["three_named_measures"]["mean_error"], abs=1e-9)


# ---- the calibration letters type messages, errors left in

@DATA
def test_calibration_letters_type_other_messages_with_every_error_left_in():
    """One decoder, two people, two short messages: the same letters typed one by one, each context being what was typed before."""
    from authorship.message_cells import exchange, new_cells
    from authorship.speller_systems import scaled
    texts, warm = ["TIRED TODAY", "COLD WATER"], {n: 1.5 for n in cs.ORDERS}
    table, rows, targets = cs.phase_letters("swlda8")
    people = sorted(set(table[cs.CLUSTER]))[:2]
    found = cs.replayed("swlda8", texts, warm, people, 2, np.random.default_rng(4))
    assert found.shape == (len(cs.ORDERS) * len(cs.AMOUNTS), 2, 2)
    k = new_cells(people, texts, 2, table[cs.CLUSTER].to_numpy(), targets, np.random.default_rng(4))
    amount, order = 1, cs.ORDERS.index(5)  # three sequences, the 5-gram
    recorded = table["sequence_index"].map(lambda s: len(np.unique(s))).to_numpy()
    t = cs.per_letter(cs.phase_temperatures("swlda8")[cs.SETUP[2]], cs.session_of(table), recorded, cs.AMOUNTS[amount])
    q = exchange(scaled(rows[cs.AMOUNTS[amount] - 1], t)[k.rows], k.row_targets, k.targets)
    count = np.zeros((2, 2))
    for message in k.messages:
        written = ""
        for letter in message:
            p = scaled(cs.brown_model(5).prior(written)[None], 1.5)[0]
            own, output, target = q[letter].argmax(), (q[letter] * p).argmax(), k.targets[letter]
            who = people.index(k.people[letter])
            count[who] += output == target != own, own == target != output
            written += cs.SYMBOLS[output]
    n = np.array([(k.people == p).sum() for p in people])
    assert np.allclose(found[order * len(cs.AMOUNTS) + amount], count / n[:, None]) and count.sum() > 0


def test_errors_of_the_setup_counts_for_everybody_and_for_one_person():
    from audit_typed import audited, crowds_of
    from test_audit_typed import K, Small, rows
    rng = np.random.default_rng(3)
    targets, people = rng.integers(0, K, 120), np.repeat(["a", "b", "c"], 40)
    cells = Cells(people, targets, [np.arange(i, i + 8) for i in range(0, 120, 8)], np.arange(120), targets)
    neural = np.stack([0.5 * rows(120, s, rng) + 0.5 * np.eye(K)[targets] for s in (1.0, 2.0)])
    found = audited(neural, cells, np.ones((1, 120), bool), Small(rng), {"made_up": 1.4}, cs.WEIGHTS, finer=neural, crowds=crowds_of(np.unique(people)))
    names = [("d", 1, "x"), ("d", 2, "x")]
    replay, counted_ = rng.random((2, 3, 2)) / 10, rng.random((2, 3, 2)) / 10
    part = {**found, "names": names, "people": ["a", "b", "c"], "replayed": replay}
    out = cs.typed_errors([part, part], {"values": counted_, "names": names, "people": ["a", "b", "c"]})
    truth = found["rates"][:, -1, 0][..., [cs.RATES.index("rescue"), cs.RATES.index("harm")]]
    net = lambda x: x[..., 0] - x[..., 1]  # noqa: E731
    for label, x in (("replayed_in_the_setup", replay), ("counted_in_the_setup", counted_)):
        of = out["averages"]["net"]["readings"][label]
        assert of["mean_error"] == pytest.approx(np.abs(net(x.mean(1)) - net(truth.mean(1))).mean()) and of["mean_error_interval"]["ci_low"] >= 0
        assert of["mean_difference"] == pytest.approx((net(x.mean(1)) - net(truth.mean(1))).mean())
        assert out["one_person_at_a_time"][label]["net"] == pytest.approx(np.abs(net(x) - net(truth)).mean())
    assert out["one_person_at_a_time"]["audit"]["capture"] == pytest.approx(np.abs(found["follows_alone"][:, -1, 0, :, 1] - truth[..., 1]).mean())
