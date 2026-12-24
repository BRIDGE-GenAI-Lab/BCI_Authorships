"""Reading of the hidden-message and one-level scripts on small constructed tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hidden_message as hm  # noqa: E402
import share_level as sl  # noqa: E402
from authorship.free_text import MEASURES, NgramContexts  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.message_cells import Cells  # noqa: E402
from authorship.ngram_fast import KneserNeyTable  # noqa: E402

CORPUS = "THE CAT SAT ON THE MAT AND THE DOG RAN AFTER THE CAT  THEN THE CAT RAN HOME TO THE DOG " * 6


def test_area_counts_pairs():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 6, 40).astype(float), rng.integers(1, 7, 30).astype(float)
    wx, wy = rng.integers(0, 3, 40).astype(float), rng.integers(0, 3, 30).astype(float)
    pairs = ((x[:, None] > y) + 0.5 * (x[:, None] == y)) * wx[:, None] * wy
    assert hm.area(x, y, wx, wy) == pytest.approx(pairs.sum() / (wx.sum() * wy.sum()))
    assert hm.area(np.array([3.0]), np.array([1.0, 2.0]), np.ones(1), np.ones(2)) == 1.0


@pytest.fixture(scope="module")
def typed():
    """Two people, four short messages, clear EEG except one letter that the language model can repair."""
    table = KneserNeyTable(CORPUS, order=4)
    language = NgramContexts(table.prior, 4)
    texts, people, targets, messages, at = ["THE CAT", "THE DOG", "THE MAT", "ON THE"], [], [], [], 0
    for i, t in enumerate(texts):
        messages.append(np.arange(at, at + len(t)))
        people += [f"p{i // 2}"] * len(t)
        targets += [symbol_index(c) for c in t]
        at += len(t)
    targets = np.array(targets)
    q = np.full((len(targets), 36), 0.02 / 35)
    q[np.arange(len(targets)), targets] = 0.98
    q[2] = 0.3 / 34  # the E of the first THE: X a little ahead of E
    q[2, symbol_index("X")], q[2, symbol_index("E")] = 0.37, 0.33
    recorded_for = targets.copy()
    recorded_for[2] = symbol_index("Q")  # that letter used a selection recorded for another symbol
    cells = Cells(np.array(people), targets, messages, np.arange(len(targets)), recorded_for)
    return hm.outcomes(cells, q, language, 1.0, {"THE", "CAT", "DOG", "MAT", "ON"}, whole=(1.0,), letter=(0.05, 1.0), setting="s", kind="everyday")


def test_outcomes_of_messages(typed):
    alone = typed[typed["way"] == "eeg_alone"].set_index("message")
    assert alone["exact"].tolist() == [0, 1, 1, 1] and alone["harm"].sum() == 0 and alone["changed"].sum() == 0
    assert alone.loc[0, "word_errors"] == 1 and alone.loc[0, "words_right"] == 1 and alone.loc[0, "wrong_real_words"] == 0
    for way in ("letter_by_letter", "whole_text"):
        full = typed[(typed["way"] == way) & (typed["weight"] == 1.0)].set_index("message")
        assert full["exact"].tolist() == [1, 1, 1, 1] and full.loc[0, "changed"] == 1  # the language model repairs the E
        assert (full["neural_bits"] > 0).all() and (full["prior_bits"] >= 0).all()
    whole = typed[typed["way"] == "whole_text"]
    assert alone["other_letters"].tolist() == [1, 0, 0, 0] and (alone["own_letters"] + alone["other_letters"] == alone["letters"]).all()
    assert alone.loc[0, "other_right"] == 0 and whole.set_index("message").loc[0, "other_right"] == 1 and (whole["own_right"] == whole["own_letters"]).all()
    assert (whole["text_prior_bits"] < 0).all() and typed.loc[typed["way"] != "whole_text", "text_prior_bits"].isna().all()
    # bits of the EEG alone, of the model alone and of either add up to log2(36 q) of the true text
    assert (whole["probability"] <= 1).all() and (whole["probability"] > 0.5).all()


def test_neural_language_models_are_read_beside_the_ngram_on_the_same_messages(typed):
    half = {"p0": "A", "p1": "B"}
    rows = pd.concat([typed.assign(setting=name, kind=kind, half=typed["person"].map(half)) for name in ("ngram5_kn", "other") for kind in hm.KINDS])
    worse = (rows["setting"] == "other") & (rows["way"] == "whole_text") & (rows["person"] == "p1") & (rows["kind"] == "names")
    rows.loc[worse, "exact"] = 0
    digest = hm.read_neural(rows, {"ngram5_kn": 1.4, "other": 2.2}, 40, np.random.default_rng(0))
    model = digest["language_models"]["other"]
    assert model["language_temperature"] == 2.2 and list(model["everyday"]["outcomes"]) == list(hm.ways(0, 0))
    assert model["everyday"]["outcomes"]["eeg_alone"]["messages"]["estimate"] == pytest.approx(75.0)
    assert model["everyday"]["outcomes"]["whole_text"]["messages"]["minus_eeg_alone"]["estimate"] == pytest.approx(25.0)
    assert model["names"]["outcomes"]["whole_text"]["messages"]["estimate"] == pytest.approx(50.0)
    gain = digest["minus_ngram5_kn"]["other"]
    assert gain["everyday"]["estimate"] == 0.0 and gain["names"]["estimate"] == pytest.approx(-50.0)
    assert gain["average_of_kinds"]["estimate"] == pytest.approx(-12.5)
    assert set(digest["minus_ngram5_kn"]) == {"other"}


def test_a_weight_set_for_an_unseen_language_model_is_used_in_its_half_and_read_against_the_kept_one():
    rows = []
    for person, half in (("p0", "A"), ("p1", "B")):
        for kind in hm.KINDS:
            for setting, at_full in (("x", 1), ("y", 0)):              # full weight is right with x and wrong with y; the low weight the reverse
                for way, weight, exact in (("eeg_alone", 0.0, 0), ("whole_text", 0.2, 1 - at_full), ("whole_text", 1.0, at_full)):
                    rows.append(dict(setting=setting, kind=kind, person=person, half=half, way=way, weight=weight, exact=exact, messages=1))
    given = {"x": {"ncf_share_fitted": {"A": 0.8, "B": 0.21}, "fixed_weight": {"A": 0.22, "B": 0.22}},
             "y": {"ncf_share_fitted": {"A": 0.8, "B": 0.21}, "fixed_weight": {"A": 0.22, "B": 0.22}}}
    own = {"x": {"A": 1.0, "B": 1.0}, "y": {"A": 0.2, "B": 0.2}}
    out = hm.carried_weights(pd.DataFrame(rows), given, {"A": 0.2, "B": 0.2}, own, 50, np.random.default_rng(0))
    assert out["weight_used"]["x"]["ncf_share_fitted"] == {"A": 1.0, "B": 0.2} and out["weight_used"]["x"]["fixed_weight"] == {"A": 0.2, "B": 0.2}
    share = out["messages"]["x"]["ncf_share_fitted"]["everyday"]
    assert share["estimate"] == 50.0 and share["minus_weight_of_the_5gram"]["estimate"] == 50.0 and share["minus_eeg_alone"]["estimate"] == 50.0
    assert "minus_ncf_share_fitted" not in share and out["messages"]["x"]["fixed_weight"]["names"]["minus_ncf_share_fitted"]["estimate"] == -50.0
    assert out["messages"]["y"]["ncf_share_fitted"]["everyday"]["minus_weight_of_the_5gram"]["estimate"] == -50.0
    assert out["messages"]["all"]["ncf_share_fitted"]["average_of_kinds"]["minus_weight_of_the_5gram"]["estimate"] == 0.0     # x gains what y loses
    assert all(out["messages"][m]["own_best_weight"]["everyday"]["estimate"] == 100.0 for m in "xy")


def test_people_weigh_equally(typed):
    p = hm.People(typed, 200, np.random.default_rng(0))
    values = p.rates("eeg_alone", 0.0, "messages")
    assert values.tolist() == [50.0, 100.0] and p.summary(values)["estimate"] == 75.0
    assert p.summary(values)["ci_low"] >= 50.0 and p.summary(values)["ci_high"] <= 100.0
    share = p.bits("whole_text", 1.0)
    rows = typed[typed["way"] == "whole_text"].groupby("person")[["letters", "neural_bits", "prior_bits"]].sum()
    per_letter = rows.div(rows["letters"], axis=0).mean()
    assert share["share"]["estimate"] == pytest.approx(per_letter["prior_bits"] / (per_letter["prior_bits"] + per_letter["neural_bits"]))


def weighed(kind, person, half, message, exact, **more):
    """One message typed at the weights .2 and 1; every value is a pair."""
    row = dict(way="whole_text", setting="s", letters=10, changed=(0, 2), prior_bits=(1.0, 6.0), neural_bits=(9.0, 14.0),
               shared_bits=(5.0, 5.0), probability=(0.5, 0.9), exact=exact)
    row.update(more)
    pick = [{k: (v[i] if isinstance(v, tuple) else v) for k, v in row.items()} for i in range(2)]
    return [dict(kind=kind, person=person, half=half, message=message, weight=w, **r) for w, r in zip((0.2, 1.0), pick)]


def test_rules_that_choose_the_weight_are_scored_against_the_best_weight_of_the_other_half():
    rows = []
    for half, people in (("A", "ab"), ("B", "cd")):
        for person in people:
            for kind in hm.KINDS:
                # the high weight is right for everyday text only, and only there it shares more bits
                right = (0, 1) if kind == "everyday" else (1, 0)
                shared = (2.0, 8.0) if kind == "everyday" else (3.0, -4.0)
                rows += weighed(kind, person, half, 0, right, shared_bits=shared)
    out = hm.choosing_the_weight(pd.DataFrame(rows), 100, np.random.default_rng(0))
    assert out["learned_in_the_other_half"]["A"]["fixed"] == out["learned_in_the_other_half"]["B"]["fixed"] == 0.2
    assert out["messages"]["fixed"]["estimate"] == 75.0 and out["messages"]["most_shared_bits"]["estimate"] == 100.0
    assert out["minus_fixed"]["most_shared_bits_per_message"]["estimate"] == 25.0
    assert out["messages"]["most_certain_text"]["estimate"] == 25.0  # certainty always prefers the high weight
    # the share cannot tell the kinds apart here, so its best level gives everybody the low weight
    assert out["minus_fixed"]["ncf_share"]["estimate"] == 0.0 and out["minus_fixed"]["ncf_share"]["half_A"] == 0.0


def test_share_across_spellers_reads_each_half_and_ranks_the_spellers():
    rows = []
    for half, people in (("A", "abc"), ("B", "de")):
        for n, share in enumerate((0.1, 0.3, 0.6)):
            for person in people:
                bits = dict(prior_bits=10 * share, neural_bits=10 * (1 - share), prior_true_bits=10 * share, neural_true_bits=10 * (1 - share))
                for way in ("whole_text", "letter_by_letter"):
                    rows.append(dict({k: 0.0 for k in hm.SUMS}, setting=f"speller|x|{n}|5", half=half, person=person, way=way, letters=10.0,
                                     changed=3.0 - n, confidence=5.0, fused_entropy=1.0 + n, **bits))
    out = hm.share_across_spellers(pd.DataFrame(rows), 20, np.random.default_rng(0))
    assert out["A"]["people"] == 3 and out["B"]["people"] == 2 and out["A"]["spellers"] == 3
    assert out["A"]["mean_error"] == pytest.approx(0, abs=1e-12) and out["A"]["true_share_range"] == pytest.approx([0.1, 0.6])
    assert out["B"]["rank"]["ncf_share"] == pytest.approx(1) and out["B"]["rank"]["disagreement"] == pytest.approx(-1)


def test_helps_or_hurts_separates_samples_by_the_net_change():
    rows = []
    for kind, net, shared in (("everyday", 2, 9.0), ("random", -2, -5.0)):
        for person in "ab":
            for message in range(6):
                common = dict(kind=kind, person=person, message=message, letters=10, confidence=5.0, setting="s")
                rows.append(dict(common, way="eeg_alone", weight=0.0, right=6, changed=0, prior_bits=0, neural_bits=0, shared_bits=0, fused_entropy=0))
                rows.append(dict(common, way="letter_by_letter", weight=1.0, right=6 + net, changed=3, prior_bits=5.0, neural_bits=5.0, shared_bits=shared, fused_entropy=1.0))
    out = hm.helps_or_hurts(pd.DataFrame(rows), 20, np.random.default_rng(0))
    assert out["helped"] == out["hurt"] == 50.0 and out["measures"]["shared_bits"]["auc"]["estimate"] == 1.0
    assert out["measures"]["shared_bits"]["higher_when_helped"] and out["measures"]["ncf_share"]["auc"]["estimate"] == 0.5


def test_every_outcome_is_a_ratio_of_stored_sums():
    assert set(hm.OUTCOMES) >= {"messages", "words", "word_error_rate", "lost_letters"}
    assert all(k in hm.SUMS for pair in (*hm.OUTCOMES.values(), *hm.RECORDINGS.values()) for k in pair)


def test_letter_sets_split_messages_within_people_and_keep_the_draws_of_a_text_together():
    texts = [np.array([i // 6, i % 6] * 5) for i in range(20)]
    targets = np.concatenate([t for _ in "ab" for _ in range(2) for t in texts])      # each person types every text twice
    messages = [np.arange(i, i + 10) for i in range(0, 800, 10)]
    cells = Cells(np.repeat(["a", "b"], 400), targets, messages, targets, targets)
    sets = sl.letter_sets(cells, np.random.default_rng(0))
    assert not (sets[0] & sets[1]).any() and (sets[0] | sets[1]).all()
    for person in "ab":
        own = cells.people == person
        assert sets[0][own].sum() == sets[1][own].sum() == 200
        assert [int(s[own].sum()) for s in sets[2:]] == [25, 50, 100, 200]
        mine = [m for m in messages if cells.people[m[0]] == person]
        sides = {}
        for m in mine:
            sides.setdefault(tuple(targets[m]), set()).add(bool(sets[0][m[0]]))
        assert all(len(side) == 1 for side in sides.values())
        early = [tuple(targets[m]) for m in mine if sets[4][m[0]]]
        assert len(early) == len(set(early)) == 10                                    # the first 100 letters repeat no text
    assert all((s <= sets[0]).all() for s in sets[2:])


def spellers(slope, rng, people=6):
    """Rates [speller, weight, set, participant, measure] in which loss grows with the weight at a speller's own slope."""
    out = np.zeros((len(slope), len(sl.WEIGHTS), 6, people, len(MEASURES)))
    w = sl.WEIGHTS[None, :, None, None]
    s = np.asarray(slope)[:, None, None, None]
    for name, value in dict(prior_bits=0.5 * w * s, neural_bits=4.0, harm=0.05 * w * s, changed=0.05 * w, fused_entropy=1.0 - 0.3 * w,
                            neural_entropy=2.0, prior_entropy=3.0, neural_top=0.8, neural_correct=0.7, correct=0.7 + 0.1 * w - 0.05 * w * s,
                            letters=1.0).items():
        out[..., MEASURES.index(name)] = np.broadcast_to(value, out.shape[:-1])
    return out


def test_one_level_evens_the_loss_when_the_dial_follows_it():
    rng = np.random.default_rng(0)
    learn, use = spellers([0.6, 0.8, 1.0, 1.3], rng), spellers([0.5, 0.9, 1.2, 1.6], rng)
    level = sl.rules(sl.read_curves(learn))
    table = sl.table_of([(sl.read_curves(use), level)])
    at = sl.AIMS.index(0.02)
    assert table["ncf_share"][at]["sd"] < 0.001 < table["fixed_weight"][at]["sd"]
    assert table["ncf_share"][at]["mean"] == pytest.approx(0.02, abs=0.002) and table["true_letters"][at]["mean"] == pytest.approx(0.02, abs=0.002)
    persons = sl.pooled_people([sl.by_participant(use, sl.read_curves(learn), level)], 50, rng)
    assert persons["25"]["ncf_share"]["pairs"] == 4 * 6 and persons["25"]["ncf_share"]["above_5_percent_minus_ncf"]["estimate"] == 0.0
