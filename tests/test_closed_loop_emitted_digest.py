"""The committed digests of the emitted-context closed-loop replay are internally consistent and tie to Table S60."""

import json
from pathlib import Path

import pytest

DIGESTS = Path(__file__).resolve().parents[1] / "results" / "digests"
NAMES = ("closed_loop_emitted_digest.json", "closed_loop_emitted_first_character_digest.json",
         "closed_loop_emitted_ngram_digest.json")


def _load(name):
    path = DIGESTS / name
    if not path.exists():
        pytest.skip(f"{name} not in results/digests")
    return json.loads(path.read_text())


@pytest.mark.parametrize("name", NAMES)
def test_the_change_block_is_emitted_minus_bridge_for_every_policy_and_contrast(name):
    d = _load(name)["results"]
    for part in ("policies", "contrasts"):
        for key, metrics in d["emitted"][part].items():
            for metric, block in metrics.items():
                change = d["emitted_minus_bridge"][part][key][metric]["estimate"]
                assert change == pytest.approx(block["estimate"] - d["bridge"][part][key][metric]["estimate"], abs=1e-9), (
                    name, key, metric)


@pytest.mark.parametrize("name", NAMES)
def test_the_run_is_clean_complete_and_on_the_replays_settings(name):
    d = _load(name)
    assert d["code_dirty"] is False and isinstance(d["code_sha"], str) and len(d["code_sha"]) == 40
    assert d["setting"]["bootstrap_replicates"] == 2000 and d["setting"]["max_attempts"] == 20
    assert d["setting"]["n_participants"] == 39 and d["setting"]["passes"] == [0, 1]
    assert set(d["cap_failures_characters"]) == {"emitted", "bridge"}
    # an attempt is read in a new context only after a wrong delivery, so no policy has one without a wrong delivery
    for policy, entry in d["divergence"].items():
        if policy == "participants_with_identical_values":
            continue
        assert (entry["messages_with_a_wrong_delivery"] == 0) == (entry["attempts_in_a_new_context"] == 0), policy
        assert entry["attempts_compared_with_the_bridge"] <= entry["attempts_in_a_new_context"]
        assert entry["attempts_with_a_different_symbol"] <= entry["attempts_compared_with_the_bridge"]
    contexts = d["emitted_contexts"]
    assert contexts["beyond_the_bridge_caches"] == contexts["scored_in_this_run"] + contexts["from_the_saved_cache"]
    assert contexts["requested"] >= contexts["beyond_the_bridge_caches"] - contexts["from_the_saved_cache"]


def test_the_bridge_block_of_the_word_boundary_run_is_table_s60():
    emitted = _load("closed_loop_emitted_digest.json")
    stored = json.loads((DIGESTS / "closed_loop_warning_digest.json").read_text())
    assert emitted["results"]["bridge"] == stored["results"]
    assert emitted["fold_choices"] == stored["fold_choices"]
    assert emitted["cap_failures_characters"]["bridge"] == stored["cap_failures_characters"]
    assert emitted["checks"]["bridge_equals_stored_closed_loop_digest"] is True
    assert emitted["checks"]["p1_path_counts_equal_stored_event_counts"] is True


@pytest.mark.parametrize("name", NAMES)
def test_policies_with_no_wrong_delivery_have_the_same_values_in_both_settings(name):
    d = _load(name)
    for policy, entry in d["divergence"].items():
        if policy == "participants_with_identical_values":
            continue
        if entry["messages_with_a_wrong_delivery"] == 0:
            same = d["divergence"]["participants_with_identical_values"][policy]
            assert same["participants_unchanged"] == same["participants"], policy
