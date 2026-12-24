"""Group means and comparisons of the archived-choice script on small constructed tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import archived_choice_share as script  # noqa: E402
from authorship.archived_choice import choice_posterior  # noqa: E402


def test_a_weaker_choice_gives_the_prior_a_larger_share_and_a_bare_choice_is_rarely_overturned():
    targets = np.array([0, 1, 2, 3])
    prior = np.full((4, 36), 0.5 / 35)
    prior[np.arange(4), targets] = 0.5
    weak, strong = (script.row_values(choice_posterior(targets, np.full(4, a)), prior, targets) for a in (0.6, 0.95))
    assert (weak["prior_share"] > strong["prior_share"]).all()
    assert strong["gain"].tolist() == [0.0] * 4 and not strong["changed"].any()
    # one doubtful choice of a wrong symbol, and a prior that is sure of the target
    prior = np.full((1, 36), 0.001 / 35)
    prior[0, 4] = 0.999
    rescued = script.row_values(choice_posterior([7], [0.6]), prior, np.array([4]))
    assert rescued["rescue"].tolist() == [True] and rescued["gain"].tolist() == [1.0]


def test_group_means_weigh_participants_equally_and_follow_the_draws():
    people = np.array(["a", "a", "a", "b", "c"])
    values = {k: np.zeros(5) for k in (*script.RATES, *script.BITS)}
    values["prior_share"] = np.array([0.1, 0.1, 0.1, 0.5, 0.9])
    values["prior"], values["neural"] = np.array([1.0, 1, 1, 3, 5]), np.array([3.0, 3, 3, 1, 5])
    mask = np.array([True, True, True, True, False])
    out = script.group_means(values, people, mask, np.array([[1.0, 1, 1], [2, 0, 1], [0, 3, 0]]))
    assert out["prior_share"] == pytest.approx([30.0, 10.0, 50.0])  # c has no selection in the group
    assert out["share"] == pytest.approx([100 * 2 / 4, 100 * 1 / 4, 100 * 3 / 4])


def test_rank_agreement_reads_participants_in_order():
    a = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
    out = script.rank_agreement(a, a * 2, np.random.default_rng(0), 50)
    assert out["estimate"] == pytest.approx(1.0) and out["participants"] == 4 and out["mean_absolute_difference"] == pytest.approx(2.5)


def test_choices_minus_posterior_is_paired_and_averaged_over_decoders():
    posterior = {"a": np.array([4.0, 3.0, 5.0]), "b": np.array([6.0, 6.0, 6.0])}
    choices = {"a": np.array([6.0, 5.0, 7.0]), "b": np.array([7.0, 6.0, 8.0])}
    out = script.only_the_choices(posterior, choices)
    assert out["a"]["choices_minus_posterior"]["ci_low"] == out["a"]["choices_minus_posterior"]["ci_high"] == 2.0   # the same shift in every draw
    assert out["mean_of_the_decoders"]["estimate"] == 1.5
