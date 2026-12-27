"""What a person and a language model still understood in the decoded messages."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from message_reading import RATERS, TABLE, read  # noqa: E402
from reader_kit import WAYS  # noqa: E402


def table(people=5):
    """Three messages per person. The author understands NXED and not FEED, the language model neither; the last message has no error when decoded as a whole."""
    rows = []
    for p in range(people):
        for m in range(3):
            wanted = f"I NEED {p} {m}"
            for way, word in zip(WAYS, ("NXED", "FEED", "NEED" if m == 2 else "NXED")):
                exact = word == "NEED"
                rows.append({"person": f"p{p}", "message": 3 * p + m, "way": way, "wanted": wanted, "came_out": wanted.replace("NEED", word),
                             "author_reads_normally": "" if exact else "yes" if word == "FEED" else "no", "author_meaning_kept": "" if exact else "no" if word == "FEED" else "yes",
                             "language_model_reads_normally": "" if exact else "no", "language_model_meaning_kept": "" if exact else "no"})
    return pd.DataFrame(rows)


def test_each_rater_is_counted_alone():
    out = read(table(), replicates=50)
    rate = lambda rater, way, outcome: out["raters"][rater]["ways"][way][outcome]["estimate"]  # noqa: E731
    assert tuple(out["raters"]) == RATERS and (out["people"], out["messages"]) == (5, 15)
    assert rate("author", "eeg_alone", "kept") == pytest.approx(100) and rate("language_model", "eeg_alone", "kept") == 0
    assert rate("author", "usual_fusion", "fluent_and_wrong") == pytest.approx(100) and rate("language_model", "usual_fusion", "fluent_and_wrong") == 0
    assert rate("author", "whole_text", "kept") == pytest.approx(100) and rate("language_model", "whole_text", "kept") == pytest.approx(100 / 3)
    assert rate("author", "whole_text", "without_error") == rate("language_model", "whole_text", "without_error") == pytest.approx(100 / 3)


def test_whole_messages_are_also_compared_with_the_usual_fusion():
    node = read(table(), replicates=50)["raters"]["author"]["ways"]["whole_text"]["kept"]
    assert node["minus_usual_fusion"]["estimate"] == pytest.approx(100) and node["minus_eeg_alone"]["estimate"] == pytest.approx(0)


def test_agreement_counts_a_text_once():
    """NXED can come out of two ways of decoding; it was read once."""
    out = read(table(), replicates=10)["agreement"]["meaning_kept"]
    assert out["items"] == 5 * 3 * 2 and out["same_answer"] == pytest.approx(50)  # NXED: yes against no, FEED: no against no


def test_a_text_with_an_error_needs_an_answer_and_one_without_needs_none():
    given = table()
    given.loc[given["way"] == "usual_fusion", "author_meaning_kept"] = ""
    with pytest.raises(ValueError, match="author_meaning_kept"):
        read(given, replicates=10)
    given = table()
    given.loc[given["came_out"] == given["wanted"], "author_meaning_kept"] = "no"
    with pytest.raises(ValueError, match="without an error"):
        read(given, replicates=10)


def test_the_same_text_got_the_same_answer():
    given = table()
    first = given.index[(given["way"] == "whole_text") & (given["came_out"] != given["wanted"])][0]
    given.loc[first, "author_meaning_kept"] = "partly"  # the same text stands under the EEG alone with "yes"
    with pytest.raises(ValueError, match="two answers"):
        read(given, replicates=10)


def test_the_stored_table_holds_every_version_of_three_messages_per_participant():
    stored = pd.read_csv(TABLE, keep_default_na=False, comment="#")
    assert stored["person"].nunique() == 47 and (stored.groupby("person")["message"].nunique() == 3).all()
    assert (stored.groupby("message")["way"].apply(lambda w: sorted(w) == sorted(WAYS))).all()
    wrong = stored[stored["came_out"] != stored["wanted"]]
    assert len(wrong.drop_duplicates(["wanted", "came_out"])) == 253
    out = read(stored, replicates=20)
    assert all(np.isfinite(out["raters"][r]["ways"][w]["kept"]["estimate"]) for r in RATERS for w in WAYS)
