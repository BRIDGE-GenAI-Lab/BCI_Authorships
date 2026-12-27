"""Sheets for readers of decoded messages."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reader_kit import ANSWERS, SHEET, WAYS, scores, sheets  # noqa: E402


def decoded(people=4, messages=6):
    rows = []
    for p in range(people):
        for m in range(messages):
            target = f"I NEED {p} {m}"
            rows.append({"person": f"p{p}", "message": p * messages + m, "target": target, "eeg_alone": target.replace("NEED", "NXED"),
                         "usual_fusion": target.replace("NEED", "FEED"), "whole_text": target if m % 2 else target.replace("NEED", "SEED")})
    return pd.DataFrame(rows)


def test_sheet_hides_the_condition():
    pages, key = sheets(decoded(), readers=6, per_person=3, seed=1)
    assert len(pages) == 6
    for page in pages.values():
        assert tuple(page.columns) == SHEET and not page[list(ANSWERS)].notna().to_numpy().any()
        assert not any(way in str(v) for v in page.astype(str).to_numpy().ravel() for way in WAYS)
        assert not page["wanted"].duplicated().any()  # nobody reads the same message twice
        assert (page["wanted"] != page["came_out"]).all()  # a message without an error needs no reader
    counts = key.groupby(["message", "way"])["reader"].nunique()
    assert len(counts) == 4 * 3 * 3 and (counts == 2).all()  # every version goes to two readers


def test_order_does_not_follow_the_condition():
    pages, key = sheets(decoded(10, 9), readers=3, per_person=9, seed=2)
    way = key[(key["reader"] == 1) & (key["item"] > 0)].sort_values("item")["way"].tolist()
    assert way != sorted(way) and len(set(way[:12])) == 3


def test_scores_return_the_known_rates_of_a_filled_toy_sheet():
    messages = decoded()
    pages, key = sheets(messages, readers=6, per_person=6, seed=3)
    for page in pages.values():  # readers call FEED fluent and wrong, SEED partly right, NXED kept but odd
        text = page["came_out"]
        page["meaning_kept"] = np.select([text.str.contains("FEED"), text.str.contains("SEED")], ["no", "partly"], "yes")
        page["reads_normally"] = np.where(text.str.contains("NXED"), "no", "yes")
    out = scores(pages, key, replicates=200, seed=0)
    assert out["ways"]["eeg_alone"]["kept"]["estimate"] == pytest.approx(100) and out["ways"]["eeg_alone"]["fluent_and_wrong"]["estimate"] == 0
    assert out["ways"]["usual_fusion"]["kept"]["estimate"] == 0 and out["ways"]["usual_fusion"]["fluent_and_wrong"]["estimate"] == pytest.approx(100)
    assert out["ways"]["whole_text"]["kept"]["estimate"] == pytest.approx(50) and out["ways"]["whole_text"]["partly_kept"]["estimate"] == pytest.approx(50)
    assert out["agreement"]["meaning_kept"] == {"items": 60, "same_answer": 100.0, "kappa": 1.0}


def test_an_unfilled_or_misspelt_answer_is_refused():
    pages, key = sheets(decoded(), readers=3, per_person=2, seed=4)
    with pytest.raises(ValueError, match="meaning_kept"):
        scores(pages, key, replicates=10, seed=0)
