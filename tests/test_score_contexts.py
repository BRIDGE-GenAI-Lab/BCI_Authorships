import json
from pathlib import Path

import pandas as pd

from scripts.remote import score_contexts


def test_score_contexts_defaults_to_float16():
    arguments = score_contexts.build_parser().parse_args(
        ["--model", "m", "--contexts", "c.json", "--out", "o.parquet"]
    )
    assert arguments.dtype == "float16"
    assert arguments.device == "mps"
    assert "--dtype float16" in score_contexts.__doc__
    assert "bfloat16" not in score_contexts.__doc__


def test_read_contexts_keeps_spaces_and_empty_contexts(tmp_path: Path):
    text = tmp_path / "contexts.txt"
    text.write_bytes(b"HELLO \n\n  AB\r\nZ")
    assert score_contexts.read_contexts(text) == ["HELLO ", "", "  AB", "Z"]
    as_json = tmp_path / "contexts.json"
    as_json.write_text(json.dumps(["A ", ""]))
    assert score_contexts.read_contexts(as_json) == ["A ", ""]
    as_parquet = tmp_path / "contexts.parquet"
    pd.DataFrame({"context_prefix": ["Q", " "]}).to_parquet(as_parquet)
    assert score_contexts.read_contexts(as_parquet) == ["Q", " "]
