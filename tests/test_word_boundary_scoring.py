"""Word-boundary scoring as the GPU session consumes it: ``free_composition.reference_prior_batch_fn``
with and without ``word_boundary_aware``, on a mocked causal model, and the seeding of a run's prior
cache from caches scored under either projection.

The scorer itself (an empty context, a context of spaces only and one ending in two
spaces each strip exactly one trailing space and give 36 probabilities) is pinned by
``tests/test_priors_word_boundary.py::test_empty_space_only_and_double_space_contexts_strip_exactly_one_space``
and ``::test_only_one_trailing_space_is_stripped``. The tests here add the same contexts through the
batch function the closed-loop run calls, and the 20-context equality of the two projections for
contexts that do not end in a space.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from authorship.grid import SYMBOLS
from authorship.replay import PriorCache

N = len(SYMBOLS)
MODEL = "Qwen/Qwen2.5-32B"
COMMIT = "1818d35814b8319459f4bd55ed1ac8709630f003"

# lower-case pieces (the scorer lower-cases the context); single characters cover any text over them
VOCAB = [
    "<bos>", "i", "n", "e", "d", "t", "o", "g", "5", " ", "  ",
    " need", " to", " go", " get", " t", " g", " n", " i", " 5", "go", "ne", "ed", "to",
]


def _script():
    from scripts import free_composition

    return free_composition


class GreedyTokenizer:
    """Token id i decodes to ``VOCAB[i]``; encoding is greedy longest match."""

    bos_token_id = 0
    eos_token_id = 0

    def decode(self, ids):
        return "".join(VOCAB[int(i)] for i in ids)

    def encode(self, text, add_special_tokens=True):
        tokens, i = [], 0
        while i < len(text):
            for length in range(min(6, len(text) - i), 0, -1):
                piece = text[i : i + length]
                if piece in VOCAB:
                    tokens.append(VOCAB.index(piece))
                    i += length
                    break
            else:
                raise ValueError(f"no piece covers {text[i:]!r}")
        return tokens


class HashedCausalModel:
    """Next-token logits at each position drawn from a generator seeded by the token ids up to it, so
    every prefix has its own non-uniform distribution. Records each input."""

    def __init__(self):
        import torch

        self._torch = torch
        self.inputs = []
        self._embeddings = type("Embeddings", (), {"weight": torch.zeros((len(VOCAB), 2))})()

    def get_output_embeddings(self):
        return self._embeddings

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask=None, **kwargs):
        ids = [int(x) for x in input_ids[0].tolist()]
        self.inputs.append(tuple(ids))
        rows = []
        for position in range(len(ids)):
            seed = zlib.crc32(np.asarray(ids[: position + 1], dtype=np.int64).tobytes())
            rows.append(np.random.default_rng(seed).normal(scale=2.0, size=len(VOCAB)))
        logits = self._torch.tensor(np.stack(rows)[None, :, :], dtype=self._torch.float32)
        return type("Output", (), {"logits": logits})()


def _batch_functions(monkeypatch):
    """The reference prior's batch function with each projection, on the mocked model."""
    torch = pytest.importorskip("torch")  # noqa: F841
    transformers = pytest.importorskip("transformers")
    module = _script()  # puts scripts/ on the path, where the scorer's snapshot helper lives
    import remote.score_contexts as score_contexts

    models = []

    def load_model(*args, **kwargs):
        models.append(HashedCausalModel())
        return models[-1]

    monkeypatch.setattr(score_contexts, "resolve_snapshot", lambda model, revision: ("snapshot-folder", COMMIT))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: GreedyTokenizer()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(load_model))
    first, first_meta = module.reference_prior_batch_fn(MODEL, COMMIT, "cpu", "float16")
    aware, aware_meta = module.reference_prior_batch_fn(MODEL, COMMIT, "cpu", "float16", word_boundary_aware=True)
    return (first, first_meta), (aware, aware_meta), models


# 20 contexts that do not end in a space, as the replay writes them (upper case)
WITHOUT_TRAILING_SPACE = [
    "", "I", "I NEED", "I NEED TO", "I NEED TO GO", "I NEED TO GET", "GO", "NE", "NEED", "TO",
    "GET", "I NE", "I NEED TO G", "I NEED T", "GO TO", "TOO", "E", "T", "I GO 5", "I GET TO GO",
]


def test_wb_equals_first_character_scoring_without_trailing_space(monkeypatch):
    (first, first_meta), (aware, aware_meta), models = _batch_functions(monkeypatch)
    assert len(WITHOUT_TRAILING_SPACE) == 20 and not any(c.endswith(" ") for c in WITHOUT_TRAILING_SPACE)
    plain = first(WITHOUT_TRAILING_SPACE)
    boundary = aware(WITHOUT_TRAILING_SPACE)
    assert plain.shape == boundary.shape == (20, N)
    np.testing.assert_array_equal(boundary, plain)  # bitwise: the same prefix-locked call
    # the check means something: the mocked model gives the contexts distinct priors
    assert len({row.tobytes() for row in plain}) == 20
    # the same model input for each of them, under both projections
    assert models[0].inputs == models[1].inputs
    # with a trailing space the projections part: the word-boundary rule scores those contexts
    spaced = [context + " " for context in WITHOUT_TRAILING_SPACE[1:]]
    parted = ~np.all(np.isclose(aware(spaced), first(spaced), atol=1e-9), axis=1)
    assert parted.sum() == len(spaced)
    # the two metas differ by the rule's key only
    assert aware_meta == dict(first_meta, word_boundary_aware=True)
    assert first_meta == {"prior": MODEL, "checkpoint_revision": COMMIT, "device": "cpu", "dtype": "float16"}


def test_wb_scoring_handles_empty_and_space_only_contexts(monkeypatch):
    """Through the batch function: every edge context gives 36 probabilities; the empty
    context is scored as before; a lone space and two spaces are scored by the word-boundary rule."""
    (first, _), (aware, _), models = _batch_functions(monkeypatch)
    edges = ["", " ", "  ", "I NEED  "]
    rows = aware(edges)
    assert rows.shape == (4, N)
    assert np.isfinite(rows).all() and (rows >= 0).all()
    np.testing.assert_allclose(rows.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(rows[0], first([""])[0])
    for k, context in enumerate(edges[1:], start=1):
        assert not np.allclose(rows[k], first([context])[0], atol=1e-9), context


def test_wb_strips_exactly_one_trailing_space(monkeypatch):
    """A context ending in two spaces is scored on the context less one space, read one token ahead
    on the bare space: the model sees ``bos + encode(context[:-1]) + [bare space]``, never the text with
    both spaces removed."""
    (_, _), (aware, _), models = _batch_functions(monkeypatch)
    tokenizer = GreedyTokenizer()
    space = VOCAB.index(" ")
    for context in ("I NEED  ", "  ", " "):
        models[1].inputs.clear()
        aware([context])
        stripped = context[:-1].lower()
        expected = tuple([0] + (tokenizer.encode(stripped) if stripped else []) + [space])
        assert models[1].inputs == [expected], context


# ---------------------------------------------------------------- seeding a run's prior cache


def _uniform(contexts):
    return np.full((len(contexts), N), 1.0 / N)


def _by_length(contexts):
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[(len(context) * 5) % N] += 3.0
        rows.append(weights / weights.sum())
    return np.stack(rows)


def _shifted(contexts):
    return np.roll(_by_length(contexts), 1, axis=1)


def _save(module, path, fn, contexts, meta):
    cache = PriorCache(fn)
    cache(list(contexts))
    module.save_prior_cache(path, cache, meta)
    return cache.cache


def test_seed_takes_space_endings_only_from_a_cache_of_the_run_projection(tmp_path):
    """Contexts that do not end in a space are scored identically under both projections, so any cache
    of the prior seeds them; a context ending in a space is seeded only from a cache scored with the
    run's own projection (the word-boundary scores of G1 for the word-boundary run)."""
    module = _script()
    base = {"prior": MODEL, "checkpoint_revision": COMMIT, "device": "mps", "dtype": "float16"}
    aware = dict(base, word_boundary_aware=True)
    first_path, boundary_path = tmp_path / "first.parquet", tmp_path / "boundary.parquet"
    first = _save(module, first_path, _by_length, ["", "H", "H ", "HE", "HE  "], base)
    # the word-boundary cache holds other values for contexts ending in a space (its own projection)
    boundary = _save(module, boundary_path, _shifted, ["H ", "HE  ", "HEL "], aware)
    _save(module, tmp_path / "more.parquet", _by_length, ["HEL", "HELP"], aware)

    # a word-boundary run: every context of the word-boundary caches, the first-character ones without spaces
    seeded = module.seed_prior_cache([first_path, boundary_path, tmp_path / "more.parquet"], aware)
    assert sorted(seeded) == ["", "H", "H ", "HE", "HE  ", "HEL", "HEL ", "HELP"]
    for context in ("H ", "HE  ", "HEL "):
        np.testing.assert_array_equal(seeded[context], boundary[context])
    for context in ("", "H", "HE"):
        np.testing.assert_array_equal(seeded[context], first[context])

    # a first-character run: every context of its own projection, only those without a space from the other
    seeded = module.seed_prior_cache([first_path, boundary_path, tmp_path / "more.parquet"], base)
    assert sorted(seeded) == ["", "H", "H ", "HE", "HE  ", "HEL", "HELP"]
    for context in ("H ", "HE  "):
        np.testing.assert_array_equal(seeded[context], first[context])

    # the existing behaviour stands: first-character caches alone seed a word-boundary run without spaces
    assert sorted(module.seed_prior_cache([first_path], aware)) == ["", "H", "HE"]
    assert sorted(module.seed_prior_cache([first_path], base)) == sorted(first)


def test_seed_refuses_another_prior_and_disagreeing_caches_across_projections(tmp_path):
    module = _script()
    base = {"prior": MODEL, "checkpoint_revision": COMMIT, "device": "mps", "dtype": "float16"}
    aware = dict(base, word_boundary_aware=True)
    _save(module, tmp_path / "first.parquet", _by_length, ["", "H", "H "], base)
    # another revision is another prior, under either projection
    _save(module, tmp_path / "other.parquet", _by_length, ["HE "], dict(aware, checkpoint_revision="abc"))
    for meta in (aware, base):
        with pytest.raises(SystemExit):
            module.seed_prior_cache([tmp_path / "first.parquet", tmp_path / "other.parquet"], meta)
    # a context without a trailing space must have one value whichever projection's cache it comes from
    _save(module, tmp_path / "boundary.parquet", _uniform, ["H"], aware)
    for meta in (aware, base):
        with pytest.raises(SystemExit, match="disagree"):
            module.seed_prior_cache([tmp_path / "first.parquet", tmp_path / "boundary.parquet"], meta)
    # but the two projections' values of a context ending in a space never meet: one of them is dropped
    _save(module, tmp_path / "space.parquet", _uniform, ["H "], aware)
    for meta in (aware, base):
        module.seed_prior_cache([tmp_path / "first.parquet", tmp_path / "space.parquet"], meta)
    with pytest.raises(SystemExit, match="not found"):
        module.seed_prior_cache([tmp_path / "missing.parquet"], aware)


def test_runs_seeded_from_both_projections_score_only_new_contexts(tmp_path):
    """End to end through ``run``, as the session chains G1, G2 and G3: a word-boundary run seeded with
    the first-character run's cache and with a word-boundary cache that holds every context it reaches
    scores nothing and writes the rows of the run that scored them; a first-character run seeded with
    its own projection's cache and the word-boundary run's cache scores nothing either."""
    import dataclasses
    import importlib

    import pandas as pd

    replay_tests = importlib.import_module("tests.test_replay")
    module = _script()
    base, aware_meta = {"prior": "toy_prior"}, {"prior": "toy_prior", "word_boundary_aware": True}
    first, targets = replay_tests._toy_run_config(
        module, tmp_path / "first", passes=2, policies=("none", "immediate"),
        temperatures={"neural": {"toy": 6.0}, "prior": {"toy_prior": 1.0}}, prior_meta=base,
    )
    module.run(first, targets=targets, prior_batch_fn=replay_tests._space_after_space_prior)
    first_cache = first.out_dir / "prior_cache__toy_prior.parquet"
    # the word-boundary run that scores what it reaches (G2 with only the first-character seeds)
    scored = dataclasses.replace(first, out_dir=tmp_path / "scored", prior_meta=aware_meta, seed_prior_caches=(first_cache,))
    asked = replay_tests.RecordingPrior(replay_tests._word_boundary_prior_fn)
    module.run(scored, targets=targets, prior_batch_fn=asked)
    scored_cache = scored.out_dir / "prior_cache__toy_prior.parquet"
    assert any(context.endswith(" ") for call in asked.calls for context in call)

    # seeded with both, the word-boundary run scores nothing and writes the same rows
    again = dataclasses.replace(scored, out_dir=tmp_path / "again", seed_prior_caches=(first_cache, scored_cache))
    silent = replay_tests.RecordingPrior(replay_tests._word_boundary_prior_fn)
    module.run(again, targets=targets, prior_batch_fn=silent)
    assert silent.calls == []
    names = sorted(path.name for path in scored.out_dir.glob("rows__*.parquet"))
    assert names and names == sorted(path.name for path in again.out_dir.glob("rows__*.parquet"))
    for name in names:
        pd.testing.assert_frame_equal(pd.read_parquet(again.out_dir / name), pd.read_parquet(scored.out_dir / name))
        assert module.read_settings(again.out_dir / name)["prior_contexts_scored"] == 0

    # the first-character run seeded with its own cache and the word-boundary run's: nothing scored
    first_again = dataclasses.replace(first, out_dir=tmp_path / "first_again", seed_prior_caches=(scored_cache, first_cache))
    silent = replay_tests.RecordingPrior(replay_tests._space_after_space_prior)
    module.run(first_again, targets=targets, prior_batch_fn=silent)
    assert silent.calls == []
    for name in sorted(path.name for path in first.out_dir.glob("rows__*.parquet")):
        pd.testing.assert_frame_equal(pd.read_parquet(first_again.out_dir / name), pd.read_parquet(first.out_dir / name))
