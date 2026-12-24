"""Tests for the word-boundary-aware projection of a causal language model's next-token
distribution onto the 36 grid symbols (a sensitivity analysis of the closed-loop replay).

A context that ends in a space is scored without that one space, and only the tokens that begin
with a space are projected, onto the character after that space; the bare space token is read
one token ahead. Every other context is scored exactly as ``prefix_locked_prior`` scores it.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.priors import (  # noqa: E402
    bare_space_token_id,
    build_space_led_projection,
    build_symbol_projection,
    prefix_locked_prior,
    word_boundary_prior,
)

N = len(SYMBOLS)

# token id -> decoded text; "go" + "es" continues the word, " " is the bare space token
VOCAB = ["<bos>", "go", " to", " the", " a", "es", " ", "  ", " .", "5", "t", "x", "o"]
ID = {text: index for index, text in enumerate(VOCAB)}


class ToyTokenizer:
    """Token id i decodes to ``vocab[i]``; encoding is greedy longest match, so a run of spaces at
    the end of a text becomes one whitespace token, as Qwen2.5's pre-tokenizer does."""

    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.bos_token_id = 0
        self.eos_token_id = 0
        self.encoded = []

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def encode(self, text, add_special_tokens=True):
        self.encoded.append(text)
        tokens, i = [], 0
        while i < len(text):
            for length in range(min(8, len(text) - i), 0, -1):
                piece = text[i : i + length]
                if piece in self.vocab:
                    tokens.append(self.vocab.index(piece))
                    i += length
                    break
            else:
                raise ValueError(f"no vocab entry covers {text[i:]!r}")
        return tokens


class PrefixModel:
    """A causal LM whose next-token probabilities at every position are looked up by the token
    ids up to that position (uniform for a prefix it does not know). Records each input."""

    def __init__(self, table):
        self.table = {tuple(key): np.asarray(value, dtype=float) for key, value in table.items()}
        self.inputs = []

    def __call__(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        ids = [int(x) for x in input_ids[0].tolist()]
        self.inputs.append(tuple(ids))
        logits = torch.zeros((batch, length, len(VOCAB)))
        for position in range(length):
            probabilities = self.table.get(tuple(ids[: position + 1]))
            if probabilities is not None:
                logits[0, position] = torch.log(torch.tensor(probabilities, dtype=torch.float32))
        return type("Output", (), {"logits": logits})()


# after "go": the next word, a continuation of "go", a bare space, two spaces, a space before "."
AFTER_GO = {" to": 0.40, " the": 0.20, " a": 0.10, "es": 0.15, " ": 0.05, "  ": 0.02, " .": 0.08}
# after "go" and a bare space: a digit (canonical), a word token (a second space), letters
AFTER_GO_SPACE = {"5": 0.5, " to": 0.3, "t": 0.1, "x": 0.1}


def _vector(mapping):
    values = np.zeros(len(VOCAB))
    for text, value in mapping.items():
        values[ID[text]] = value
    return values


def _toy(extra=None):
    tokenizer = ToyTokenizer(VOCAB)
    table = {
        (0,): _vector({"go": 0.7, "t": 0.2, "x": 0.1}),
        (0, ID["go"]): _vector(AFTER_GO),
        (0, ID["go"], ID[" "]): _vector(AFTER_GO_SPACE),
        (0, ID["go"], ID[" to"]): _vector({" the": 0.6, " a": 0.3, "o": 0.1}),
        (0, ID["x"]): _vector({"es": 0.5, " .": 0.5}),
    }
    table.update(extra or {})
    model = PrefixModel(table)
    projection = build_symbol_projection(tokenizer, len(VOCAB))
    space_led = build_space_led_projection(tokenizer, len(VOCAB))
    space_id = bare_space_token_id(tokenizer)
    tokenizer.encoded = []  # record only what scoring encodes
    return tokenizer, model, projection, space_led, space_id


def _score(context, tokenizer, model, projection, space_led, space_id):
    return word_boundary_prior(
        context, tokenizer, model, device="cpu", seed_ids=[0], projection=projection,
        space_led_projection=space_led, space_token_id=space_id,
    )


def _expected_after_go_space():
    """By hand: space-led tokens after "go" onto the character after their space, plus the bare
    space token's probability spread by the first character of the token after it."""
    mass = np.zeros(N)
    mass[symbol_index("T")] += AFTER_GO[" to"] + AFTER_GO[" the"]
    mass[symbol_index("A")] += AFTER_GO[" a"]
    mass[symbol_index(" ")] += AFTER_GO["  "]  # a second space inside the token
    bare = AFTER_GO[" "]
    mass[symbol_index("5")] += bare * AFTER_GO_SPACE["5"]
    mass[symbol_index(" ")] += bare * AFTER_GO_SPACE[" to"]
    mass[symbol_index("T")] += bare * AFTER_GO_SPACE["t"]
    mass[symbol_index("X")] += bare * AFTER_GO_SPACE["x"]
    # "es" continues the word and " ." has no grid character after its space: both excluded
    return mass


# ---------------------------------------------------------------- the projection


def test_space_led_projection_maps_the_character_after_the_space_with_the_existing_folding():
    tokenizer = ToyTokenizer(VOCAB + [" ı", " Ab", "  x"])
    space_led = build_space_led_projection(tokenizer, len(tokenizer.vocab))
    assert space_led.shape == (len(tokenizer.vocab), N)
    assert space_led[ID[" to"], symbol_index("T")] == 1.0
    assert space_led[ID[" the"], symbol_index("T")] == 1.0
    assert space_led[ID[" a"], symbol_index("A")] == 1.0
    assert space_led[ID["  "], symbol_index(" ")] == 1.0  # a second space stays a space
    for text in ("<bos>", "go", "es", "5", "t", " ", " ."):
        assert space_led[ID[text]].sum() == 0.0, text
    # every row folds the character after the space exactly as build_symbol_projection folds a
    # token's first character
    tails = ToyTokenizer([text[1:] if text.startswith(" ") and len(text) > 1 else "<bos>" for text in tokenizer.vocab])
    folded = build_symbol_projection(tails, len(tails.vocab))
    np.testing.assert_array_equal(space_led, folded)
    assert space_led[len(VOCAB), symbol_index("I")] == 1.0  # " ı" folds to I, as "ı" does
    assert space_led[len(VOCAB) + 2, symbol_index(" ")] == 1.0


def test_bare_space_token_is_the_single_token_of_a_space():
    assert bare_space_token_id(ToyTokenizer(VOCAB)) == ID[" "]
    # a space that encodes to two tokens, or to a token that does not decode to a space: none
    split = ToyTokenizer(["<bos>", "x", " x"])
    split.encode = lambda text, add_special_tokens=True: [1, 1]
    assert bare_space_token_id(split) is None
    other = ToyTokenizer(["<bos>", "x", " x"])
    other.encode = lambda text, add_special_tokens=True: [2]
    assert bare_space_token_id(other) is None


# ---------------------------------------------------------------- the prior


def test_word_boundary_prior_on_a_toy_tokenizer():
    tokenizer, model, projection, space_led, space_id = _toy()
    result = _score("go ", tokenizer, model, projection, space_led, space_id)
    expected = _expected_after_go_space()
    np.testing.assert_allclose(result, expected / expected.sum(), atol=1e-6)
    # one forward pass on the context without its space plus the bare space token
    assert model.inputs == [(0, ID["go"], ID[" "])]
    assert tokenizer.encoded == ["go"]
    # the prefix-locked prior of the same context reads the token after a bare space instead:
    # mostly a digit and a second space
    plain = prefix_locked_prior("go ", tokenizer, model, device="cpu", seed_ids=[0], projection=projection)
    assert SYMBOLS[int(np.argmax(plain))] == "5" and plain[symbol_index(" ")] == pytest.approx(0.3, abs=1e-6)
    assert SYMBOLS[int(np.argmax(result))] == "T"


def test_contexts_without_a_trailing_space_are_scored_exactly_as_before():
    tokenizer, model, projection, space_led, space_id = _toy()
    for context in ("", "go", "go to", "GO"):
        before = prefix_locked_prior(context, tokenizer, model, device="cpu", seed_ids=[0], projection=projection)
        after = _score(context, tokenizer, model, projection, space_led, space_id)
        assert np.array_equal(before, after), context


def test_word_boundary_prior_renormalises_over_the_tokens_it_keeps():
    tokenizer, model, projection, space_led, space_id = _toy()
    result = _score("go ", tokenizer, model, projection, space_led, space_id)
    assert result.shape == (N,)
    assert result.sum() == pytest.approx(1.0, abs=1e-12)
    expected = _expected_after_go_space()
    # the kept mass is 0.77 of the next-token distribution; every kept symbol is scaled by 1 / 0.77
    assert expected.sum() == pytest.approx(0.77)
    np.testing.assert_allclose(result[expected > 0] * 0.77, expected[expected > 0], atol=1e-6)
    assert (result[expected == 0] == 0).all()
    # a context whose kept mass is zero falls back to the uniform prior, as prefix_locked_prior does
    empty = _score("x ", tokenizer, model, projection, space_led, space_id)
    np.testing.assert_allclose(empty, np.full(N, 1.0 / N))


def test_tokens_continuing_the_previous_word_are_excluded():
    tokenizer, model, projection, space_led, space_id = _toy()
    base = _score("go ", tokenizer, model, projection, space_led, space_id)
    for text in ("es", " ."):
        heavier = dict(AFTER_GO)
        heavier[text] = 5.0  # far more mass on a token the rule leaves out
        shifted = _toy({(0, ID["go"]): _vector(heavier)})
        np.testing.assert_allclose(_score("go ", *shifted), base, atol=1e-6)
        # the prefix-locked prior of "go" itself moves: its projection keeps both tokens
        assert not np.allclose(
            prefix_locked_prior("go", shifted[0], shifted[1], device="cpu", seed_ids=[0], projection=shifted[2]),
            prefix_locked_prior("go", tokenizer, model, device="cpu", seed_ids=[0], projection=projection),
            atol=1e-3,
        )


def test_only_one_trailing_space_is_stripped():
    """Several trailing spaces: one is removed and the rest stay in the scored context, encoded as
    the primary scorer encodes them, so the next token is the space-led word token that the
    tokenizer gives text with that many spaces."""
    tokenizer, model, projection, space_led, space_id = _toy()
    result = _score("go  ", tokenizer, model, projection, space_led, space_id)
    # "go " is encoded as go + bare space; after it the only space-led token is " to"
    assert tokenizer.encoded == ["go "]
    assert model.inputs == [(0, ID["go"], ID[" "], ID[" "])]
    expected = np.zeros(N)
    expected[symbol_index("T")] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_word_boundary_prior_without_a_bare_space_token_reads_no_token_ahead():
    tokenizer, model, projection, space_led, _ = _toy()
    result = _score("go ", tokenizer, model, projection, space_led, None)
    assert model.inputs == [(0, ID["go"])]
    expected = np.zeros(N)
    expected[symbol_index("T")] = 0.60
    expected[symbol_index("A")] = 0.10
    expected[symbol_index(" ")] = 0.02
    np.testing.assert_allclose(result, expected / expected.sum(), atol=1e-6)


def test_word_boundary_prior_refuses_a_frame_after_the_context():
    tokenizer, model, projection, space_led, space_id = _toy()
    with pytest.raises(ValueError, match="ends with"):
        word_boundary_prior(
            "go ", tokenizer, model, device="cpu", seed_ids=[0], projection=projection,
            space_led_projection=space_led, space_token_id=space_id, frame="{prefix} said",
        )


# ---------------------------------------------------------------- TransformerPrior


class _ToyCausalModel(PrefixModel):
    def __init__(self, table):
        super().__init__(table)
        weight = torch.zeros((len(VOCAB), 2))
        self._embeddings = type("Embeddings", (), {"weight": weight})()

    def get_output_embeddings(self):
        return self._embeddings

    def to(self, device):
        return self

    def eval(self):
        return self


def _transformer_prior(monkeypatch, **options):
    import transformers

    from authorship.priors import TransformerPrior

    tokenizer, model, *_ = _toy()
    causal = _ToyCausalModel(model.table)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: tokenizer))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(lambda *a, **k: causal))
    return TransformerPrior("toy", device="cpu", **options), tokenizer, causal


def test_transformer_prior_scores_word_boundaries_only_when_asked(monkeypatch):
    plain, tokenizer, model = _transformer_prior(monkeypatch)
    aware, _, _ = _transformer_prior(monkeypatch, word_boundary_aware=True)
    assert plain.word_boundary_aware is False and aware.word_boundary_aware is True
    projection = build_symbol_projection(tokenizer, len(VOCAB))
    space_led = build_space_led_projection(tokenizer, len(VOCAB))
    # a context ending in a space: the default keeps the prefix-locked prior
    np.testing.assert_array_equal(
        plain.prior("go "), prefix_locked_prior("go ", tokenizer, model, "cpu", [0], projection)
    )
    np.testing.assert_array_equal(aware.prior("go "), _score("go ", tokenizer, model, projection, space_led, ID[" "]))
    # every other context is scored identically by both
    contexts = ["", "go", "go to"]
    np.testing.assert_array_equal(plain.priors(contexts), aware.priors(contexts))
    with pytest.raises(ValueError, match="ends with"):
        _transformer_prior(monkeypatch, word_boundary_aware=True, frame="{prefix} said")


def test_empty_space_only_and_double_space_contexts_strip_exactly_one_space():
    """The empty context has no trailing space and is scored as before; a context of spaces only
    and one ending in two spaces each lose exactly one trailing space; all give 36 probabilities."""
    tokenizer, model, projection, space_led, space_id = _toy()
    empty = _score("", tokenizer, model, projection, space_led, space_id)
    np.testing.assert_array_equal(empty, prefix_locked_prior("", tokenizer, model, "cpu", [0], projection))
    for context, encoded, scored in (
        (" ", [], (0, ID[" "])),
        ("  ", [" "], (0, ID[" "], ID[" "])),
        ("go  ", ["go "], (0, ID["go"], ID[" "], ID[" "])),
    ):
        tokenizer.encoded, model.inputs = [], []
        result = _score(context, tokenizer, model, projection, space_led, space_id)
        assert result.shape == (N,) and np.isfinite(result).all() and (result >= 0).all()
        assert result.sum() == pytest.approx(1.0, abs=1e-12)
        assert tokenizer.encoded == encoded, context
        assert model.inputs == [scored], context


def test_first_character_prior_is_the_replay_scorer_from_either_instance(monkeypatch):
    """One loaded model gives both projections: ``first_character_prior`` is the prefix-locked
    first-character prior whether or not the instance is word-boundary-aware, and for a context not
    ending in a space it is the same value as ``prior`` (one forward pass, shared)."""
    plain, tokenizer, model = _transformer_prior(monkeypatch)
    aware, _, aware_model = _transformer_prior(monkeypatch, word_boundary_aware=True)
    for context in ("go ", "go  ", " ", "", "go", "go to"):
        np.testing.assert_array_equal(aware.first_character_prior(context), plain.prior(context))
        np.testing.assert_array_equal(plain.first_character_prior(context), plain.prior(context))
    assert not np.array_equal(aware.first_character_prior("go "), aware.prior("go "))
    aware_model.inputs.clear()
    aware.prior("go to")
    aware.first_character_prior("go to")
    assert aware_model.inputs == []  # both read the value already scored for "go to"
