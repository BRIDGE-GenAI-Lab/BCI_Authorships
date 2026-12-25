"""The forecast in typed text: one trust after right text, another after an error, both found without targets."""
import numpy as np
import pytest

from authorship.audit import FACE_VALUE, GRID, letter_terms, powered, read
from authorship.audit_text import RECOVERY, Readers, fitted, followed, letters_of, order_of, tables

K = 36


def softmax(logs):
    q = np.exp(logs - logs.max(-1, keepdims=True))
    return q / q.sum(-1, keepdims=True)


def typed(n_messages, length, rng, recovery=0.25, separation=2.0):
    """Messages whose targets follow the model after right text and are drawn at random after an error."""
    n = n_messages * length
    p, q, target = softmax(rng.normal(0, 2.5, (n, K))), np.zeros((n, K)), np.zeros(n, int)
    output, messages = np.zeros(n, int), [np.arange(i, i + length) for i in range(0, n, length)]
    for m in messages:
        right = True
        for i in m:
            target[i] = rng.choice(K, p=p[i]) if right else rng.integers(K)
            score = rng.normal(0, 1, K)
            score[target[i]] += separation
            q[i] = softmax(separation * score)
            output[i] = (q[i] * p[i]).argmax()
            hit = output[i] == target[i]
            right = hit and (right or rng.random() < recovery)
    return q, p, target, output, messages


def everything(q, p, output, messages):
    return tables(letters_of(q, powered(np.log2(p)), output, q.argmax(1)), K, order_of(messages))


def everybody(t):
    """One group that holds all letters: (fitted trusts and recovery, [shared bits, rescues, captures])."""
    n = len(t.mass)
    x, found = fitted(t, np.full((1, n), 1 / n), np.ones((1, 1)))
    return x[0], found[0]


def test_reading_order_goes_position_by_position():
    order = order_of([np.array([0, 1]), np.array([2, 3, 4, 5]), np.array([6]), np.array([7, 8])])
    blocks = [order.letters[a:b].tolist() for a, b in order.blocks]
    assert blocks == [[2, 0, 7, 6], [3, 1, 8], [4], [5]]  # the k-th entry of every block belongs to the same message


def test_tables_equal_the_terms_of_single_letters():
    q, p, _, output, messages = typed(20, 5, np.random.default_rng(0))
    t = everything(q, p, output, messages)
    terms = letter_terms(q, powered(np.log2(p)), output, q.argmax(1))[t.order.letters]
    assert t.symbols == K and np.allclose(np.log2(K * t.mass), terms[..., 0], atol=1e-5)
    assert np.allclose(t.output / t.mass * t.changed[:, None], terms[..., 1], atol=1e-6) and np.allclose(t.own / t.mass * t.changed[:, None], terms[..., 2], atol=1e-6)


def test_equal_trusts_give_the_reading_with_one():
    q, p, _, output, messages = typed(20, 6, np.random.default_rng(1))
    t = everything(q, p, output, messages)
    terms = letter_terms(q, powered(np.log2(p)), output, q.argmax(1))[t.order.letters]
    for x, r in ((FACE_VALUE, 0), (7, 3)):
        assert np.allclose(np.column_stack(followed(t, x, x, r, changes=True)), terms[:, x], atol=1e-5)


def test_candidates_side_by_side_are_the_single_ones():
    q, p, _, output, messages = typed(30, 7, np.random.default_rng(7))
    t = everything(q, p, output, messages)
    one = followed(t, 20, 11, 2)[:, 0]
    assert followed(t, None, 11, 2).shape == (210, len(GRID)) and followed(t, 20, 11, None).shape == (210, len(RECOVERY))
    for x, k in ((followed(t, None, 11, 2), 20), (followed(t, 20, None, 2), 11), (followed(t, 20, 11, None), 2)):
        assert np.allclose(x[:, k], one, atol=1e-6)


def test_letters_with_no_text_before_them_need_one_trust():
    q, p, _, output, _ = typed(400, 1, np.random.default_rng(2))
    x, (bits, rescue, capture) = everybody(everything(q, p, output, [np.array([i]) for i in range(400)]))
    one = read(letter_terms(q, powered(np.log2(p)), output, q.argmax(1)).mean(0))
    assert x[0] == one["position"] and (rescue, capture, bits) == pytest.approx((float(one["rescue"]), float(one["capture"]), float(one["shared_bits"])), abs=1e-5)


def test_trusts_and_recovery_are_found_in_simulated_text():
    q, p, _, output, messages = typed(900, 12, np.random.default_rng(3), separation=1.8)
    x, _ = everybody(everything(q, p, output, messages))
    right, wrong = GRID[x[0]], GRID[x[1]]
    assert 0.8 <= right[0] <= 1.3 and right[1] >= 0.88
    assert wrong[0] * wrong[1] <= 0.2 and 0.1 <= RECOVERY[x[2]] <= 0.5


def test_one_fit_serves_weak_and_strong_eeg_where_one_trust_does_not():
    """Errors are frequent with weak EEG and rare with strong EEG. Following the text, one fit for both forecasts each within
    sampling error of its count; one trust for all letters calls the weak group's losses too low."""
    rng = np.random.default_rng(6)
    parts = [typed(600, 12, rng, separation=s) for s in (1.3, 2.6)]
    q, p, target, output = (np.concatenate([x[k] for x in parts]) for k in range(4))
    n, half = len(q), len(q) // 2
    messages, weak = [m + shift for x, shift in zip(parts, (0, half)) for m in x[4]], np.arange(n) < half
    own = q.argmax(1)
    t, mean = everything(q, p, output, messages), np.stack([weak, ~weak])[:, order_of(messages).letters] / half
    x, _ = fitted(t, mean, np.ones((1, 2)))
    found = mean @ np.column_stack(followed(t, *x[0], changes=True))
    rescue, capture = ((output == target) & (own != target)), ((output != target) & (own == target))
    for i, use in enumerate((weak, ~weak)):
        for forecast, count in ((found[i, 1], rescue[use].mean()), (found[i, 2], capture[use].mean())):
            assert abs(forecast - count) < 4 * np.sqrt(count / half)
    terms = letter_terms(q, powered(np.log2(p)), output, own)
    k = read(terms.mean(0))["position"]
    assert terms[weak, k, 2].mean() < capture[weak].mean() - 4 * np.sqrt(capture[weak].mean() / half)
    assert terms[weak, k, 1].mean() > rescue[weak].mean() + 4 * np.sqrt(rescue[weak].mean() / half)


def three_people(rng):
    q, p, _, output, messages = typed(60, 8, rng)
    return q, p, output, messages, np.repeat([0, 1, 2], 160)


def test_every_reader_gets_what_a_fit_to_those_letters_alone_gives():
    """Two sets of letters, three crowds, drawn participants and single persons share their passes; each equals its own fit."""
    q, p, output, messages, person = three_people(np.random.default_rng(4))
    sets = np.stack([np.ones(480, bool), np.arange(480) % 16 < 8])
    crowds, draws = np.array([[1.0, 1, 1], [0, 1, 1], [1, 1, 0]]), np.array([[2.0, 0, 1], [0, 3, 0]])
    t = everything(q, p, output, messages)
    found = Readers(messages, sets, person, crowds, draws, 1).read(t)
    assert found["follows"].shape == (2, 3, 2) and found["follows_common"].shape == found["follows_alone"].shape == (2, 3, 2)
    assert found["follows_fit"].shape == (2, 3) and found["follows_draws"].shape == (2, 2)

    def alone(k, w):
        use = sets[k] * np.asarray(w)[person] / np.bincount(person[sets[k]])[person]
        x, of = fitted(t, (use / use.sum())[None, t.order.letters], np.ones((1, 1)))
        return x[0], of[0, 1:]
    for k in (0, 1):
        for c, crowd in enumerate(crowds):
            assert np.allclose(found["follows"][k, c], alone(k, crowd)[1], atol=1e-6)
        assert np.array_equal(found["follows_fit"][k], alone(k, [1, 1, 1])[0])
        assert np.allclose(found["follows_common"][k].mean(0), found["follows"][k, 0], atol=1e-6)
        for i in range(3):
            assert np.allclose(found["follows_alone"][k, i], alone(k, np.eye(3)[i])[1], atol=1e-6)
    for r, w in enumerate(draws):
        assert np.allclose(found["follows_draws"][r], alone(1, w)[1], atol=1e-6)


def test_a_person_alone_is_read_as_if_nobody_else_had_typed():
    q, p, output, messages, person = three_people(np.random.default_rng(8))
    found = Readers(messages, np.ones((1, 480), bool), person).read(everything(q, p, output, messages))
    for i in range(3):
        mine = person == i
        _, (_, rescue, capture) = everybody(everything(q[mine], p[mine], output[mine], [np.arange(j, j + 8) for j in range(0, 160, 8)]))
        assert np.allclose(found["follows_alone"][0, i], (rescue, capture), atol=1e-6)


def test_a_person_without_letters_in_a_set_is_left_out():
    q, p, output, messages, person = three_people(np.random.default_rng(9))
    t, sets = everything(q, p, output, messages), np.stack([person < 2])
    found = Readers(messages, sets, person).read(t)
    two = Readers(messages, sets, person, np.array([[1.0, 1, 0]])).read(t)
    assert np.isnan(found["follows_alone"][0, 2]).all() and np.isnan(found["follows_common"][0, 2]).all() and np.isfinite(found["follows_alone"][0, :2]).all()
    assert np.array_equal(found["follows"], two["follows"])


def test_only_the_letters_of_a_set_choose_the_trust():
    rng = np.random.default_rng(5)
    q, p, output, messages, person = three_people(rng)
    use = np.arange(480) % 160 < 80  # the first ten messages of each person
    other = p.copy()
    other[~use] = p[~use][:, rng.permutation(K)]
    a, b = (Readers(messages, use[None], person).read(everything(q, x, output, messages)) for x in (p, other))
    assert all(np.array_equal(a[k], b[k]) for k in ("follows", "follows_alone", "follows_fit"))
