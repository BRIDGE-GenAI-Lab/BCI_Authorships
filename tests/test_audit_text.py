"""The forecast in typed text: one trust after right text, another after an error, both found without targets."""
import numpy as np
import pytest

from authorship.audit import FACE_VALUE, GRID, letter_terms, powered, read
from authorship.audit_text import RECOVERY, SETTINGS, Readers, best_setting, every_setting, fitted, followed, letters_of, order_of, tables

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


def one_by_one(t, mean):
    """Mean shared bits, rescues and captures of every row under every setting, letters followed for one trust and one recovery at a time:
    [3, rows, recovery, trust after an error, trust after right text]."""
    return np.stack([np.stack([mean @ np.stack(followed(t, None, wrong, back, changes=True)).astype(float) for wrong in range(len(GRID))], 2) for back in range(len(RECOVERY))], 2)


def test_every_setting_at_once_is_what_the_letters_give_one_setting_at_a_time():
    q, p, _, output, messages = typed(55, 7, np.random.default_rng(10))
    messages[3], messages[9] = messages[3][:2], messages[9][:5]  # messages of different lengths; the letters cut off are not read
    order = order_of(messages)
    t, n = tables(letters_of(q, powered(np.log2(p)), output, q.argmax(1)), K, order), len(order.letters)
    mean = np.stack([np.full(n, 1 / n), np.where(order.letters < 100, 1 / (order.letters < 100).sum(), 0), np.where(order.letters % 3 == 0, order.letters / 1e4, 0)])
    found, expected = every_setting(t, mean), one_by_one(t, mean)
    assert found.shape == (3, 3, np.prod(SETTINGS)) and SETTINGS == (len(RECOVERY), len(GRID), len(GRID))
    assert np.allclose(found.reshape(expected.shape), expected, atol=2e-6)


def in_double_precision(q, p, output, messages, right, wrong, recovery):
    """Mean shared bits, rescues and captures from the formulas in the head of ``audit_text``, letter by letter and symbol by symbol."""
    own, found = q.argmax(1), []

    def under(a, m, i):
        raised = p[i].astype(float) ** a
        return q[i] * (m * raised / raised.sum() + (1 - m) / K)
    for m in messages:
        fine, amiss = 1.0, 0.0  # the text before the letter is right, or not
        for i in m:
            g1, g2 = under(*GRID[right], i), under(*GRID[wrong], i)
            whole, o, back = fine * g1.sum() + amiss * g2.sum(), output[i], float(RECOVERY[recovery])
            chance = (fine * g1 + amiss * g2) / whole
            found.append((np.log2(K * whole), *((chance[o], chance[own[i]]) if o != own[i] else (0, 0))))
            others = np.arange(K) != o
            fine, amiss = (fine * g1[o] + back * amiss * g2[o]) / whole, (fine * g1[others].sum() + amiss * (g2[others].sum() + (1 - back) * g2[o])) / whole
    return np.mean(found, 0)


def sure_then_surprised(n_messages, rng, doubt=1e-10):
    """Messages of six letters. The EEG leaves almost no doubt about the first four; at the fifth it is as sure of a symbol that the language model
    all but rules out; the sixth is an ordinary letter."""
    n = 6 * n_messages
    q, p = softmax(rng.normal(0, 2, (n, K))), softmax(rng.normal(0, 2, (n, K)))

    def almost_sure(x, i, symbol):
        x[i] *= doubt * rng.uniform(0.5, 2) / np.delete(x[i], symbol).sum()
        x[i, symbol] = 1 - np.delete(x[i], symbol).sum()
    for i in range(0, n, 6):
        for j in range(i, i + 4):
            almost_sure(q, j, rng.integers(K))
        for x, symbol in zip((q, p), rng.choice(K, 2, replace=False)):
            almost_sure(x, i + 4, symbol)
    return q, p, (q * p).argmax(1), [np.arange(i, i + 6) for i in range(0, n, 6)]


def test_a_surprise_after_a_letter_beyond_doubt_is_read_right():
    """The chance that a text is right can come so close to 1 that single precision loses what is missing; the next letter may hang on just that."""
    q, p, output, messages = sure_then_surprised(40, np.random.default_rng(11))
    t, n = everything(q, p, output, messages), len(q)
    found = every_setting(t, np.full((1, n), 1 / n))[:, 0].reshape(3, *SETTINGS)
    assert np.isfinite(found).all()
    for right in ((1.0, 1.0), (1.7, 1.0), (0.45, 1.0), (1.0, 0.96)):
        for wrong, recovery in (((0.0, 1.0), 0), ((0.15, 0.3), 2), ((1.7, 1.0), 4)):
            x = GRID.index(right), GRID.index(wrong), recovery
            expected = in_double_precision(q, p, output, messages, *x)
            assert np.allclose(found[:, x[2], x[1], x[0]], expected, atol=1e-5), (right, wrong, recovery)
            assert np.allclose([v.mean() for v in followed(t, *x, changes=True)], expected, atol=1e-5), (right, wrong, recovery)


def test_a_letter_without_evidence_rules_a_setting_out_and_nothing_else():
    """Certain EEG and a certain language model that contradict each other: single precision holds no evidence under a sharp trust."""
    q, p, _, output, messages = typed(40, 5, np.random.default_rng(12))
    for i in (5, 100):  # first letters, where the text before is right for sure
        x, y = q[i].argmax(), (q[i].argmax() + 1) % K
        q[i], p[i] = 1e-50, 1e-50
        q[i, x], p[i, y], output[i] = 1.0, 1.0, x
    t, n = everything(q, p, output, messages), len(q)
    bits, *events = every_setting(t, np.full((1, n), 1 / n))[:, 0].reshape(3, *SETTINGS)
    assert np.isfinite(bits).all() and np.isfinite(events).all() and (bits[:, :, GRID.index((1.7, 1.0))] < -1).all()
    x, found = everybody(t)
    assert found == pytest.approx(in_double_precision(q, p, output, messages, *x), abs=1e-5) and GRID[x[0]][1] < 1


@pytest.mark.parametrize("length, seed", [(4, 1), (6, 0), (6, 2)])
def test_the_search_finds_the_best_of_all_settings(length, seed):
    """Changing one of the three at a time stops up to 0.0025 bits short on these texts: where both trusts are equal the recovery does not matter,
    and rounding decides which one is kept."""
    q, p, _, output, messages = typed(60, length, np.random.default_rng(seed), separation=1.5)
    t = everything(q, p, output, messages)
    x, found = everybody(t)
    bits, rescue, capture = one_by_one(t, np.full((1, len(q)), 1 / len(q)))[:, 0]
    assert found[0] == pytest.approx(bits.max(), abs=1e-6)
    assert found[1:] == pytest.approx([rescue[x[2], x[1], x[0]], capture[x[2], x[1], x[0]]], abs=1e-6)


def test_with_equal_trusts_the_recovery_is_the_first():
    bits = np.zeros((2, *SETTINGS))
    bits[0, 0, 7, 7], bits[0, 3, 7, 7] = 1.0, 1.0 + 1e-9  # the same reading, apart by rounding
    bits[1, 3, 7, 8], bits[1, 0, 9, 9] = 1.0, 0.9
    assert best_setting(bits.reshape(2, -1)).tolist() == [[7, 7, 0], [8, 7, 3]]  # after right text, after an error, recovery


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
