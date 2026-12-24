import numpy as np
import pandas as pd
import pytest

from authorship.replay import SelectionBank, replay_batch
from test_replay import _records, _uniform_prior


def test_continuation_preserves_earlier_errors_and_keyed_draws():
    p = 'StudyB:B_01'
    records = _records([(p, c, 'CB', None) for c in 'HELLO'])
    bank = SelectionBank(records, p, np.random.default_rng(0))
    kwargs = dict(messages=[(p, 'HELLO')], banks={p: bank}, prior_batch_fn=_uniform_prior,
                  policy='none', rng=np.random.default_rng(0), neural_temperature=1.,
                  prior_temperature=1., message_ids=['m'], draw_keying='keyed', pass_index=0)
    original = replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'XXL'})
    corrected = replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'XEL'})
    assert original.iloc[0]['context'] == 'XXL'
    assert corrected.iloc[0]['context'] == 'XEL'
    cols = ['draw_key', 'target', 'source_relative_path', 'source_trial_number', 'relabeled']
    pd.testing.assert_frame_equal(original[cols], corrected[cols])
    assert original.position.tolist() == [3, 4]
    pd.testing.assert_frame_equal(original, replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'XXL'}))


def test_continuation_rejects_invalid_prefix_and_policy():
    p = 'StudyB:B_01'
    records = _records([(p, 'H', 'CB', None)])
    kwargs = dict(messages=[(p, 'HELLO')], banks={p: SelectionBank(records, p, np.random.default_rng(0))},
                  prior_batch_fn=_uniform_prior, policy='none', rng=np.random.default_rng(0),
                  neural_temperature=1., prior_temperature=1., message_ids=['m'], draw_keying='keyed', pass_index=0)
    with pytest.raises(ValueError):
        replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'HELLOX'})
    kwargs['policy'] = 'immediate'
    with pytest.raises(ValueError):
        replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'H'})


def test_context_can_change_emissions_without_changing_draws():
    from authorship.grid import SYMBOLS, symbol_index
    p = 'StudyB:B_01'
    records = _records([(p, c, 'CB', None) for c in 'HELLO'])
    def prior(contexts):
        rows = np.full((len(contexts), len(SYMBOLS)), 1e-100)
        for i, context in enumerate(contexts):
            rows[i, symbol_index('A' if context.startswith('X') else 'B')] = 1.
        return rows
    kwargs = dict(messages=[(p, 'HELLO')], banks={p: SelectionBank(records, p, np.random.default_rng(0))},
                  prior_batch_fn=prior, policy='none', rng=np.random.default_rng(0), neural_temperature=1.,
                  prior_temperature=1., message_ids=['m'], draw_keying='keyed', pass_index=0)
    x = replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'X'})
    h = replay_batch(**kwargs, continuation_prefixes={(p, 'm'): 'H'})
    assert x.iloc[0].emitted != h.iloc[0].emitted
    assert x.draw_key.tolist() == h.draw_key.tolist()
    assert x.source_trial_number.tolist() == h.source_trial_number.tolist()


def test_branch_corrects_final_prefix_character_and_reproduces_baseline():
    from authorship.grid import SYMBOLS, symbol_index
    p = 'StudyB:B_01'
    records = _records([(p, c, 'CB', None) for c in 'HELLO'])
    def prior(contexts):
        rows = np.full((len(contexts), len(SYMBOLS)), 1e-100)
        rows[:, symbol_index('A')] = 1.
        return rows
    kwargs = dict(messages=[(p, 'HELLO')], banks={p: SelectionBank(records, p, np.random.default_rng(0))},
                  prior_batch_fn=prior, policy='none', rng=np.random.default_rng(0), neural_temperature=1.,
                  prior_temperature=1., message_ids=['m'], draw_keying='keyed', pass_index=0)
    baseline = replay_batch(**kwargs)
    prefix = ''.join(baseline.emitted.iloc[:2])
    assert prefix == 'AA'
    plain = replay_batch(**kwargs, continuation_prefixes={(p, 'm'): prefix})
    corrected = replay_batch(**kwargs, continuation_prefixes={(p, 'm'): prefix[:-1] + 'E'})
    assert plain.iloc[0]['context'] == 'AA'
    assert corrected.iloc[0]['context'] == 'AE'
    pd.testing.assert_frame_equal(plain.reset_index(drop=True), baseline.iloc[2:].reset_index(drop=True))
    cols = ['draw_key', 'target', 'source_relative_path', 'source_trial_number', 'relabeled']
    pd.testing.assert_frame_equal(plain[cols], corrected[cols])


@pytest.mark.parametrize('mapping', [
    {('StudyB:B_01', 'm'): 'HELLO'},
    {('StudyB:B_01', 'm'): ''},
    {('StudyB:B_01', 'm'): 'H!'},
    {('StudyB:B_01', 'other'): 'H'},
    {},
])
def test_invalid_continuation_prefixes_or_keys_are_rejected(mapping):
    p = 'StudyB:B_01'
    records = _records([(p, 'H', 'CB', None)])
    with pytest.raises(ValueError):
        replay_batch([(p, 'HELLO')], {p: SelectionBank(records, p, np.random.default_rng(0))},
                     _uniform_prior, 'none', np.random.default_rng(0), neural_temperature=1.,
                     prior_temperature=1., message_ids=['m'], draw_keying='keyed', pass_index=0,
                     continuation_prefixes=mapping)


def test_paired_effect_and_source_mismatch():
    from scripts.error_propagation import pair_continuations
    import pandas as pd
    rows = [dict(participant="p", message_id="m", position=i, attempt=1, target="A", draw_key=str(i),
                 source_relative_path="r", source_trial_number=i, relabeled=False, correct=c, emitted="A" if c else "B")
            for i, c in enumerate([False, True, False], 1)]
    u = pd.DataFrame(rows)
    c = u.copy()
    c["correct"] = [True, False, True]
    c["emitted"] = ["A", "B", "A"]
    assert pair_continuations(u, c, start=1, end=4).downstream_effect.sum() == 1
    c.loc[0, "source_trial_number"] = 99
    with pytest.raises(ValueError, match="mismatched"):
        pair_continuations(u, c, start=1, end=4)


def test_ranking_budget_ties_and_leakage():
    from scripts.error_propagation import ranked_indices
    import pandas as pd
    rows = pd.DataFrame([dict(pass_index=0, participant="p", message_id="m", position=i, prior_share=.5, correct=True)
                         for i in range(11)])
    assert len(ranked_indices(rows, "prior_share", .1, 5)) == 2
    assert ranked_indices(rows, "prior_share", .1, 5) == ranked_indices(rows, "prior_share", .1, 5)
    with pytest.raises(ValueError, match="prospective"):
        ranked_indices(rows, "correct", .1, 5)


def test_simulate_message_checks_baseline_and_branches():
    from scripts.error_propagation import simulate_message
    from authorship.grid import SYMBOLS, symbol_index
    p = 'StudyB:B_01'
    records = _records([(p, c, 'CB', None) for c in 'HELLO'])
    def prior(contexts):
        result = np.full((len(contexts), len(SYMBOLS)), 1e-100)
        result[:, symbol_index('A')] = 1
        return result
    baseline, pairs = simulate_message(p, 'm', 'HELLO', SelectionBank(records, p, np.random.default_rng(0)),
                                       prior, pass_index=0, neural_temperature=1., prior_temperature=1.)
    assert len(baseline) == 5
    assert len(pairs) == 4
    assert pairs[1][1].context_u.iloc[0] == 'AA'
    assert pairs[1][1].context_c.iloc[0] == 'AE'


def test_cluster_bootstrap_is_paired_and_deterministic():
    from scripts.error_propagation import paired_cluster_bootstrap
    rows = []
    for p in ['a', 'b', 'c']:
        for position in range(4):
            rows.append(dict(fold=0, participant=p, pass_index=0, message_id='m', position=position,
                             prior_share=position, neural_top_p=position, neural_margin=position,
                             fused_entropy=position, disagreement=position, effect=position))
    data = pd.DataFrame(rows)
    result = paired_cluster_bootstrap(data, roster=data[["participant", "pass_index"]].drop_duplicates(), budget=.5, seed=1, replicates=4, random_replicates=4)
    assert result == paired_cluster_bootstrap(data, roster=data[["participant", "pass_index"]].drop_duplicates(), budget=.5, seed=1, replicates=4, random_replicates=4)
    assert result['neural_top_p']['estimate'] > 0
    assert result['fused_entropy']['estimate'] == 0


def test_ranking_uses_zero_event_passes_in_roster():
    from scripts.error_propagation import ranking_utilities
    data = pd.DataFrame([dict(fold=0, participant='p', pass_index=0, message_id='m', position=0,
                              prior_share=1., neural_top_p=1., neural_margin=1., fused_entropy=1.,
                              disagreement=1., effect=2.)])
    roster = pd.DataFrame([dict(participant='p', pass_index=0), dict(participant='p', pass_index=1)])
    assert ranking_utilities(data, roster=roster, budget=1., seed=0, random_replicates=1)['prior_share'] == 1.


def test_pair_rejects_inconsistent_correctness():
    from scripts.error_propagation import pair_continuations
    row = dict(participant='P', message_id='m', position=1, attempt=1, target='A', emitted='A',
               draw_key='k', source_relative_path='x', source_trial_number=1, relabeled=False, correct=False)
    frame = pd.DataFrame([row])
    with pytest.raises(ValueError, match='correct'):
        pair_continuations(frame, frame, start=1, end=2)
    frame['correct'] = None
    with pytest.raises(ValueError, match='correct'):
        pair_continuations(frame, frame, start=1, end=2)


def test_ranking_rejects_events_outside_roster():
    from scripts.error_propagation import ranking_utilities
    events = pd.DataFrame([dict(fold=0, participant='P', pass_index=0, effect=1)])
    roster = pd.DataFrame([dict(participant='Q', pass_index=0)])
    with pytest.raises(ValueError, match='roster'):
        ranking_utilities(events, roster=roster, budget=.1, seed=0)


@pytest.mark.parametrize('stage', ['baseline', 'event', 'cache', 'marker'])
def test_interrupted_message_cleanup_keeps_prior_checkpoint(tmp_path, stage):
    from scripts.error_propagation import recover_incomplete_message
    path = tmp_path / 'pass00_message0001.parquet'
    prior = tmp_path / 'pass00_message0000_cache.parquet'
    prior.write_bytes(b'prior intact')
    created = ['baseline', 'event000', 'cache'][:{'baseline': 1, 'event': 2, 'cache': 3, 'marker': 3}[stage]]
    for part in created:
        (tmp_path / f'pass00_message0001_{part}.parquet').write_bytes(b'partial')
    if stage == 'marker':
        (tmp_path / 'pass00_message0001.done.tmp').write_text('partial')
    recover_incomplete_message(path)
    assert prior.read_bytes() == b'prior intact'
    assert not list(tmp_path.glob('pass00_message0001*'))
    path.with_suffix('.done').write_text('{}')
    with pytest.raises(ValueError, match='completed'):
        recover_incomplete_message(path)


def test_prune_only_after_new_checkpoint_preserves_latest(tmp_path):
    from scripts.error_propagation import prune_committed_caches
    previous = tmp_path / 'pass00_message0000_cache.parquet'
    latest = tmp_path / 'pass00_message0001_cache.parquet'
    previous.write_bytes(b'old')
    latest.write_bytes(b'new')
    unrelated = tmp_path / 'unrelated.parquet'
    unrelated.write_bytes(b'other')
    prune_committed_caches(tmp_path, latest)
    assert latest.read_bytes() == b'new'
    assert not previous.exists()
    assert unrelated.read_bytes() == b'other'
