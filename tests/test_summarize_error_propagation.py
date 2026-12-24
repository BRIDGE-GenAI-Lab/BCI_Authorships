import numpy as np
import pandas as pd
from scripts.summarize_error_propagation import conditional_mean, summarize


def test_conditional_mean_averages_within_participants():
    rows = pd.DataFrame([dict(participant='a', pass_index=0, effect=1),
                         dict(participant='a', pass_index=0, effect=3),
                         dict(participant='b', pass_index=0, effect=10)])
    result = conditional_mean(rows, horizon='effect', seed=4, replicates=20)
    assert result['estimate'] == 6
    assert result['participants_with_events'] == 2


def test_undefined_prior_share_is_reported_without_ranking():
    rows = pd.DataFrame([dict(participant='a', pass_index=0, effect=2, effect_10=1, prior_share=np.nan, message_id='m', fold=0,
                              neural_top_p=.5, neural_margin=.1, fused_entropy=2, disagreement=0)])
    roster = pd.DataFrame([dict(participant='a', pass_index=0)])
    result = summarize(rows, roster, seed=1, replicates=2, random_replicates=2)
    assert result['undefined_prior_share'] == 1
    assert result['ranking'] is None
    assert result['conditional_mean']['estimate'] == 2


def test_collect_rejects_corrupt_checkpoint(tmp_path, monkeypatch):
    import hashlib
    import json
    import pytest
    from scripts import summarize_error_propagation as summary
    original = pd.read_parquet
    monkeypatch.setattr(summary, 'fold_of', lambda _: {'a': 0})
    monkeypatch.setattr(summary, 'expected_assignment', lambda config, manifest: [('a', 'm', 'AB')])
    def read(path, *args, **kwargs):
        if str(path).endswith('selections_swlda8.parquet'):
            return pd.DataFrame({'study_participant_id': ['a']})
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', read)
    baseline = pd.DataFrame([dict(participant='a', position=0, message_id='m', attempt=1, target='A', emitted='X', draw_key='k0', source_relative_path='x', source_trial_number=0, relabeled=False, correct=False,
                                  prior_share=.2, neural_top_p=.2, neural_margin=.1,
                                  fused_entropy=1., disagreement=0),
                             dict(participant='a', position=1, message_id='m', attempt=1, target='B', emitted='A', draw_key='k', source_relative_path='x', source_trial_number=1, relabeled=False, correct=False,
                                  prior_share=.2, neural_top_p=.2, neural_margin=.1,
                                  fused_entropy=1., disagreement=0)])
    prefix = 'pass00_message0000'
    b = tmp_path / (prefix + '_baseline.parquet')
    baseline.to_parquet(b)
    row = dict(index_position=0, participant='a', message_id='m', attempt=1, position=1, correct_u=False, correct_c=True, emitted_u='A', emitted_c='B')
    for field, val in [('target','B'), ('draw_key','k'), ('source_relative_path','x'),
                       ('source_trial_number', 1), ('relabeled',False)]:
        row[field + '_u'] = row[field + '_c'] = val
    event = tmp_path / (prefix + '_event000.parquet')
    pd.DataFrame([row]).to_parquet(event)
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    cache = tmp_path / (prefix + '_cache.parquet')
    cache.write_bytes(b'cache')
    (tmp_path / (prefix + '.done')).write_text(json.dumps({'eligible':1,'cache_file':cache.name,'cache_sha256':sha(cache),'files':{b.name:sha(b),event.name:sha(event)}}))
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(dict(seed=1, bootstrap_replicates=2, random_permutations=2)))
    (tmp_path / 'manifest.json').write_text(json.dumps({'messages':1, 'passes':1, 'config_sha256':sha(config_path),
                                                         'model':'toy', 'pilot':True}))
    _, roster, events = summary.collect(tmp_path, {})
    assert len(roster) == 1 and events.effect.iloc[0] == 1
    output = tmp_path / 'digest.json'
    monkeypatch.setattr(summary.sys, 'argv', ['summary', '--config', str(config_path), '--raw-dir', str(tmp_path),
                                              '--output', str(output)])
    summary.main()
    digest = json.loads(output.read_text())
    assert digest['conditional_mean']['estimate'] == 1
    assert digest['pilot'] is True
    assert digest['downstream_positions_prevented'] == 1
    assert digest['downstream_positions_induced'] == 0
    assert digest['horizon_distribution'] == {'1': 1}
    assert digest['ranking']['0.1']['verification_burden']['selected_events'] == 1
    marker = tmp_path / (prefix + '.done')
    original_marker = marker.read_text()
    marker.write_text(json.dumps({'eligible':0,'cache_file':cache.name,'cache_sha256':sha(cache),'files':{b.name:sha(b)}}))
    with pytest.raises(ValueError, match='eligible events missing'):
        summary.collect(tmp_path, {})
    marker.write_text(original_marker)
    duplicate = tmp_path / (prefix + '_event001.parquet')
    duplicate.write_bytes(event.read_bytes())
    duplicate_marker = json.loads(original_marker)
    duplicate_marker['eligible'] = 2
    duplicate_marker['files'][duplicate.name] = sha(duplicate)
    marker.write_text(json.dumps(duplicate_marker))
    with pytest.raises(ValueError, match='eligible events missing or duplicated'):
        summary.collect(tmp_path, {})
    duplicate.unlink()
    marker.write_text(original_marker)
    wrong = pd.DataFrame([row])
    wrong.loc[0, 'source_trial_number_c'] = 99
    wrong.to_parquet(event)
    changed_marker = json.loads(original_marker)
    changed_marker['files'][event.name] = sha(event)
    marker.write_text(json.dumps(changed_marker))
    with pytest.raises(ValueError, match='paired source_trial_number mismatch'):
        summary.collect(tmp_path, {})
    marker.write_text(original_marker)
    event.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='hash mismatch'):
        summary.collect(tmp_path, {})


def test_two_model_decision_requires_all_comparators_and_complete_runs():
    from scripts.compare_error_propagation import compare, COMPARATORS
    diff = {name: {'estimate': .2, 'ci_low': .1, 'ci_high': .3, 'valid_replicates': 2000, 'requested_replicates': 2000} for name in COMPARATORS}
    a = {'model': 'ngram5_kn', 'config_sha256': 'same', 'pilot': False, 'eligible_participants_by_fold': {str(i): 2 for i in range(5)}, 'ranking': {'0.1': {'paired_differences': diff}}}
    b = {'model': 'Qwen/Qwen2.5-32B', 'config_sha256': 'same', 'pilot': False, 'eligible_participants_by_fold': {str(i): 2 for i in range(5)}, 'ranking': {'0.1': {'paired_differences': diff}}}
    assert compare([a, b])['decision'] == 'supported'
    diff['neural_margin']['ci_low'] = -.1
    assert compare([a, b])['decision'] == 'not supported'
    b['pilot'] = True
    assert compare([a, b])['decision'] == 'incomplete'


def test_fast_bootstrap_matches_reference_with_ties_and_empty_passes():
    from scripts.error_propagation import paired_cluster_bootstrap as reference
    from scripts.error_propagation_fast import paired_cluster_bootstrap as fast
    rows = []
    for participant in ['a', 'b', 'c']:
        for i in range(3):
            rows.append(dict(participant=participant, pass_index=0, message_id='m', position=i, fold=0,
                             prior_share=i % 2, neural_top_p=i, neural_margin=i % 2,
                             fused_entropy=1, disagreement=i % 2, effect=i - 1))
    data = pd.DataFrame(rows)
    roster = pd.DataFrame([dict(participant=p, pass_index=pas) for p in ['a', 'b', 'c'] for pas in [0, 1]])
    a = reference(data, roster=roster, budget=.5, seed=11, replicates=25, random_replicates=1)
    b = fast(data, roster=roster, budget=.5, seed=11, replicates=25, random_replicates=1)
    for key in a:
        for field in ('estimate', 'ci_low', 'ci_high'):
            assert np.isclose(a[key][field], b[key][field])
        assert a[key]['valid_replicates'] == b[key]['valid_replicates']


def test_fast_bootstrap_matches_reference_multiple_folds():
    from scripts.error_propagation import paired_cluster_bootstrap as reference
    from scripts.error_propagation_fast import paired_cluster_bootstrap as fast
    rng = np.random.default_rng(42)
    rows = []
    for person in range(5):
        for i in range(person):
            rows.append(dict(participant=str(person), pass_index=i % 2, message_id='m', position=i,
                             fold=person % 2, prior_share=int(rng.integers(2)), neural_top_p=float(rng.random()),
                             neural_margin=float(rng.random()), fused_entropy=int(rng.integers(2)),
                             disagreement=int(rng.integers(2)), effect=int(rng.integers(-3, 4))))
    data = pd.DataFrame(rows)
    roster = pd.DataFrame([dict(participant=str(p), pass_index=pas) for p in range(5) for pas in [0, 1]])
    a = reference(data, roster=roster, budget=.2, seed=21, replicates=40, random_replicates=1)
    b = fast(data, roster=roster, budget=.2, seed=21, replicates=40, random_replicates=1)
    for key in a:
        for field in ('estimate', 'ci_low', 'ci_high'):
            assert np.isclose(a[key][field], b[key][field])
        assert a[key]['valid_replicates'] == b[key]['valid_replicates']


def test_fast_bootstrap_matches_every_reference_draw_across_randomized_cohorts(monkeypatch):
    from scripts.error_propagation import paired_cluster_bootstrap as reference
    from scripts.error_propagation_fast import paired_cluster_bootstrap as fast
    original_percentile = np.percentile
    captured = []
    def record(values, percentile, *args, **kwargs):
        captured.append(np.asarray(values).copy())
        return original_percentile(values, percentile, *args, **kwargs)
    monkeypatch.setattr(np, 'percentile', record)
    for case in range(6):
        rng = np.random.default_rng(case + 101)
        rows = []
        for person in range(5):
            for i in range(int(rng.integers(1, 5)) if person else 0):
                rows.append(dict(participant=f'p{person}', pass_index=i % 2, message_id='m', position=i,
                                 fold=person % 2, prior_share=int(rng.integers(3)),
                                 neural_top_p=int(rng.integers(3)), neural_margin=int(rng.integers(3)),
                                 fused_entropy=int(rng.integers(3)), disagreement=int(rng.integers(2)),
                                 effect=int(rng.integers(-4, 5))))
        data = pd.DataFrame(rows)
        roster = pd.DataFrame([dict(participant=f'p{p}', pass_index=j) for p in range(5) for j in (0, 1)])
        for budget in (.1, .5, 1.):
            captured.clear()
            kwargs = dict(roster=roster, budget=budget, seed=case + 71, replicates=12, random_replicates=1)
            ref = reference(data, **kwargs)
            ref_draws = list(captured)
            captured.clear()
            optimized = fast(data, **kwargs)
            assert len(captured) == len(ref_draws)
            for left, right in zip(ref_draws, captured):
                np.testing.assert_allclose(left, right, atol=1e-12)
            for name in ref:
                assert ref[name]['valid_replicates'] == optimized[name]['valid_replicates']


def test_compare_rejects_insufficient_folds_and_malformed_intervals():
    from scripts.compare_error_propagation import compare, COMPARATORS
    intervals = {n: {'estimate': .2, 'ci_low': .1, 'ci_high': .3, 'valid_replicates': 2000, 'requested_replicates': 2000} for n in COMPARATORS}
    common = dict(config_sha256='x', pilot=False, eligible_participants_by_fold={str(i): 2 for i in range(5)},
                  ranking={'0.1': {'paired_differences': intervals}})
    a = dict(common, model='ngram5_kn')
    b = dict(common, model='Qwen/Qwen2.5-32B')
    b['eligible_participants_by_fold'] = {str(i): 1 for i in range(5)}
    assert compare([a, b])['decision'] == 'incomplete'
    b['eligible_participants_by_fold'] = {str(i): 2 for i in range(5)}
    b['ranking'] = {'0.1': None}
    assert compare([a, b])['decision'] == 'incomplete'
    assert compare([{}, b])['decision'] == 'incomplete'


def test_compare_requires_complete_valid_2000_replicate_intervals():
    import copy
    from scripts.compare_error_propagation import compare, COMPARATORS
    intervals = {n: {'estimate': .2, 'ci_low': .1, 'ci_high': .3, 'valid_replicates': 2000, 'requested_replicates': 2000} for n in COMPARATORS}
    base = dict(config_sha256='x', pilot=False, eligible_participants_by_fold={str(i): 2 for i in range(5)}, ranking={'0.1': {'paired_differences': intervals}})
    a = dict(copy.deepcopy(base), model='ngram5_kn')
    b = dict(copy.deepcopy(base), model='Qwen/Qwen2.5-32B')
    assert compare([a, b])['decision'] == 'supported'
    for change in ({'ci_high': None}, {'estimate': float('nan')}, {'ci_high': 0},
                   {'requested_replicates': 10, 'valid_replicates': 10}):
        broken = copy.deepcopy(b)
        broken['ranking']['0.1']['paired_differences']['neural_top_p'].update(change)
        assert compare([a, broken])['decision'] == 'incomplete'
