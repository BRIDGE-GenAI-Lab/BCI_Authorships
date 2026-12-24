"""Summarize completed raw oracle-correction replay checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'scripts'))
from authorship.strict_calibration import fold_of
from error_propagation import FEATURE_DIRECTIONS, ranking_utilities
from error_propagation_fast import paired_cluster_bootstrap


def expected_assignment(config, manifest):
    import free_composition as fc
    records = fc._read_records(PROJECT / 'output/intermediate/flash_swlda8.parquet')
    participants = sorted(records[fc.CLUSTER].unique())
    if participants != config['participants']:
        raise ValueError('cohort mismatch')
    targets, _ = fc.load_targets(PROJECT / 'data/replay_corpora', PROJECT / 'output/intermediate/selections_swlda8.parquet', ('conversational',))
    assigned = fc.assign('conversational', targets['conversational'], participants, fc.CHARACTERS_PER_PARTICIPANT)
    if fc._assignment_digest(assigned) != config['assignment_sha256']:
        raise ValueError('assignment mismatch')
    if manifest['messages'] > len(assigned):
        raise ValueError('message count exceeds assignment')
    return assigned[:manifest['messages']]


def collect(folder: Path, config: dict):
    manifest = json.loads((folder / 'manifest.json').read_text())
    baselines = sorted(folder.glob('pass*_message*_baseline.parquet'))
    expected_grid = {f'pass{p:02d}_message{i:04d}_baseline.parquet'
                     for p in range(manifest['passes']) for i in range(manifest['messages'])}
    if {p.name for p in baselines} != expected_grid:
        raise ValueError('incomplete or unexpected baseline grid')
    assigned = expected_assignment(config, manifest)
    roster, events = [], []
    selections = pd.read_parquet(PROJECT / 'output/intermediate/selections_swlda8.parquet')
    folds = fold_of(selections['study_participant_id'].to_numpy())
    for path in baselines:
        stem = path.name.removesuffix('_baseline.parquet')
        marker = folder / (stem + '.done')
        if not marker.exists():
            raise ValueError(f'missing checkpoint: {marker}')
        done = json.loads(marker.read_text())
        if path == baselines[-1]:
            cache = folder / done['cache_file']
            if not cache.is_file() or hashlib.sha256(cache.read_bytes()).hexdigest() != done['cache_sha256']:
                raise ValueError('latest checkpoint cache hash mismatch')
        expected = [path.name] + [stem + f'_event{i:03d}.parquet' for i in range(done['eligible'])]
        if sorted(expected) != sorted(done['files']):
            raise ValueError('checkpoint file count mismatch')
        for name in expected:
            data = (folder / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != done['files'][name]:
                raise ValueError(f'checkpoint hash mismatch: {name}')
        baseline = pd.read_parquet(path).sort_values('position')
        pass_index = int(stem.split('_')[0][4:])
        person = baseline.participant.iloc[0]
        ordinal = int(stem.split('_')[1][7:])
        expected_person, expected_id, expected_text = assigned[ordinal]
        if (person != expected_person or baseline.message_id.nunique() != 1 or
            baseline.message_id.iloc[0] != expected_id or baseline.position.tolist() != list(range(len(expected_text))) or
            ''.join(baseline.target) != expected_text or not baseline.participant.eq(person).all()):
            raise ValueError('baseline differs from assigned message')
        if baseline.correct.isna().any() or not baseline.correct.map(lambda x: isinstance(x, (bool, np.bool_))).all():
            raise ValueError('invalid baseline correctness')
        if not baseline.correct.eq(baseline.emitted.eq(baseline.target)).all():
            raise ValueError('baseline correctness mismatch')
        eligible = set(baseline.loc[(~baseline.correct) & (baseline.position < len(baseline)-1), 'position'])
        seen = []
        roster.append((person, pass_index))
        for name in expected[1:]:
            paired = pd.read_parquet(folder / name).sort_values('position')
            if paired.empty or paired.index_position.nunique() != 1:
                raise ValueError('invalid index position')
            index = int(paired.index_position.iloc[0])
            seen.append(index)
            row = baseline[baseline.position == index]
            if len(row) != 1 or bool(row.correct.iloc[0]):
                raise ValueError('index is not a baseline error')
            if paired.position.tolist() != list(range(index + 1, len(baseline))):
                raise ValueError('incomplete downstream positions')
            for field in ('target', 'draw_key', 'source_relative_path', 'source_trial_number', 'relabeled'):
                if not paired[field + '_u'].equals(paired[field + '_c']):
                    raise ValueError(f'paired {field} mismatch')
            for side in ('u', 'c'):
                correct = paired['correct_' + side]
                if correct.isna().any() or not correct.map(lambda x: isinstance(x, (bool, np.bool_))).all():
                    raise ValueError('invalid paired correctness')
                if not correct.eq(paired['emitted_' + side].eq(paired['target_' + side])).all():
                    raise ValueError('paired correctness mismatch')
            future = baseline[baseline.position > index].reset_index(drop=True)
            for field in ('participant', 'message_id', 'position', 'attempt'):
                if not paired[field].reset_index(drop=True).equals(future[field]):
                    raise ValueError('uncorrected continuation key mismatch')
            for field in ('target', 'emitted', 'correct', 'draw_key', 'source_relative_path', 'source_trial_number', 'relabeled'):
                if not paired[field + '_u'].reset_index(drop=True).equals(future[field]):
                    raise ValueError('uncorrected continuation differs from baseline')
            effects = (~paired.correct_u.astype(bool)).astype(int) - (~paired.correct_c.astype(bool)).astype(int)
            row = row.iloc[0]
            event = {name: row[name] for name in FEATURE_DIRECTIONS}
            event.update(participant=person, pass_index=pass_index, message_id=row.message_id,
                         position=index, fold=folds[person], effect=int(effects.sum()),
                         effect_10=int(effects.iloc[:10].sum()), positions_affected=int((effects != 0).sum()),
                         positions_prevented=int((effects > 0).sum()), positions_induced=int((effects < 0).sum()), horizon=len(effects))
            events.append(event)
        if len(seen) != len(set(seen)) or set(seen) != eligible:
            raise ValueError('eligible events missing or duplicated')
    return manifest, pd.DataFrame(roster, columns=['participant', 'pass_index']).drop_duplicates(), pd.DataFrame(events)


def conditional_mean(events, *, horizon, seed, replicates):
    if events.empty:
        return {'estimate': None, 'ci_low': None, 'ci_high': None, 'valid_replicates': 0}
    # Events averaged within participant and pass; Monte Carlo passes averaged within participant.
    per_pass = events.groupby(['participant', 'pass_index'])[horizon].mean()
    per_person = per_pass.groupby(level=0).mean()
    rng = np.random.default_rng(seed)
    draws = rng.choice(per_person.to_numpy(), size=(replicates, len(per_person)), replace=True).mean(axis=1)
    return {'estimate': float(per_person.mean()), 'ci_low': float(np.percentile(draws, 2.5)),
            'ci_high': float(np.percentile(draws, 97.5)), 'valid_replicates': replicates,
            'participants_with_events': len(per_person)}


def summarize(events, roster, *, seed, replicates, random_replicates):
    result = {'n_events': len(events), 'n_participants': int(roster.participant.nunique()),
              'conditional_mean': conditional_mean(events, horizon='effect', seed=seed, replicates=replicates),
              'conditional_mean_10': conditional_mean(events, horizon='effect_10', seed=seed, replicates=replicates),
              'utility_definition': 'sum of isolated oracle event effects; overlapping effects are not joint policy effects; passes compete within fold'}
    if events.empty:
        result.update(undefined_prior_share=0, ranking=None, ranking_reason='no eligible events',
                      eligible_participants_by_fold={str(fold): 0 for fold in range(5)},
                      deficient_folds=list(range(5)), fold_readiness=False)
        return result
    result['effect_distribution'] = {str(int(k)): int(v) for k, v in events.effect.value_counts().sort_index().items()}
    result['positive_effect_events'] = int((events.effect > 0).sum())
    result['negative_effect_events'] = int((events.effect < 0).sum())
    result['zero_effect_events'] = int((events.effect == 0).sum())
    if 'positions_affected' in events:
        result['total_positions_affected'] = int(events.positions_affected.sum())
        result['downstream_positions_prevented'] = int(events.positions_prevented.sum())
        result['downstream_positions_induced'] = int(events.positions_induced.sum())
        result['horizon_distribution'] = {str(int(k)): int(v) for k, v in events.horizon.value_counts().sort_index().items()}
    counts = events.groupby('fold').participant.nunique()
    result['eligible_participants_by_fold'] = {str(fold): int(counts.get(fold, 0)) for fold in range(5)}
    result['deficient_folds'] = [fold for fold in range(5) if counts.get(fold, 0) < 2]
    result['fold_readiness'] = not result['deficient_folds']
    result['participants_with_events'] = int(events.participant.nunique())
    result['participant_message_passes_with_events'] = int(events[['participant', 'message_id', 'pass_index']].drop_duplicates().shape[0])
    result['random_baseline'] = 'exact expected utility under uniform budget sampling (k/n); no Monte Carlo error'
    missing = int(events.prior_share.isna().sum())
    result['undefined_prior_share'] = missing
    if missing or events[list(FEATURE_DIRECTIONS)].isna().any().any():
        result.update(ranking=None, ranking_reason='undefined prospective feature values; no events excluded')
        return result
    result['ranking'] = {}
    for budget in (.05, .10, .20):
        fold_sizes = events.groupby('fold').size()
        selected = int(sum(np.ceil(fold_sizes * budget)))
        result['ranking'][str(budget)] = {
            'verification_burden': {'selected_events': selected, 'eligible_events': len(events),
                                    'fraction': selected / len(events)},
            'utilities': ranking_utilities(events, roster=roster, budget=budget, seed=seed, random_replicates=random_replicates),
            'paired_differences': paired_cluster_bootstrap(events, roster=roster, budget=budget, seed=seed,
                replicates=replicates, random_replicates=random_replicates)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    config = json.loads(raw)
    manifest, roster, events = collect(args.raw_dir, config)
    if manifest['config_sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError('config hash mismatch')
    result = summarize(events, roster, seed=config['seed'], replicates=config['bootstrap_replicates'],
                       random_replicates=config['random_permutations'])
    result.update(config_sha256=manifest['config_sha256'], model=manifest['model'], pilot=manifest['pilot'],
                  elapsed_seconds=manifest.get('elapsed_seconds'))
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
