"""Compare the two language models from their completed digests."""
import argparse
import json
import math
from pathlib import Path

MODELS = {'ngram5_kn', 'Qwen/Qwen2.5-32B'}
COMPARATORS = ('neural_top_p', 'neural_margin', 'fused_entropy', 'disagreement')


def compare(digests):
    if not isinstance(digests, list) or len(digests) != 2 or any(not isinstance(item, dict) for item in digests):
        return {'decision': 'incomplete', 'reason': 'exactly two model digests are required'}
    if any(not isinstance(item.get('model'), str) for item in digests):
        return {'decision': 'incomplete', 'reason': 'missing model name'}
    found = {item['model']: item for item in digests}
    if set(found) != MODELS:
        return {'decision': 'incomplete', 'reason': 'exactly one digest for each model is required'}
    hashes = [item.get('config_sha256') for item in digests]
    if any(not isinstance(value, str) or not value for value in hashes) or len(set(hashes)) != 1:
        return {'decision': 'incomplete', 'reason': 'configuration hashes missing or different'}
    checks = {}
    for model, item in found.items():
        if item.get('pilot') is not False:
            return {'decision': 'incomplete', 'reason': f'{model}: pilot or missing pilot status'}
        counts = item.get('eligible_participants_by_fold')
        if not isinstance(counts, dict) or any(type(counts.get(str(fold))) is not int or counts[str(fold)] < 2 for fold in range(5)):
            return {'decision': 'incomplete', 'reason': f'{model}: fewer than two eligible participants in at least one fold, or fold counts missing'}
        ranking = item.get('ranking')
        primary = ranking.get('0.1') if isinstance(ranking, dict) else None
        differences = primary.get('paired_differences') if isinstance(primary, dict) else None
        if not isinstance(differences, dict):
            return {'decision': 'incomplete', 'reason': f'{model}: missing primary ranking intervals'}
        for name in COMPARATORS:
            interval = differences.get(name)
            if not isinstance(interval, dict):
                return {'decision': 'incomplete', 'reason': f'{model}: missing {name} interval'}
            estimate, low, high = (interval.get(key) for key in ('estimate', 'ci_low', 'ci_high'))
            valid, requested = interval.get('valid_replicates'), interval.get('requested_replicates')
            if (any(type(value) not in (int, float) or not math.isfinite(value) for value in (estimate, low, high))
                or low > high or type(valid) is not int or type(requested) is not int
                or requested != 2000 or valid != requested):
                return {'decision': 'incomplete', 'reason': f'{model}: undefined or incomplete {name} interval'}
            checks[f'{model}:{name}'] = low > 0
    return {'decision': 'supported' if all(checks.values()) else 'not supported', 'checks': checks,
            'definition': 'all paired 95% interval lower bounds exceed zero against every practical comparator in both models'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('digests', type=Path, nargs=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare([json.loads(p.read_text()) for p in args.digests])
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
