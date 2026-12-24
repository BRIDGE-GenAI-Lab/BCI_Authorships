"""Exact multiplicity implementation of the participant bootstrap."""
import math
import numpy as np
import pandas as pd
from error_propagation import FEATURE_DIRECTIONS, ranking_utilities, ranked_indices


def paired_cluster_bootstrap(events, *, roster, budget, seed, replicates=2000, random_replicates=1000):
    # Run the reference once for validation, point values and orientations.
    point = ranking_utilities(events, roster=roster, budget=budget, seed=seed, random_replicates=random_replicates)
    participants = sorted(roster.participant.unique())
    if not participants or replicates < 1 or random_replicates < 1:
        raise ValueError('bootstrap needs participants and positive replicate counts')
    person_code = {p: i for i, p in enumerate(participants)}
    pass_count = roster[['participant', 'pass_index']].drop_duplicates().groupby('participant').size()
    work = events.reset_index(drop=True)
    codes = np.array([person_code[p] for p in work.participant], dtype=int)
    effects = work.effect.to_numpy(dtype=float)
    weights = np.array([1.0 / pass_count[p] for p in work.participant]) * effects
    folds = []
    for _, frame in work.groupby('fold', sort=True):
        frame = frame.copy()
        # The reference uses rng.choice on the list of participant strings; its
        # draws are numpy.str_ objects, whose repr is part of the hash input.
        frame['_original_participant'] = [np.str_(p) for p in frame.participant]
        indices = frame.index.to_numpy()
        orders = {name: np.asarray(ranked_indices(frame, name, 1.0, seed), dtype=int) for name in FEATURE_DIRECTIONS}
        folds.append((indices, orders))
    rng = np.random.default_rng(seed)
    differences = {name: [] for name in point if name != 'prior_share'}
    for _ in range(replicates):
        sampled = rng.choice(len(participants), size=len(participants), replace=True)
        counts = np.bincount(sampled, minlength=len(participants))
        if counts[codes].sum() == 0:
            continue
        sums = {name: 0.0 for name in point}
        for indices, orders in folds:
            n = int(counts[codes[indices]].sum())
            if not n:
                continue
            k = math.ceil(n * budget)
            sums['random'] += float(np.dot(weights[indices], counts[codes[indices]])) * k / n
            for name, order in orders.items():
                multiplicities = counts[codes[order]]
                before = np.cumsum(multiplicities) - multiplicities
                selected = np.minimum(multiplicities, np.maximum(0, k - before))
                sums[name] += float(np.dot(weights[order], selected))
        for name in differences:
            differences[name].append((sums['prior_share'] - sums[name]) / len(participants))
    return {name: {'estimate': point['prior_share'] - point[name],
                   'ci_low': float(np.percentile(values, 2.5)) if values else None,
                   'ci_high': float(np.percentile(values, 97.5)) if values else None,
                   'valid_replicates': len(values), 'requested_replicates': replicates}
            for name, values in differences.items()}
