"""Exact four-trial random return on the architecture paper's held-out transfer cases."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.hardware_belief_replay import read_data
from analysis.surrogate.scripts.reporting.independent_random import (
    BUDGET, MODES, PASS_PAIRS, TOLERANCE, winning_probabilities,
)

CASE = ['family', 'shape', 'split', 'dtype', 'mode', 'device']


def random_four(root, comparisons):
    timings, splits, _ = read_data(root)
    folds = pd.Series({shape: fold for fold, assignment in splits.items()
                       for shape, role in assignment.items() if role == 'test'})
    assert len(folds) == 398
    timings['split'] = timings['shape'].map(folds)
    timings = timings.dropna(subset=['split']).rename(columns={'kernel_family': 'family'})
    cases = []
    group_fields = [field for field in CASE if field != 'mode']
    for key, rows in timings.groupby(group_fields):
        for mode in MODES:
            grid = rows.pivot(index='pass_index', columns='config_id', values=mode + '_median_ms')
            assert list(grid.index) == [0, 1, 2] and grid.notna().all().all()
            times = grid.to_numpy()
            relative = times / times.min(axis=1, keepdims=True)
            probs = [winning_probabilities(t, BUDGET) for t in times]
            assert np.allclose(np.sum(probs, axis=1), 1)
            success = np.mean([probs[p] @ (relative[q] <= 1 + TOLERANCE) for p, q in PASS_PAIRS])
            log_ratio = np.mean([probs[p] @ np.log(relative[q]) for p, q in PASS_PAIRS])
            cases.append(dict(zip(group_fields, key), mode=mode, success=success, log_ratio=log_ratio))
    cases = pd.DataFrame(cases).set_index(CASE).sort_index()
    references = pd.read_csv(comparisons / 'architecture-bridge/paired-cases.csv.gz')
    matched = references.query("comparison == 'local_vs_shared'").set_index(CASE).sort_index()
    assert cases.index.is_unique and len(cases) == 7164 and cases.index.equals(matched.index)
    rates = cases.groupby(['family', 'split', 'dtype', 'mode']).mean().groupby(['dtype', 'mode']).mean()
    rates['success_pct'] = 100 * rates.pop('success')
    rates['selected_over_best'] = np.exp(rates.pop('log_ratio'))
    rates['policy'] = 'uniform_random_four'
    return rates.reset_index()[['dtype', 'mode', 'policy', 'success_pct', 'selected_over_best']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('comparisons', type=Path)
    args = parser.parse_args()
    random_four(args.root, args.comparisons).to_csv(
        args.comparisons / 'architecture-bridge/random-four.csv', index=False)
