"""Compare two four-trial orders built from the same source-average ridge predictions.

From the repository root:
python -m analysis.surrogate.scripts.reporting.matched_lowest_four \
    . results/comparisons/architecture-bridge/lowest-four.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.architecture_ablation import order_four
from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data, shrink
from analysis.surrogate.scripts.experiments.resource_state_calibration import grid
from analysis.surrogate.scripts.reporting.architecture_bridge import CASE
from analysis.surrogate.scripts.reporting.independent_random import BUDGET, MODES
from analysis.surrogate.scripts.reporting.matched_portfolio_four import METRICS, analyze, retain

POLICIES = ['average_fixed', 'lowest_four']


def replay(root):
    timings, splits, hardware = read_data(root)
    paths = pd.read_csv(root / 'results/comparisons/fixed-probe-sensitivity/probe-paths.csv.gz').set_index(CASE)
    probe_cols = [f'probe_{i+1}' for i in range(BUDGET)]
    pieces = []
    for (family, dtype), block in timings.groupby(['kernel_family', 'dtype']):
        devices, shapes, _, _, features, times = grid(block, hardware, family)
        for split, assignment in splits.items():
            train = [i for i, s in enumerate(shapes) if assignment[s] == 'train']
            test = [i for i, s in enumerate(shapes) if assignment[s] == 'test']
            names = [shapes[i] for i in test]
            for target, device in enumerate(devices):
                sources = np.delete(np.arange(len(devices)), target)
                training_features = features[sources][:, train]
                source_profiles = features[sources][:, test]
                for m, mode in enumerate(MODES):
                    training = np.median(times[..., m][sources][:, train], axis=-1)
                    predict, covs = fit_mean(training_features, training)
                    prior = predict(source_profiles).mean(axis=0)
                    covariance = shrink(covs.mean(axis=0)) + 25
                    fixed = order_four(prior, covariance, prior)
                    # The grid sorts canonical candidate keys; exact ridge ties keep that order.
                    lowest = np.argsort(prior, axis=1, kind='stable')[:, :BUDGET]
                    np.testing.assert_array_equal(lowest[:, 0], fixed[:, 0])
                    fold = pd.DataFrame(dict(family=family, split=split, shape=names, device=device,
                                             dtype=dtype, mode=mode))
                    index = pd.MultiIndex.from_frame(fold[CASE])
                    np.testing.assert_array_equal(fixed, paths.loc[index, probe_cols].to_numpy())
                    for policy, order in zip(POLICIES, [fixed, lowest]):
                        frame = fold.assign(policy=policy)
                        frame[METRICS] = retain(order, times[target, test, :, :, m])
                        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True)


def report(root):
    # analyze verifies both fixed-list outcomes on every archived case and bootstraps
    # paired shape effects with the same range and family weighting as Table II.
    cases = replay(root)
    rates, effects = analyze(cases, root, POLICIES)
    keys = ['family', 'dtype', 'mode']
    rates = rates.melt(id_vars=keys + ['policy'], value_vars=['near_best_pct', 'selected_over_best'],
                       var_name='metric', value_name='outcome')
    rates['metric'] = rates.metric.map({'near_best_pct': 'success', 'selected_over_best': 'latency'})
    rates = rates.pivot(index=keys + ['metric'], columns='policy', values='outcome').reset_index()
    return effects.merge(rates, on=keys + ['metric'], validate='one_to_one')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='repository root')
    parser.add_argument('output', type=Path, help='destination CSV')
    args = parser.parse_args()
    table = report(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.query("family == 'all'").to_string(index=False))
