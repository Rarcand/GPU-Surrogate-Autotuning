"""Replay the fixed four-query policy with or without the test shape in its prior mean."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.architecture_ablation import order_four
from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data, shrink
from analysis.surrogate.scripts.experiments.resource_state_calibration import grid
from analysis.surrogate.scripts.reporting.architecture_bridge import CASE, summarize


def score(order, passes):
    """Select the fastest list entry on p, then score on both q != p."""
    outcomes = np.zeros((len(passes), 2))
    rows = np.arange(len(passes))
    for p in range(3):
        observed = passes[:, :, p]
        winner = order[rows, observed[rows[:, None], order].argmin(axis=1)]
        for q in range(3):
            if q != p:
                measured = passes[:, :, q]
                ratio = measured[rows, winner] / measured.min(axis=1)
                outcomes[:, 0] += ratio <= 1.05 + 1e-12
                outcomes[:, 1] += np.log(ratio)
    return outcomes / 6


def replay(root):
    data, splits, hardware = read_data(root)
    pieces = []
    for (family, dtype), block in data.groupby(['kernel_family', 'dtype']):
        devices, shapes, _, _, features, times = grid(block, hardware, family)
        for split, assignment in splits.items():
            train = [i for i, shape in enumerate(shapes) if assignment[shape] == 'train']
            test = [i for i, shape in enumerate(shapes) if assignment[shape] == 'test']
            for target, device in enumerate(devices):
                source = np.delete(np.arange(len(devices)), target)
                training_inputs = features[source][:, train]
                for m, mode in enumerate(('graph', 'individual')):
                    training_times = np.median(times[..., m][source][:, train], axis=-1)
                    predict, covs = fit_mean(training_inputs, training_times)
                    covariance = shrink(covs.mean(axis=0)) + 25
                    # This list uses only source devices and training shapes at construction.
                    blind = predict(training_inputs).mean(axis=(0, 1))[None, :]
                    blind_order = order_four(blind, covariance, blind)
                    by_shape = predict(features[:, test])[source].mean(axis=0)
                    shape_order = order_four(by_shape, covariance, by_shape)
                    repeated_order = np.broadcast_to(blind_order, shape_order.shape)
                    passes = times[target, test, :, :, m]
                    blind_scores = score(repeated_order, passes)
                    shape_scores = score(shape_order, passes)
                    pieces.append(pd.DataFrame({
                        'family': family, 'split': split, 'shape': [shapes[i] for i in test],
                        'dtype': dtype, 'device': device, 'mode': mode,
                        'shape_success': shape_scores[:, 0], 'blind_success': blind_scores[:, 0],
                        'shape_log_ratio': shape_scores[:, 1], 'blind_log_ratio': blind_scores[:, 1],
                    }))
    cases = pd.concat(pieces, ignore_index=True).set_index(CASE).sort_index()
    assert cases.index.is_unique and len(cases) == 7164
    return cases


def report(cases, reference):
    expected = pd.read_csv(reference).query("budget == 4 and policy == 'average_fixed'")
    expected = expected.set_index(CASE).sort_index()
    assert cases.index.equals(expected.index)
    np.testing.assert_allclose(cases[['shape_success', 'shape_log_ratio']], expected[['success', 'log_ratio']],
                               atol=1e-12, rtol=0)
    paired = cases.assign(success=cases.shape_success - cases.blind_success,
                          latency=cases.shape_log_ratio - cases.blind_log_ratio,
                          comparison='shape_specific_vs_shape_blind').reset_index()
    effects = summarize(paired)
    cols = ['shape_success', 'blind_success', 'shape_log_ratio', 'blind_log_ratio']
    strata = paired.groupby(['family', 'split', 'dtype', 'mode'])[cols].mean()
    families = strata.groupby(level=['family', 'dtype', 'mode']).mean().reset_index()
    overall = families.groupby(['dtype', 'mode'])[cols].mean().reset_index().assign(family='all')
    rates = pd.concat([families, overall])
    success = rates.assign(metric='success', shape_specific=100 * rates.shape_success,
                           shape_blind=100 * rates.blind_success)
    latency = rates.assign(metric='latency', shape_specific=np.exp(rates.shape_log_ratio),
                           shape_blind=np.exp(rates.blind_log_ratio))
    keys = ['family', 'dtype', 'mode', 'metric']
    rates = pd.concat([success, latency])[keys + ['shape_specific', 'shape_blind']]
    return effects.merge(rates, on=keys, validate='one_to_one')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='repository root')
    parser.add_argument('comparisons', type=Path, help='results/comparisons')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary = report(replay(args.root), args.comparisons / 'hardware-feedback/cases.csv.gz')
    path = args.output or args.comparisons / 'architecture-bridge/shape-blind-four.csv'
    path.parent.mkdir(exist_ok=True, parents=True)
    summary.to_csv(path, index=False)
    print(summary[summary.family == 'all'].to_string(index=False))
