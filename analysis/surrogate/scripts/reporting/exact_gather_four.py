"""Evaluate all four-candidate gather portfolios on the source training folds."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.hardware_belief_replay import read_data
from analysis.surrogate.scripts.experiments.resource_state_calibration import grid
from analysis.surrogate.scripts.reporting.architecture_bridge import CASE, PANEL, summarize
from analysis.surrogate.scripts.reporting.independent_random import BUDGET, MODES, TOLERANCE
from analysis.surrogate.scripts.reporting.matched_portfolio_four import greedy_portfolio, METRICS, latency_portfolio, retain


def choose_sets(training, subsets):
    tasks = training.reshape(-1, training.shape[-1])
    loss = np.log(tasks / tasks.min(axis=1, keepdims=True))
    # Each row is one candidate set and each column one source GPU/shape grid.
    best = np.minimum.reduce([loss[:, ids].T for ids in subsets.T])
    hits = (best <= np.log1p(TOLERANCE)).sum(axis=1)
    mean = best.mean(axis=1)
    for objective, greedy in [('coverage', greedy_portfolio), ('log_loss', latency_portfolio)]:
        # Subsets are lexicographically sorted. A final tie takes the first subset.
        eligible = np.flatnonzero(hits == hits.max()) if objective == 'coverage' else np.arange(len(mean))
        pick = eligible[mean[eligible].argmin()]
        remaining = subsets[pick].tolist()
        # Apply the same source-only greedy trial ordering within the selected set.
        incumbent = np.full(len(tasks), np.inf)
        order = []
        while remaining:
            next_loss = np.minimum(incumbent[:, None], loss[:, remaining])
            gains = (next_loss <= np.log1p(TOLERANCE)).sum(axis=0)
            costs = next_loss.mean(axis=0)
            index = min(range(len(remaining)),
                        key=lambda i: (-gains[i] if objective == 'coverage' else 0, costs[i], remaining[i]))
            order.append(remaining.pop(index))
            incumbent = next_loss[:, index]

        greedy_order = greedy(training)[:BUDGET]
        greedy_set = np.flatnonzero((subsets == sorted(greedy_order)).all(axis=1)).item()
        if set(order) == set(greedy_order):
            assert order == greedy_order
        if objective == 'coverage' and hits[pick] != hits[greedy_set]:
            assert hits[pick] > hits[greedy_set]
        else:
            assert mean[pick] <= mean[greedy_set] + 1e-13
        yield objective, order, dict(training_grids=len(tasks), exact_hits=hits[pick],
                                     greedy_hits=hits[greedy_set], exact_mean_log_loss=mean[pick],
                                     greedy_mean_log_loss=mean[greedy_set],
                                     same_set_as_greedy=bool(set(order) == set(greedy_order)))


def dimension_cluster_intervals(paired, draws=20000):
    """Bootstrap gather dimension tuples jointly across ranges and locality variants."""
    values = paired.melt(id_vars=CASE + ['comparison'], value_vars=['success', 'latency'],
                         var_name='metric', value_name='effect')
    panel = values.groupby(['split', 'shape'] + PANEL).effect.mean().unstack(PANEL)
    assert panel.shape == (40, 16) and np.isfinite(panel.to_numpy()).all()
    dimensions = []
    for shape in panel.index.get_level_values('shape'):
        fields = json.loads(shape.split(':', 1)[1])
        del fields['locality']
        dimensions.append(json.dumps(fields, sort_keys=True))
    tuples, cluster = np.unique(dimensions, return_inverse=True)
    assert len(tuples) == 18
    splits = panel.index.get_level_values('split')
    masks = [splits == name for name in splits.unique()]
    rng = np.random.default_rng(337039)
    probability = np.full(len(tuples), 1 / len(tuples))
    weights = rng.multinomial(len(tuples), probability, size=draws)
    # A tuple spanning both ranges has the same multiplicity in each. Both
    # range means must be defined, so redraw samples missing an entire range.
    while True:
        counts = weights[:, cluster]
        empty = np.logical_or.reduce([counts[:, mask].sum(axis=1) == 0 for mask in masks])
        if not empty.any():
            break
        weights[empty] = rng.multinomial(len(tuples), probability, size=empty.sum())

    points, samples = [], []
    for mask in masks:
        workloads = panel.to_numpy()[mask]
        local = counts[:, mask]
        points.append(workloads.mean(axis=0))
        samples.append((local @ workloads) / local.sum(axis=1, keepdims=True))
    point = np.mean(points, axis=0)
    sample = np.mean(samples, axis=0)
    se = sample.std(axis=0, ddof=1)
    deviation = np.divide(abs(sample - point), se, out=np.zeros_like(sample), where=se > 1e-12)
    cutoff = np.quantile(deviation.max(axis=1), .95)
    bounds = np.stack([point, point - cutoff * se, point + cutoff * se], axis=1)
    latency = panel.columns.get_level_values('metric') == 'latency'
    bounds[latency] = np.expm1(bounds[latency])
    return pd.DataFrame(100 * bounds, index=panel.columns,
                        columns=['effect', 'global95_low', 'global95_high']).reset_index().assign(
                            shapes=len(panel), dimension_tuples=len(tuples))


def run(root):
    timings, splits, hardware = read_data(root)
    probes = pd.read_csv(root / 'results/comparisons/fixed-probe-sensitivity/probe-paths.csv.gz').query("family == 'gather'").set_index(CASE)
    reference = pd.read_csv(root / 'results/comparisons/hardware-feedback/cases.csv.gz').query(
            "family == 'gather' and policy == 'average_fixed' and budget == 4").set_index(CASE)
    outcomes, orders = [], []
    subsets = np.array(list(itertools.combinations(range(20), BUDGET)))
    assert subsets.shape == (4845, BUDGET)
    for dtype, block in timings[timings.kernel_family == 'gather'].groupby('dtype'):
        devices, shapes, candidates, _, _, times = grid(block, hardware, 'gather')
        assert len(candidates) == 20
        for split, assignment in splits.items():
            train = [i for i, s in enumerate(shapes) if assignment[s] == 'train']
            test = [i for i, s in enumerate(shapes) if assignment[s] == 'test']
            names = [shapes[i] for i in test]
            assert len(test) == 20
            for d, device in enumerate(devices):
                sources = np.delete(np.arange(len(devices)), d)
                for m, mode in enumerate(MODES):
                    fold = dict(family='gather', split=split, dtype=dtype, device=device, mode=mode)
                    index = pd.MultiIndex.from_frame(pd.DataFrame(dict(shape=names, **fold))[CASE])
                    observed = times[d, test, :, :, m]
                    fixed_order = probes.loc[index, [f'probe_{i+1}' for i in range(BUDGET)]].to_numpy()
                    fixed = retain(fixed_order, observed)
                    np.testing.assert_allclose(fixed, reference.loc[index, METRICS], rtol=0, atol=1e-12)
                    training = np.median(times[..., m][sources][:, train], axis=-1)
                    for objective, order, diagnostics in choose_sets(training, subsets):
                        exact = retain(order, observed)
                        result = pd.DataFrame(dict(shape=names, comparison=objective, **fold))
                        result[['fixed_success', 'fixed_log']] = fixed
                        result[['exact_success', 'exact_log']] = exact
                        outcomes.append(result)
                        orders.append(dict(**fold, objective=objective, **diagnostics,
                                           **{f'probe_{i+1}': candidates[c] for i, c in enumerate(order)}))
    cases = pd.concat(outcomes)
    assert len(orders) == 72 and len(cases) == 1440 and cases['shape'].nunique() == 40
    assert not cases.duplicated(CASE + ['comparison']).any()
    paired = cases.assign(success=cases.fixed_success - cases.exact_success, latency=cases.fixed_log - cases.exact_log)
    effects = summarize(paired)
    effects = effects[effects.family == 'gather'].drop(columns=['family7_low', 'family7_high'])
    metrics = ['fixed_success', 'fixed_log', 'exact_success', 'exact_log']
    keys = ['dtype', 'mode', 'comparison']
    rates = cases.groupby(keys + ['split'])[metrics].mean().groupby(keys).mean().reset_index()
    success = rates.assign(metric='success', fixed_outcome=100*rates.fixed_success, exact_outcome=100*rates.exact_success)
    latency = rates.assign(metric='latency', fixed_outcome=np.exp(rates.fixed_log), exact_outcome=np.exp(rates.exact_log))
    effects = effects.merge(pd.concat([success, latency])[keys + ['metric', 'fixed_outcome', 'exact_outcome']],
                            on=keys + ['metric'], validate='one_to_one')
    return effects, pd.DataFrame(orders), dimension_cluster_intervals(paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    effects, orders, clustered = run(args.root)
    args.output.mkdir(exist_ok=True, parents=True)
    effects.to_csv(args.output / 'exact-gather-four.csv', index=False)
    orders.to_csv(args.output / 'exact-gather-four-orders.csv', index=False)
    clustered.to_csv(args.output / 'exact-gather-four-dimension-clusters.csv', index=False)
