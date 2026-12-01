"""Replay source-trained portfolios against Table II's source-average fixed list."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.architecture_ablation import order_four
from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data, shrink
from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family
from analysis.surrogate.scripts.reporting.architecture_bridge import CASE, summarize
from analysis.surrogate.scripts.reporting.independent_random import BUDGET, MODES, PASS_PAIRS, TOLERANCE

METRICS = ['success', 'log_ratio']
POLICIES = ['average_fixed', 'portfolio_coverage', 'portfolio_log_loss']
LOCAL = 'portfolio_nearest_eight'
LOCALITY_PENALTY = 2.0


def shape_distances(train, test):
    def descriptors(group):
        return json.loads(group.split(':', 1)[1])

    train_specs = [descriptors(shape) for shape in train]
    test_specs = [descriptors(shape) for shape in test]
    fields = sorted(set().union(*(d.keys() for d in train_specs)) - {'locality'})

    def numeric(specs):
        return np.asarray([[math.log1p(float(d.get(f, 0))) for f in fields] for d in specs])

    train_x, test_x = numeric(train_specs), numeric(test_specs)
    spread = train_x.std(axis=0)
    scale = np.where(spread < .1, 1., spread)
    distances = np.linalg.norm((test_x[:, None] - train_x[None, :]) / scale, axis=2)
    locality_match = np.array([[source.get('locality') == target.get('locality')
                                for source in train_specs] for target in test_specs])
    return distances + LOCALITY_PENALTY * (~locality_match)


def greedy_portfolio(training):
    """Maximize new 5%-covered source tasks; ties minimize mean best log slowdown."""
    actual = training.reshape(-1, training.shape[-1])
    if actual.shape[1] < BUDGET:
        raise ValueError('A requested budget exceeds the family candidate grid')
    if np.any(actual <= 0) or not np.isfinite(actual).all():
        raise ValueError('Expected positive finite source timings')
    loss = np.log(actual / actual.min(axis=1, keepdims=True))
    incumbent = np.full(len(actual), np.inf)
    remaining = list(range(loss.shape[1]))
    order = []
    for _ in range(BUDGET):
        combined = np.minimum(incumbent[:, None], loss[:, remaining])
        hits = (combined <= np.log1p(.05 + 1e-12)).sum(axis=0)
        mean = combined.mean(axis=0)
        best = min(range(len(remaining)), key=lambda j: (-hits[j], mean[j], remaining[j]))
        index = remaining.pop(best)
        order.append(index)
        incumbent = np.minimum(incumbent, loss[:, index])
    return order


def latency_portfolio(training):
    """Greedily minimize mean log slowdown of the best member, breaking ties by index."""
    tasks = training.reshape(-1, training.shape[-1])
    loss = np.log(tasks / tasks.min(axis=1, keepdims=True))
    best_loss = np.full(len(tasks), np.inf)
    order = []
    for _ in range(BUDGET):
        mean_loss = np.minimum(best_loss[:, None], loss).mean(axis=0)
        mean_loss[order] = np.inf
        index = int(mean_loss.argmin())
        order.append(index)
        best_loss = np.minimum(best_loss, loss[:, index])
    return order


def retain(order, times):
    """Each test shape retains the first selection-pass minimum in its ordered list."""
    rows = np.arange(len(times))
    order = np.broadcast_to(order, (len(times), BUDGET))
    ratios = times / times.min(axis=1, keepdims=True)
    score = np.zeros((len(rows), 2))
    for p, q in PASS_PAIRS:
        measured = times[rows[:, None], order, p]
        winner = order[rows, measured.argmin(axis=1)]
        ratio = ratios[rows, winner, q]
        score[:, 0] += ratio <= 1 + TOLERANCE
        score[:, 1] += np.log(ratio)
    return score / len(PASS_PAIRS)


def replay(root):
    timings, splits, hardware = read_data(root)
    cases, portfolios = [], []
    for (family, dtype), block in timings.groupby(['kernel_family', 'dtype']):
        devices, shapes, candidates = [sorted(block[col].unique()) for col in ('device', 'shape', 'candidate')]
        dims = len(devices), len(shapes), len(candidates)
        idx = pd.MultiIndex.from_product([devices, shapes, candidates, range(3)],
                                         names=['device', 'shape', 'candidate', 'pass_index'])
        columns = [m + '_median_ms' for m in MODES]
        times = block.set_index(idx.names)[columns].reindex(idx).to_numpy().reshape(*dims, 3, len(MODES))
        assert np.isfinite(times).all() and times.min() > 0
        templates = [{**hardware[d], **json.loads(s.split(':', 1)[1]), **json.loads(c),
                      'kernel_family': family, 'dtype': 'float16'}  # Both formats have two-byte elements.
                     for d in devices for s in shapes for c in candidates]
        geometry, resources, _ = features_for_family(templates)
        features = np.log1p(np.column_stack((geometry, resources))).reshape(*dims, -1)
        for split, assignment in splits.items():
            train = [i for i, s in enumerate(shapes) if assignment[s] == 'train']
            test = [i for i, s in enumerate(shapes) if assignment[s] == 'test']
            distances = shape_distances([shapes[i] for i in train], [shapes[i] for i in test])
            nearest = np.argsort(distances, axis=1, kind='stable')[:, :8]
            assert nearest.shape == (len(test), 8)
            for d, device in enumerate(devices):
                sources = np.delete(np.arange(len(devices)), d)
                for m, mode in enumerate(MODES):
                    fold = dict(family=family, dtype=dtype, split=split, device=device, mode=mode)
                    labels = np.median(times[..., m][sources][:, train], axis=-1)
                    predict, covariances = fit_mean(features[sources][:, train], labels)
                    mean = predict(features[:, test])[sources].mean(axis=0)
                    covariance = shrink(covariances.mean(axis=0)) + 25
                    orders = [order_four(mean, covariance, mean), greedy_portfolio(labels)[:BUDGET],
                              latency_portfolio(labels),
                              [greedy_portfolio(labels[:, neighbors])[:BUDGET] for neighbors in nearest]]
                    for policy, order in zip([*POLICIES, LOCAL], orders):
                        scores = retain(order, times[d, test, :, :, m])
                        frame = pd.DataFrame(scores, columns=METRICS)
                        cases.append(frame.assign(**fold, policy=policy, shape=[shapes[i] for i in test]))
                        if policy in POLICIES[1:]:
                            portfolios.extend(dict(**fold, policy=policy, rank=r, candidate=candidates[c])
                                              for r, c in enumerate(order, start=1))
    return pd.concat(cases, ignore_index=True), pd.DataFrame(portfolios)


def analyze(cases, root, policies):
    frozen = pd.read_csv(root / 'results/comparisons/hardware-feedback/cases.csv.gz')
    reference = frozen.query("budget == 4 and policy == 'average_fixed'").set_index(CASE)[METRICS].sort_index()
    wide = cases.pivot(index=CASE, columns='policy', values=METRICS)
    assert len(wide) == 7164 and reference.index.equals(wide.index)
    assert np.isfinite(wide.to_numpy()).all() and cases['shape'].nunique() == 398
    fixed = wide.xs('average_fixed', axis=1, level='policy')
    np.testing.assert_allclose(fixed.to_numpy(), reference.to_numpy(), atol=1e-12, rtol=0)

    effects = []
    for policy in policies[1:]:
        diff = fixed - wide.xs(policy, axis=1, level='policy')
        effects.append(diff.rename(columns={'log_ratio': 'latency'}).assign(comparison='average_fixed_vs_' + policy))
    intervals = summarize(pd.concat(effects).reset_index())

    cells = cases.groupby(['family', 'split', 'dtype', 'mode', 'policy'])[METRICS].mean()
    family = cells.groupby(level=['family', 'dtype', 'mode', 'policy']).mean().reset_index()
    overall = family.groupby(['dtype', 'mode', 'policy'])[METRICS].mean().reset_index().assign(family='all')
    rates = pd.concat([family, overall], ignore_index=True)
    rates['near_best_pct'] = 100 * rates.pop('success')
    rates['selected_over_best'] = np.exp(rates.pop('log_ratio'))
    return rates, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='repository root')
    parser.add_argument('output', type=Path, help='directory for matched-portfolio-*.csv')
    args = parser.parse_args()
    cases, portfolios = replay(args.root)
    rates, intervals = analyze(cases[cases.policy.isin(POLICIES)], args.root, POLICIES)
    sensitivity = ['average_fixed', LOCAL]
    local_rates, local_effects = analyze(cases[cases.policy.isin(sensitivity)], args.root, sensitivity)
    local_rates = local_rates[local_rates.policy == LOCAL].melt(
        id_vars=['family', 'dtype', 'mode'], value_vars=['near_best_pct', 'selected_over_best'],
        var_name='absolute_metric', value_name='portfolio_outcome')
    local_rates['metric'] = local_rates.absolute_metric.map({'near_best_pct': 'success', 'selected_over_best': 'latency'})
    local = local_effects.merge(local_rates, on=['family', 'dtype', 'mode', 'metric'], validate='one_to_one')
    args.output.mkdir(exist_ok=True, parents=True)
    for name, frame in [('orders', portfolios), ('rates', rates), ('effects', intervals), ('nearest-eight', local)]:
        frame.to_csv(args.output / f'matched-portfolio-{name}.csv', index=False)


if __name__ == '__main__':
    main()
