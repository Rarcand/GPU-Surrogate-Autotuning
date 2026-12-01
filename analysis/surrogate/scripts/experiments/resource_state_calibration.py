"""Condition the existing resource-aware Gaussian on reusable target-workload contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.architecture_ablation import query_order
from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data, shrink
from analysis.surrogate.scripts.experiments.hardware_feedback import KEYS, METRICS, summarize
from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family

BUDGETS = (1, 4)
COST = {'hardware_mean': 0, 'own': 2, 'other': 12, 'all': 14}
CONTRASTS = {name: {name: 1, 'hardware_mean': -1} for name in ('own', 'other', 'all')}
CONTRASTS['all_vs_own'] = {'all': 1, 'own': -1}
CONTRASTS['all_vs_other'] = {'all': 1, 'other': -1}


def grid(block, hardware, family):
    devices, shapes, candidates = [sorted(block[c].unique()) for c in ('device', 'shape', 'candidate')]
    dims = len(devices), len(shapes), len(candidates)
    index = pd.MultiIndex.from_product([devices, shapes, candidates, range(3)],
                                       names=['device', 'shape', 'candidate', 'pass_index'])
    vals = block.set_index(index.names)[['graph_median_ms', 'individual_median_ms']].reindex(index)
    times = vals.to_numpy().reshape(*dims, 3, 2)
    if not np.isfinite(times).all() or times.min() <= 0:
        raise ValueError(f'Incomplete grid for {family}')
    coords = pd.DataFrame([json.loads(s.split(':', 1)[1]) for s in shapes])
    # Both tested precisions use the resource feature builder's two-byte storage geometry.
    templates = [{**hardware[d], **json.loads(s.split(':', 1)[1]), **json.loads(c),
                  'kernel_family': family, 'dtype': 'float16'} for d in devices for s in shapes for c in candidates]
    geom, resources, _ = features_for_family(templates)
    features = np.log1p(np.column_stack((geom, resources))).reshape(*dims, -1)
    for col in coords:
        if col != 'locality' and col != 'causal':
            coords[col] = np.log2(coords[col])
    coords = pd.get_dummies(coords, dtype=float).to_numpy(dtype=float)
    return devices, shapes, candidates, coords, features, times


def fit_block(block, assignment, device, mode):
    devices, shapes, configs, coords, features, times = block
    target = devices.index(device)
    src = np.delete(np.arange(len(devices)), target)
    train = np.array([i for i, s in enumerate(shapes) if assignment[s] == 'train'])
    test = np.array([i for i, s in enumerate(shapes) if assignment[s] == 'test'])
    # Choose a typical reference workload from the training shape range without target labels.
    x = coords[train]
    scales = x.std(axis=0)
    standardized = (x - x.mean(axis=0)) / np.where(scales > 1e-9, scales, 1.)
    k = np.sum(standardized**2, axis=1).argmin()
    reference = train[k]
    mode_times = times[..., mode]
    src_labels = np.median(mode_times[src][:, train], axis=-1)
    x_source = features[src][:, train]
    predict, covs = fit_mean(x_source, src_labels)
    base = shrink(covs.mean(axis=0))
    res = np.log(src_labels / src_labels.min(axis=-1, keepdims=True)) - predict(x_source)
    res -= res.mean(axis=-1, keepdims=True)
    # Decompose the existing residual covariance, retaining its marginal value exactly.
    average = res.mean(axis=1)
    load = np.sqrt(.75 / len(src)) * (average - average.mean(axis=0)).T
    local = base - load @ load.T
    if np.linalg.eigvalsh(local).min() < -1e-10:
        raise ValueError('Invalid local residual covariance')
    a, b = np.triu_indices(len(configs), 1)
    h = load[a] - load[b]
    signal = np.square(h).sum(axis=1)
    variance = local[a, a] + local[b, b] - 2 * local[a, b] + 2 * .05**2
    pair = (signal / variance).argmax()
    a, b = a[pair], b[pair]
    # The source-average residual at the anchor accounts for a common shape error.
    ref_mean = predict(features[target, reference]) + res[:, k].mean(axis=0)
    expected = ref_mean[a] - ref_mean[b]
    observed = np.log(times[target, reference, a, :, mode] / times[target, reference, b, :, mode])
    return dict(test=[shapes[i] for i in test], times=mode_times[target, test],
                prior=predict(features[target, test]), base=base, load=load, local=local,
                anchor=shapes[reference], a=configs[a], b=configs[b], h=h[pair],
                variance=variance[pair], residual=observed - expected, expected=expected)


def parameters(model, references):
    prior, base = model['prior'], model['base']
    if not references:
        return np.broadcast_to(prior, (3, *prior.shape)), base + 25
    H = np.stack([ref['h'] for ref in references])
    variance = np.array([ref['variance'] for ref in references])
    innovation = np.stack([ref['residual'] for ref in references])
    precision = np.eye(H.shape[1]) + H.T @ (H / variance[:, None])
    covariance = np.linalg.solve(precision, np.eye(len(precision)))
    mean = covariance @ H.T @ (innovation / variance[:, None])
    load = model['load']
    means = prior[None] + (load @ mean).T[:, None, :]
    return means, model['local'] + load @ covariance @ load.T + 25


def replay(model, references):
    means, covariance = parameters(model, references)
    times = model['times']
    n = len(times)
    rows = np.arange(n)
    values = np.zeros((n, len(BUDGETS), 2))
    for p, mean in enumerate(means):
        observed = times[:, :, p]
        order = query_order(mean, covariance, np.log(observed), max(BUDGETS))
        for i, budget in enumerate(BUDGETS):
            tried = order[:, :budget]
            winner = tried[rows, observed[rows[:, None], tried].argmin(axis=1)]
            for q in range(3):
                if p != q:
                    score = times[:, :, q]
                    ratio = score[rows, winner] / score.min(axis=1)
                    values[:, i, 0] += ratio <= 1.05 + 1e-12
                    values[:, i, 1] += np.log(ratio)
    return values / 6


def run(root):
    data, splits, hw = read_data(root)
    cases, anchors = [], []
    for dtype, frame in data.groupby('dtype'):
        grids = {f: grid(g, hw, f) for f, g in frame.groupby('kernel_family')}
        for split, assignment in splits.items():
            for device in sorted(frame.device.unique()):
                for m, mode in enumerate(('graph', 'individual')):
                    models = {f: fit_block(g, assignment, device, m) for f, g in grids.items()}
                    for family, model in models.items():
                        assert assignment[model['anchor']] == 'train' and model['anchor'] not in model['test']
                        anchors.append(dict(dtype=dtype, split=split, device=device, mode=mode, family=family,
                                            shape=model['anchor'], a=model['a'], b=model['b'],
                                            expected_log_ratio=model['expected'], local_variance=model['variance'],
                                            signal_variance=model['h'] @ model['h']))
                        refs = {'hardware_mean': [], 'own': [model], 'all': list(models.values()),
                                'other': [r for f, r in models.items() if f != family]}
                        for arm, selected in refs.items():
                            assert 2 * len(selected) == COST[arm]
                            values = replay(model, selected)
                            index = pd.MultiIndex.from_product([model['test'], BUDGETS], names=['shape', 'budget'])
                            out = pd.DataFrame(values.reshape(-1, 2), index=index, columns=METRICS)
                            cases.append(out.reset_index().assign(family=family, dtype=dtype, split=split,
                                device=device, mode=mode, policy=arm, calibration_timings=COST[arm]))
    return pd.concat(cases, ignore_index=True), pd.DataFrame(anchors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases, anchors = run(args.root)
    if (len(cases) != 3582 * 2 * len(BUDGETS) * len(COST)
            or cases.duplicated(KEYS + ['device', 'dtype', 'mode', 'budget', 'policy']).any()):
        raise ValueError('Incomplete case panel')
    args.output.mkdir(exist_ok=True, parents=True)
    cases.to_csv(args.output / 'cases.csv.gz', index=False, compression={'method':'gzip', 'mtime':0})
    anchors.to_csv(args.output / 'anchors.csv', index=False)
    summaries, rates = [], []
    for group, part in [('all', cases), *cases.groupby('family'), *cases.groupby('dtype'), *cases.groupby('device')]:
        summaries.extend(summarize(part, group, contrasts=CONTRASTS, budgets=BUDGETS))
        keys = KEYS + ['mode', 'budget', 'policy']
        units = part.groupby(keys + ['dtype'])[list(METRICS)].mean().groupby(keys).mean()
        blocks = units.groupby(level=['family', 'split', 'mode', 'budget', 'policy']).mean()
        rate = blocks.groupby(level=['mode', 'budget', 'policy']).mean().reset_index()
        rate['near_best_pct'] = 100 * rate.pop('success')
        rate['selected_over_best'] = np.exp(rate.pop('log_ratio'))
        rates.append(rate.assign(group=group))
    columns = ['group', 'mode', 'budget', 'metric', 'contrast', 'effect', 'sim95_low', 'sim95_high']
    pd.DataFrame(summaries, columns=columns).to_csv(args.output / 'summary.csv', index=False)
    pd.concat(rates, ignore_index=True).to_csv(args.output / 'rates.csv', index=False)


if __name__ == '__main__':
    main()
