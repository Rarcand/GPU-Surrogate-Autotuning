"""Transfer empirical candidate response surfaces with source-validated hardware weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.hardware_belief_replay import read_data, shrink
from analysis.surrogate.scripts.experiments.hardware_feedback import BUDGETS, KEYS, METRICS, replay, summarize

CONTRASTS = {'hardware_vs_uniform': {'hardware': 1, 'uniform': -1},
             'hardware_vs_resource': {'hardware': 1, 'resource': -1}}


def shape_geometry(shapes):
    fields = [json.loads(shape.split(':', 1)[1]) for shape in shapes]
    categories = sorted(set(fields[0]).intersection({'causal', 'locality'}))
    columns = sorted(set(fields[0]).difference(categories))
    assert all(set(f) == set(fields[0]) for f in fields)
    coordinates = np.log2([[float(f[c]) for c in columns] for f in fields])
    assert np.isfinite(coordinates).all()
    distance = np.sum((coordinates[:, None] - coordinates[None, :])**2, axis=2)
    matches = np.ones_like(distance, dtype=bool)
    for column in categories:
        category = np.array([f[column] for f in fields])
        matches &= category[:, None] == category[None, :]
    return distance, matches


def shape_kernel(distance, matches, queries, train):
    squared = distance[np.ix_(queries, train)].copy()
    eligible = queries[:, None] != train[None, :]
    category = matches[np.ix_(queries, train)] & eligible
    eligible &= category | ~category.any(axis=1, keepdims=True)
    squared[~eligible] = np.inf
    count = eligible.sum(axis=1)
    assert count.min() > 0
    ordered = np.sort(squared, axis=1)
    bandwidth_squared = ordered[np.arange(len(queries)), np.minimum(count, 4) - 1]
    # Row-centering preserves normalized Gaussian weights for narrow bandwidths.
    weights = np.exp(-0.5 * (squared - ordered[:, :1]) / np.maximum(bandwidth_squared[:, None], 1e-12))
    weights /= weights.sum(axis=1, keepdims=True)
    assert np.allclose(weights.sum(axis=1), 1) and not weights[~eligible].any()
    return weights


def donor_weights(descriptors, sources, query):
    squared = ((descriptors[sources] - descriptors[query]) ** 2).mean(axis=1)
    weights = 1 / (0.25 + squared)
    return weights / weights.sum()


def fit_mixture(profiles, inner_kernel, descriptors):
    """All arrays contain outer-source devices and outer-training shapes only."""
    interpolated = inner_kernel @ profiles
    blind_errors, shifts = [], []
    for holdout in range(len(profiles)):
        donors = np.delete(np.arange(len(profiles)), holdout)
        uniform = interpolated[donors].mean(axis=0)
        hardware = np.average(interpolated[donors], axis=0,
                              weights=donor_weights(descriptors, donors, holdout))
        blind_errors.append(profiles[holdout] - uniform)
        shifts.append(hardware - uniform)
    residual, shift = np.stack(blind_errors), np.stack(shifts)
    denominator = np.sum(shift**2)
    rounding_floor = 64 * np.finfo(float).eps**2 * np.sum(profiles**2)
    alpha = np.clip(np.sum(residual * shift) / denominator, 0, 1) if denominator > rounding_floor else 0.
    flat = residual.reshape(-1, residual.shape[-1])
    covariance = shrink(flat.T @ flat / len(flat)) + 25
    mse = [np.mean((residual - weight * shift)**2) for weight in (0, alpha, 1)]
    return alpha, covariance, mse


def run(root, specification):
    data, splits, hardware = read_data(root)
    specs = pd.read_csv(specification).set_index('device')
    pieces, diagnostics = [], []
    for (family, dtype), block in data.groupby(['kernel_family', 'dtype']):
        devices, shapes, candidates = [sorted(block[key].unique()) for key in ('device', 'shape', 'candidate')]
        index = pd.MultiIndex.from_product([devices, shapes, candidates, range(3)],
                                            names=['device', 'shape', 'candidate', 'pass_index'])
        times = block.set_index(index.names)[['graph_median_ms', 'individual_median_ms']].reindex(index)
        values = times.to_numpy().reshape(len(devices), len(shapes), len(candidates), 3, 2)
        assert np.isfinite(values).all() and values.min() > 0
        descriptors = np.log2([[hardware[d]['sm_count'], hardware[d]['l2_cache_bytes'],
                                specs.at[d, 'bandwidth_gbs'], specs.at[d, 'unified_pool_kib']] for d in devices])
        distance, categories = shape_geometry(shapes)
        seen_test = set()
        for split, assignment in splits.items():
            train = np.array([i for i, shape in enumerate(shapes) if assignment[shape] == 'train'])
            test = np.array([i for i, shape in enumerate(shapes) if assignment[shape] == 'test'])
            assert not seen_test.intersection(test) and not set(train).intersection(test)
            seen_test.update(test)
            inner = shape_kernel(distance, categories, train, train)
            outer = shape_kernel(distance, categories, test, train)
            for target, device in enumerate(devices):
                sources = np.delete(np.arange(len(devices)), target)
                weights = donor_weights(descriptors, sources, target)
                for m, mode in enumerate(('graph', 'individual')):
                    profiles = np.log(np.median(values[..., m][sources][:, train], axis=-1))
                    profiles -= profiles.mean(axis=-1, keepdims=True)
                    alpha, covariance, mse = fit_mixture(profiles, inner, descriptors[sources])
                    surfaces = outer @ profiles
                    uniform = surfaces.mean(axis=0)
                    weighted = np.average(surfaces, axis=0, weights=weights)
                    means = {'uniform': uniform, 'hardware': uniform + alpha * (weighted - uniform)}
                    diagnostics.append((family, dtype, split, device, mode, len(train), len(sources),
                                        alpha, *mse, json.dumps(dict(zip(np.array(devices)[sources], weights)))))
                    test_index = pd.MultiIndex.from_product(
                        [[shapes[i] for i in test], BUDGETS], names=['shape', 'budget'])
                    for policy, mean in means.items():
                        scores = replay(mean, covariance, values[target, test, :, :, m], adaptive=True)
                        piece = pd.DataFrame(scores.reshape(-1, 2), index=test_index, columns=METRICS)
                        pieces.append(piece.reset_index().assign(family=family, dtype=dtype, split=split,
                                                                  device=device, mode=mode, policy=policy))
    diagnostics = pd.DataFrame(diagnostics, columns=[
        'family', 'dtype', 'split', 'device', 'mode', 'training_shapes', 'source_devices', 'alpha',
        'inner_uniform_mse', 'inner_shrunk_mse', 'inner_hardware_mse', 'unshrunk_donor_weights'])
    return pd.concat(pieces, ignore_index=True), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'device_specs', 'feedback_cases', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases, folds = run(args.root, args.device_specs)
    keys = KEYS + ['device', 'dtype', 'mode', 'budget']
    baseline = pd.read_csv(args.feedback_cases).query("policy == 'target_adaptive'").assign(policy='resource')
    index = cases.loc[cases.policy == 'uniform', keys].sort_values(keys).reset_index(drop=True)
    assert index.equals(baseline[keys].sort_values(keys).reset_index(drop=True))
    cases = pd.concat([cases, baseline], ignore_index=True)
    assert len(cases) == 3582 * 2 * len(BUDGETS) * 3
    assert not cases.duplicated(keys + ['policy']).any()
    assert np.isfinite(cases[list(METRICS)]).all().all()
    assert (folds.inner_shrunk_mse <= folds.inner_uniform_mse + 1e-12).all()
    args.output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output / 'source-validation.csv', index=False)
    cases.to_csv(args.output / 'cases.csv.gz', index=False)
    summary = summarize(cases, 'all', contrasts=CONTRASTS)
    pd.DataFrame(summary, columns=['group', 'mode', 'budget', 'metric', 'contrast', 'effect',
                                   'sim95_low', 'sim95_high']).to_csv(args.output / 'summary.csv', index=False)
    tables = []
    for dimension in ('all', 'family', 'device', 'dtype'):
        groups = [('all', cases)] if dimension == 'all' else cases.groupby(dimension)
        for group, part in groups:
            keys = KEYS + ['mode', 'budget', 'policy']
            shapes = part.groupby(keys + ['dtype'])[list(METRICS)].mean().groupby(keys).mean()
            strata = shapes.groupby(level=['family', 'split', 'mode', 'budget', 'policy']).mean()
            rates = strata.groupby(level=['mode', 'budget', 'policy']).mean()
            rates['near_best_pct'] = 100 * rates.pop('success')
            rates['selected_over_best'] = np.exp(rates.pop('log_ratio'))
            tables.append(rates.reset_index().assign(grouping=dimension, group=group))
    pd.concat(tables, ignore_index=True).to_csv(args.output / 'rates.csv', index=False)


if __name__ == '__main__':
    main()
