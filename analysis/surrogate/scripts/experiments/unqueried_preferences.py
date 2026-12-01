"""Score alternative latency updates on the same four probes and unqueried pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.architecture_ablation import condition, order_four
from analysis.surrogate.scripts.experiments.hardware_belief_replay import (
    fit_mean, posterior, read_data, shrink,
)
from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family

ARMS = ('prior', 'offset', 'gaussian', 'anchored', 'neighbor', 'uniform')
METRICS = ('accuracy_all', 'accuracy_gap5', 'mean_abs_log_error')
DECISIONS = ('recommend_success', 'recommend_ratio')
DEPLOYMENT = ('final_success', 'final_ratio')
FIELDS = ('pairs', 'pairs_gap5', 'credit', 'credit_gap5', 'mean_abs_log_error', *DECISIONS,
          *DEPLOYMENT, 'incumbent_success', 'incumbent_ratio')
TRANSITIONS = ('replaced', 'rescued', 'lost')
SCORE_FIELDS = FIELDS + TRANSITIONS
MODES = ('graph', 'individual')


def ridge(train, response, test, penalty):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-10] = 1.
    x = (train - center) / scale
    coef = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]),
                           x.T @ (response - response.mean()))
    return response.mean() + ((test - center) / scale) @ coef


def neighbor_forecast(source_log, ids, measured):
    """Match by the relative latencies of the four probes on source training grids."""
    forecasts = []
    for probe_ids, target in zip(ids, measured):
        source_probes = source_log[:, probe_ids]
        offsets = (target - source_probes).mean(axis=1)
        residuals = source_probes + offsets[:, None] - target
        distances = np.sum(residuals ** 2, axis=1)
        nearest = np.argsort(distances, kind='stable')[:4]
        forecasts.append((source_log[nearest] + offsets[nearest, None]).mean(axis=0))
    return np.stack(forecasts)


def score(mean, relative, residual_cov, passes, source_log, fixed_probes=None):
    n, count = mean.shape
    pair_left, pair_right = np.triu_indices(count - 4, k=1)
    rows = np.arange(n)[:, None]
    covariance = residual_cov + 25
    scores = np.zeros((n, len(ARMS), len(SCORE_FIELDS)))
    logs = np.log(passes)
    for p in range(3):
        seen = logs[:, p]
        probes = order_four(relative, covariance, seen) if fixed_probes is None else fixed_probes
        unseen = np.ones((n, count), dtype=bool)
        unseen[rows, probes] = False
        assert (unseen.sum(axis=1) == count - 4).all()
        full, _ = condition(mean, covariance, probes, seen)
        offset = (seen[rows, probes] - mean[rows, probes]).sum(axis=1) / (4 + .05**2 / 25)
        anchored = np.stack([posterior(mu, residual_cov, ids.tolist(), values, anchored=True)[0]
                             for mu, ids, values in zip(mean, probes, seen)])
        measured = seen[rows, probes]
        incumbent = probes[np.arange(n), measured.argmin(axis=1)]
        measured_unseen = seen[unseen].reshape(n, -1)
        improves = measured_unseen < seen[np.arange(n), incumbent][:, None]
        neighbor = neighbor_forecast(source_log, probes, measured)
        constant = np.broadcast_to(measured.mean(axis=1, keepdims=True), mean.shape)
        forecasts = [mean, mean + offset[:, None], full, anchored, neighbor, constant]
        for q in range(3):
            if q == p:
                continue
            truth = logs[:, q][unseen].reshape(n, -1)
            gap = truth[:, pair_left] - truth[:, pair_right]
            meaningful = np.abs(gap) > np.log1p(.05) + 1e-12
            actual_order = np.where(np.abs(gap) <= 1e-12, 0, np.sign(gap))
            ratios = np.exp(truth - truth.min(axis=1, keepdims=True))
            # Use the selection-pass times to decide whether each possible fifth
            # query replaces the incumbent. Its outcome is only scored on pass q.
            log_best = logs[:, q].min(axis=1, keepdims=True)
            incumbent_ratio = np.exp(logs[np.arange(n), q, incumbent][:, None] - log_best)
            final_ratios = np.where(improves, np.exp(truth - log_best), incumbent_ratio)
            for a, forecast in enumerate(forecasts):
                pred = forecast[unseen].reshape(n, -1)
                diff = pred[:, pair_left] - pred[:, pair_right]
                predicted_order = np.where(np.abs(diff) <= 1e-12, 0, np.sign(diff))
                credit = (1 + predicted_order * actual_order) / 2
                scores[:, a, 0] += len(pair_left)
                scores[:, a, 1] += meaningful.sum(axis=1)
                scores[:, a, 2] += credit.sum(axis=1)
                scores[:, a, 3] += (credit * meaningful).sum(axis=1)
                scores[:, a, 4] += np.abs(pred - truth).mean(axis=1) / 6
                # A uniform recommendation averages over every unmeasured candidate exactly.
                if ARMS[a] == 'uniform':
                    replaces = improves
                    selected = ratios
                    final = final_ratios
                else:
                    lowest = pred.argmin(axis=1)
                    replaces = improves[np.arange(n), lowest][:, None]
                    selected = ratios[np.arange(n), lowest][:, None]
                    final = final_ratios[np.arange(n), lowest][:, None]
                scores[:, a, 5] += (selected <= 1.05 + 1e-12).mean(axis=1) / 6
                scores[:, a, 6] += selected.mean(axis=1) / 6
                scores[:, a, 7] += (final <= 1.05 + 1e-12).mean(axis=1) / 6
                scores[:, a, 8] += final.mean(axis=1) / 6
                scores[:, a, 9] += (incumbent_ratio[:, 0] <= 1.05 + 1e-12) / 6
                scores[:, a, 10] += incumbent_ratio[:, 0] / 6
                incumbent_ok = incumbent_ratio <= 1.05 + 1e-12
                final_ok = final <= 1.05 + 1e-12
                scores[:, a, 11] += replaces.mean(axis=1) / 6
                scores[:, a, 12] += (final_ok & ~incumbent_ok).mean(axis=1) / 6
                scores[:, a, 13] += (incumbent_ok & ~final_ok).mean(axis=1) / 6
    np.testing.assert_array_equal(scores[:, 0, :4], scores[:, 1, :4])
    np.testing.assert_array_equal(scores[:, 0, 5:], scores[:, 1, 5:])
    return scores


def run(root, probe_policy='target-adaptive'):
    data, splits, hardware = read_data(root)
    pieces = []
    for (family, dtype), block in data.groupby(['kernel_family', 'dtype']):
        devices, shapes, candidates = [sorted(block[c].unique()) for c in ('device', 'shape', 'candidate')]
        dims = len(devices), len(shapes), len(candidates)
        idx = pd.MultiIndex.from_product([devices, shapes, candidates, range(3)],
                                         names=['device', 'shape', 'candidate', 'pass_index'])
        times = block.set_index(idx.names)[['graph_median_ms', 'individual_median_ms']].reindex(idx)
        times = times.to_numpy().reshape(*dims, 3, 2)
        assert np.isfinite(times).all() and times.min() > 0
        templates = [{**hardware[d], **json.loads(s.split(':', 1)[1]), **json.loads(c),
                      'kernel_family': family, 'dtype': 'float16'}
                     for d in devices for s in shapes for c in candidates]
        geometry, resources, _ = features_for_family(templates)
        features = np.log1p(np.column_stack((geometry, resources))).reshape(*dims, -1)
        shape_features = np.log1p(geometry).reshape(*dims, -1)[0].mean(axis=1)
        for split, assignment in splits.items():
            train = [i for i, s in enumerate(shapes) if assignment[s] == 'train']
            test = [i for i, s in enumerate(shapes) if assignment[s] == 'test']
            for target, device in enumerate(devices):
                source = np.delete(np.arange(len(devices)), target)
                for m, mode in enumerate(MODES):
                    labels = np.median(times[..., m][source][:, train], axis=-1)
                    predict, covs = fit_mean(features[source][:, train], labels)
                    relative = predict(features[target, test])
                    scale = ridge(shape_features[train], np.log(labels).mean(axis=(0, 2)),
                                  shape_features[test], penalty=30)
                    mean = relative - relative.mean(axis=1, keepdims=True) + scale[:, None]
                    residual_cov = shrink(covs.mean(axis=0))
                    fixed = None
                    if probe_policy == 'fixed-source-average':
                        source_profile = predict(features[:, test])[source].mean(axis=0)
                        fixed = order_four(source_profile, residual_cov + 25, source_profile)
                    scores = score(mean, relative, residual_cov,
                                   times[target, test, :, :, m].transpose(0, 2, 1),
                                   np.log(labels).reshape(-1, len(candidates)), fixed)
                    idx = pd.MultiIndex.from_product([[shapes[i] for i in test], ARMS],
                                                      names=['shape', 'arm'])
                    piece = pd.DataFrame(scores.reshape(-1, len(SCORE_FIELDS)), columns=SCORE_FIELDS, index=idx)
                    if fixed is not None:
                        for j, ids in enumerate(fixed.T, start=1):
                            piece[f'probe_{j}'] = np.repeat(ids, len(ARMS))
                    pieces.append(piece.reset_index().assign(family=family, dtype=dtype,
                                                             split=split, device=device, mode=mode))
    return pd.concat(pieces, ignore_index=True)


def retention_summary(cases):
    """Percentage of all trials, with equal family, split and precision weights."""
    metrics = ['incumbent_success', 'final_success', *TRANSITIONS]
    np.testing.assert_allclose(cases.final_success - cases.incumbent_success,
                               cases.rescued - cases.lost, atol=1e-12)
    keys = ['mode', 'arm', 'family', 'split', 'shape', 'dtype']
    rates = cases.groupby(keys)[metrics].mean()
    for level in ('dtype', 'shape', 'split'):
        keys.remove(level)
        rates = rates.groupby(keys).mean()
    overall = rates.groupby(['mode', 'arm']).mean().assign(family='all')
    summary = pd.concat([rates.reset_index(), overall.reset_index()], ignore_index=True)
    summary[metrics] *= 100
    return summary


def metric_values(totals):
    return np.stack((100 * totals[..., 2] / totals[..., 0],
                     100 * totals[..., 3] / totals[..., 1],
                     totals[..., 4], 100 * totals[..., 5], totals[..., 6],
                     100 * totals[..., 7], totals[..., 8],
                     100 * totals[..., 9], totals[..., 10]), axis=-1)


def summarize(cases):
    keys = ['family', 'split', 'shape', 'mode', 'arm']
    shapes = cases.groupby(keys + ['dtype'])[list(FIELDS)].mean().groupby(keys).mean()
    families = sorted(cases.family.unique())
    draws = 10000
    rng = np.random.default_rng(38171)
    point_estimates, bootstraps = [], []
    for family in families:
        split_points, split_boot = [], []
        for _, part in shapes.loc[family].groupby(level='split'):
            ordered = [part.xs((mode, a), level=('mode', 'arm')).sort_index().to_numpy()
                       for mode in MODES for a in ARMS]
            array = np.stack(ordered, axis=1).reshape(-1, len(MODES), len(ARMS), len(FIELDS))
            size = len(array)
            weights = rng.multinomial(size, np.full(size, 1 / size), size=draws) / size
            resampled = (weights @ array.reshape(size, -1)).reshape(draws, *array.shape[1:])
            split_points.append(metric_values(array.mean(axis=0)))
            split_boot.append(metric_values(resampled))
        point_estimates.append(np.mean(split_points, axis=0))
        bootstraps.append(np.mean(split_boot, axis=0))
    point_estimates.append(np.mean(point_estimates, axis=0))
    bootstraps.append(np.mean(bootstraps, axis=0))
    estimates = np.stack(point_estimates)
    samples = np.stack(bootstraps, axis=1)
    result = []
    comparisons = [('gaussian', 'offset'), ('anchored', 'offset'), ('gaussian', 'anchored'),
                   ('offset', 'prior'), ('gaussian', 'neighbor'), ('neighbor', 'offset'),
                   ('gaussian', 'uniform'), ('neighbor', 'uniform')]
    comparisons.extend((name, 'incumbent4') for name in ('gaussian', 'offset', 'neighbor', 'uniform'))
    for main, baseline in comparisons:
        ai = ARMS.index(main)
        bi = ai if baseline == 'incumbent4' else ARMS.index(baseline)
        # Keep the original 48 forecast endpoints and the new 32 decision endpoints
        # in separate simultaneous bands for each method contrast.
        groups = [(METRICS, slice(0, 3)), (DECISIONS, slice(3, 5)), (DEPLOYMENT, slice(5, 7))]
        if baseline == 'incumbent4':
            groups = groups[-1:]
        for metrics, columns in groups:
            ref_columns = slice(7, 9) if baseline == 'incumbent4' else columns
            mx, bx = estimates[:, :, ai, columns], estimates[:, :, bi, ref_columns]
            effect = mx - bx
            sample_effect = samples[:, :, :, ai, columns] - samples[:, :, :, bi, ref_columns]
            sd = sample_effect.std(axis=0, ddof=1)
            active = sd > 1e-12
            band = np.zeros_like(sd)
            if active.any():
                max_z = (np.abs(sample_effect[:, active] - effect[active]) / sd[active]).max(axis=1)
                band = np.quantile(max_z, .95) * sd
            lower, upper = np.quantile(sample_effect, [.025, .975], axis=0)
            for f, family in enumerate(families + ['all']):
                for m, mode in enumerate(MODES):
                    for j, metric in enumerate(metrics):
                        ix = f, m, j
                        result.append((family, mode, metric, main, baseline, mx[ix],
                                       bx[ix], effect[ix], lower[ix], upper[ix],
                                       effect[ix] - band[ix], effect[ix] + band[ix]))
    return pd.DataFrame(result, columns=['family', 'mode', 'metric', 'update', 'reference',
                        'update_value', 'reference_value', 'delta', 'lo95', 'hi95', 'sim95_lo', 'sim95_hi'])


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('root', type=Path)
    args.add_argument('output', type=Path)
    args.add_argument('--probe-policy', choices=('target-adaptive', 'fixed-source-average'),
                      default='target-adaptive', help='How to choose the four common probe IDs.')
    paths = args.parse_args()
    cases = run(paths.root, paths.probe_policy)
    assert len(cases) == 3582 * 2 * len(ARMS)
    assert not cases.duplicated(['shape', 'family', 'dtype', 'split', 'device', 'mode', 'arm']).any()
    assert np.isfinite(cases[list(FIELDS)]).all().all()
    paths.output.mkdir(parents=True, exist_ok=True)
    if paths.probe_policy == 'fixed-source-average':
        probes = [f'probe_{i}' for i in range(1, 5)]
        keys = ['family', 'dtype', 'split', 'shape', 'device', 'mode']
        cases.loc[cases.arm == 'gaussian', keys + probes].to_csv(
            paths.output / 'probe-paths.csv.gz', index=False)
        cases = cases.drop(columns=probes)
    cases.to_csv(paths.output / 'cases.csv.gz', index=False)
    retention_summary(cases).to_csv(paths.output / 'retention.csv', index=False)
    summary = summarize(cases)
    assert np.isfinite(summary.select_dtypes(include='number')).all().all()
    summary[summary.metric.isin(METRICS)].to_csv(paths.output / 'summary.csv', index=False)
    summary[summary.metric.isin(DECISIONS)].to_csv(paths.output / 'recommendations.csv', index=False)
    summary[summary.metric.isin(DEPLOYMENT)].to_csv(paths.output / 'deployment.csv', index=False)
    counts = cases[cases.arm == 'gaussian'].copy()
    counts['no_gap5_pairs'] = counts.pairs_gap5.eq(0)
    counts.groupby(['family', 'mode']).agg(cases=('shape', 'size'), pairs=('pairs', 'sum'),
                    pairs_gap5=('pairs_gap5', 'sum'), no_gap5_cases=('no_gap5_pairs', 'sum')
                    ).to_csv(paths.output / 'counts.csv')
    print(summary[(summary.family == 'all') & (summary['update'] == 'gaussian')].to_string(index=False))


if __name__ == '__main__':
    main()
