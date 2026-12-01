"""Cross the information available before the first trial with measured timing feedback."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.architecture_ablation import query_order
from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data, shrink
from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family

BUDGETS = (1, 2, 4, 8)
METRICS = ('success', 'log_ratio')
KEYS = ['family', 'split', 'shape']
# Effects are defined on the percentage-point or log-latency scale.
CONTRASTS = {
    'target_vs_average_fixed': {'target_fixed': 1, 'average_fixed': -1},
    'target_vs_average_adaptive': {'target_adaptive': 1, 'average_adaptive': -1},
    'feedback_given_target': {'target_adaptive': 1, 'target_fixed': -1},
    'feedback_given_average': {'average_adaptive': 1, 'average_fixed': -1},
    'interaction': {'target_adaptive': 1, 'target_fixed': -1,
                    'average_adaptive': -1, 'average_fixed': 1},
    'nearest_vs_average_adaptive': {'nearest_adaptive': 1, 'average_adaptive': -1},
}


def replay(mean, covariance, passes, adaptive):
    rows = np.arange(len(mean))
    scores = np.zeros((len(mean), len(BUDGETS), len(METRICS)))
    fixed = None if adaptive else query_order(mean, covariance, mean, max(BUDGETS))
    for p in range(3):
        observed = passes[:, :, p]
        order = query_order(mean, covariance, np.log(observed), max(BUDGETS)) if adaptive else fixed
        for b, budget in enumerate(BUDGETS):
            tried = order[:, :budget]
            winner = tried[rows, np.argmin(observed[rows[:, None], tried], axis=1)]
            for q in range(3):
                if q != p:
                    score = passes[:, :, q]
                    ratio = score[rows, winner] / score.min(axis=1)
                    scores[:, b, 0] += ratio <= 1.05 + 1e-12
                    scores[:, b, 1] += np.log(ratio)
    return scores / 6


def run(root, spec_file):
    data, splits, hardware = read_data(root)
    bandwidth = pd.read_csv(spec_file).set_index('device').bandwidth_gbs
    pieces = []
    for (family, dtype), block in data.groupby(['kernel_family', 'dtype']):
        devices, shapes, candidates = [sorted(block[c].unique()) for c in ('device', 'shape', 'candidate')]
        dims = len(devices), len(shapes), len(candidates)
        idx = pd.MultiIndex.from_product([devices, shapes, candidates, range(3)],
                                         names=['device', 'shape', 'candidate', 'pass_index'])
        times = block.set_index(idx.names)[['graph_median_ms', 'individual_median_ms']].reindex(idx)
        times = times.to_numpy().reshape(*dims, 3, 2)
        assert np.isfinite(times).all() and times.min() > 0
        # Both precisions use the same two-byte storage geometry in this extractor.
        templates = [{**hardware[d], **json.loads(shape.split(':', 1)[1]), **json.loads(c),
                      'kernel_family': family, 'dtype': 'float16'}
                     for d in devices for shape in shapes for c in candidates]
        geometry, resources, _ = features_for_family(templates)
        features = np.log1p(np.column_stack((geometry, resources))).reshape(*dims, -1)
        descriptors = np.log2([[hardware[d]['sm_count'], hardware[d]['l2_cache_bytes'], bandwidth[d]]
                               for d in devices])
        for split, assignment in splits.items():
            train = np.array([i for i, shape in enumerate(shapes) if assignment[shape] == 'train'])
            test = np.array([i for i, shape in enumerate(shapes) if assignment[shape] == 'test'])
            for target, device in enumerate(devices):
                source = np.delete(np.arange(len(devices)), target)
                distances = np.mean((descriptors[source] - descriptors[target])**2, axis=1)
                donors = source[np.isclose(distances, distances.min(), rtol=0, atol=1e-12)]
                for m, mode in enumerate(('graph', 'individual')):
                    mode_times = times[..., m]
                    source_labels = np.median(mode_times[source][:, train], axis=-1)
                    predict, covs = fit_mean(features[source][:, train], source_labels)
                    covariance = shrink(covs.mean(axis=0)) + 25
                    profiles = predict(features[:, test])
                    means = {'target': profiles[target], 'average': profiles[source].mean(axis=0),
                             'nearest': profiles[donors].mean(axis=0)}
                    for name, mean in means.items():
                        options = (True,) if name == 'nearest' else (False, True)
                        for adaptive in options:
                            policy = name + ('_adaptive' if adaptive else '_fixed')
                            values = replay(mean, covariance, mode_times[target, test], adaptive)
                            index = pd.MultiIndex.from_product(
                                [[shapes[i] for i in test], BUDGETS], names=['shape', 'budget'])
                            piece = pd.DataFrame(values.reshape(-1, 2), index=index, columns=METRICS)
                            pieces.append(piece.reset_index().assign(family=family, dtype=dtype,
                                split=split, device=device, mode=mode, policy=policy))
    return pd.concat(pieces, ignore_index=True)


def summarize(frame, group, contrasts=CONTRASTS, budgets=BUDGETS):
    # A shape is the resampling unit. Carry all its arms, modes and budgets together.
    keys = KEYS + ['mode', 'budget', 'policy']
    task = frame.groupby(keys + ['dtype'])[list(METRICS)].mean().groupby(keys).mean()
    wide = task.unstack(['mode', 'budget', 'policy'])
    cells = [(mode, budget, metric, contrast) for mode in ('graph', 'individual')
             for budget in budgets for metric in METRICS for contrast in contrasts]
    effects = np.column_stack([
        sum(weight * wide[metric, mode, budget, policy] for policy, weight in contrasts[contrast].items())
        for mode, budget, metric, contrast in cells])
    blocks = wide.groupby(level=['family', 'split']).indices
    rng = np.random.default_rng(22273)
    estimate = np.zeros(len(cells))
    samples = np.zeros((10000, len(cells)))
    for positions in blocks.values():
        values = effects[positions]
        count = len(values)
        estimate += values.mean(axis=0) / len(blocks)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=len(samples))
        samples += (weights / count) @ values / len(blocks)
    se = samples.std(axis=0, ddof=1)
    active = se > 1e-12
    cutoff = np.quantile(np.max(abs((samples[:, active] - estimate[active]) / se[active]), axis=1), .95)
    bounds = np.column_stack([estimate, estimate - cutoff * se, estimate + cutoff * se])
    records = []
    for (mode, budget, metric, contrast), numbers in zip(cells, bounds):
        scaled = 100 * (numbers if metric == 'success' else np.expm1(numbers))
        records.append((group, mode, budget, metric, contrast, *scaled))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'device_specs', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = run(args.root, args.device_specs)
    assert len(cases) == 3582 * 2 * 5 * len(BUDGETS)
    assert not cases.duplicated(KEYS + ['device', 'dtype', 'mode', 'budget', 'policy']).any()
    args.output.mkdir(exist_ok=True, parents=True)
    cases.to_csv(args.output / 'cases.csv.gz', index=False)
    summaries = summarize(cases, 'all')
    summaries.extend(summarize(cases[~cases.family.isin(['gemm', 'conv2d'])], 'excluding_gemm_conv2d'))
    summaries.extend(summarize(cases[cases.dtype == 'float16'], 'matched_fp16'))
    for field in ('device', 'family'):
        for group, rows in cases.groupby(field):
            summaries.extend(summarize(rows, group))
    columns = ['group', 'mode', 'budget', 'metric', 'contrast', 'effect', 'sim95_low', 'sim95_high']
    pd.DataFrame(summaries, columns=columns).to_csv(args.output / 'summary.csv', index=False)
    deployment = {'target_adaptive_vs_average_fixed': {'target_adaptive': 1, 'average_fixed': -1}}
    secondary = summarize(cases, 'all', contrasts=deployment, budgets=(4,))
    pd.DataFrame(secondary, columns=columns).to_csv(args.output / 'deployment-four.csv', index=False)
    cols = ['family', 'split', 'shape', 'mode', 'budget', 'policy']
    tasks = cases.groupby(cols + ['dtype'])[list(METRICS)].mean().groupby(cols).mean()
    strata = tasks.groupby(level=['family', 'split', 'mode', 'budget', 'policy']).mean()
    rates = strata.groupby(level=['mode', 'budget', 'policy']).mean()
    rates['near_best_pct'] = rates.pop('success') * 100
    rates['selected_over_best'] = np.exp(rates.pop('log_ratio'))
    rates.to_csv(args.output / 'rates.csv')


if __name__ == '__main__':
    main()
