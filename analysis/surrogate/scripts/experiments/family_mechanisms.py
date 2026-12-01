"""Matched configuration contrasts and transferred decisions in six kernel families."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data
from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family

# Determined from template semantics and the available grids before examining response estimates.
KNOBS = {
    'attention': ('block_n', 32, 64),
    'conv2d': ('block_k', 16, 32),
    'cross_entropy': ('block_multiplier', 1, 2),
    'gather': ('block_cols', 32, 64),
    'residual_layernorm': ('block_rows', 1, 2),
    'softmax': ('block_multiplier', 1, 2),
}


def matched_pairs(configs, knob, low, high):
    entries = {key: i for i, key in enumerate(configs)}
    pairs = []
    for i, key in enumerate(configs):
        config = json.loads(key)
        if config[knob] == low:
            config[knob] = high
            partner = json.dumps(config, sort_keys=True)
            if partner in entries:
                pairs.append((i, entries[partner]))
    if not pairs:
        raise ValueError(f'No matched pairs for {knob}')
    return np.array(pairs).T


PACKING = {
    'ctas_per_sm', 'one_cta_per_sm_wave_fill_proxy', 'thread_limited_wave_count_proxy',
    'thread_limited_wave_fill_proxy', 'cta_threads_fraction_of_sm_limit',
}
CACHE = {'working_set_over_l2_proxy', 'panel_bytes_over_l2_proxy'}


def trace_choices(features, mean_source, fit, specs, config_grid, true_score, average_score, times):
    """Replace one group of input columns in an already fitted linear model."""
    baseline = average_score.argmin(axis=1)
    actual = true_score.argmin(axis=1)
    rows = np.arange(len(actual))
    result = pd.DataFrame({'changed': actual != baseline})
    np.testing.assert_allclose(fit(mean_source), average_score, rtol=1e-10, atol=1e-10)
    for name in config_grid[0]:
        values = np.asarray([config[name] for config in config_grid])
        result['changed_' + name] = values[actual] != values[baseline]
        if name == 'block_rows':
            result['rows_average'] = values[baseline]
            result['rows_target'] = values[actual]
    cutoff = times.min(axis=1) * (1.05 + 1e-12)
    result['source_success'] = (times[rows, baseline] <= cutoff).mean(axis=1)
    result['target_success'] = (times[rows, actual] <= cutoff).mean(axis=1)
    for group, keep in [('packing', PACKING), ('cache', CACHE), ('other', set(specs) - PACKING - CACHE)]:
        mask = np.asarray([feature in keep for feature in specs])
        inputs = np.where(mask[None, None, :], features, mean_source)
        pick = fit(inputs).argmin(axis=1)
        result[group + '_reproduces_change'] = (pick == actual) & (actual != baseline)
        result[group + '_changes_pick'] = pick != baseline
        result[group + '_success'] = (times[rows, pick] <= cutoff).mean(axis=1)
    return result


def measure(block, splits, hardware, family, dtype):
    devices, shapes, configs = [sorted(block[c].unique()) for c in ('device', 'shape', 'candidate')]
    pairs = matched_pairs(configs, *KNOBS[family])
    low, high = pairs
    idx = pd.MultiIndex.from_product([devices, shapes, configs, range(3)],
                                     names=['device', 'shape', 'candidate', 'pass_index'])
    grid = block.set_index(idx.names)[['graph_median_ms', 'individual_median_ms']].reindex(idx)
    dims = (len(devices), len(shapes), len(configs))
    times = grid.to_numpy().reshape(*dims, 3, 2)
    assert grid.index.is_unique and np.isfinite(times).all() and times.min() > 0
    # Both precisions have two-byte operands in the shared geometry extractor.
    templates = [{**hardware[d], **json.loads(s.split(':', 1)[1]), **json.loads(c),
                  'kernel_family': family, 'dtype': 'float16'}
                 for d in devices for s in shapes for c in configs]
    geometry, resources, names = features_for_family(templates)
    feature_names = list(names['geometry']) + list(names['resources'])
    config_grid = [json.loads(c) for c in configs]
    features = np.log1p(np.column_stack((geometry, resources))).reshape(*dims, -1)
    records = []
    traces = []
    for split, assignment in splits.items():
        train = [i for i, s in enumerate(shapes) if assignment[s] == 'train']
        test = [i for i, s in enumerate(shapes) if assignment[s] == 'test']
        for m, mode in enumerate(('graph', 'individual')):
            grid_times = times[..., m]
            for i, device in enumerate(devices):
                sources = np.delete(np.arange(len(devices)), i)
                fit, _ = fit_mean(features[sources][:, train], np.median(grid_times[sources][:, train], axis=-1))
                profiles = fit(features[:, test])
                # Each observation compares only two matched settings on the same pass.
                target = np.log(grid_times[i, test])
                observed = target[:, high, :] - target[:, low, :]
                point = pd.DataFrame({'shape': [shapes[j] for j in test],
                                      'log_response': observed.mean(axis=(1, 2))})
                pair_picks = {}
                for label, pred in [('target', profiles[i]), ('average', profiles[sources].mean(0))]:
                    score = pred[:, high] - pred[:, low]
                    pair_picks[label] = score < 0
                    # Exact predicted ties go to the low setting in both policies.
                    regret = np.where(score[:, :, None] < 0, np.maximum(observed, 0),
                                      np.maximum(-observed, 0))
                    point[label + '_log_regret'] = regret.mean(axis=(1, 2))
                point['binary_disagreement_fraction'] = (pair_picks['target'] != pair_picks['average']).mean(axis=1)
                if family in ('attention', 'residual_layernorm'):
                    trace = trace_choices(features[i, test], features[sources][:, test].mean(0), fit,
                                          feature_names, config_grid, profiles[i], profiles[sources].mean(0),
                                          grid_times[i, test])
                    traces.append(trace.assign(shape=point['shape'], family=family, dtype=dtype,
                                               mode=mode, device=device, split=split))
                records.append(point.assign(family=family, dtype=dtype, mode=mode, device=device,
                                            split=split, pairs=len(low)))
    return pd.concat(records, ignore_index=True), traces


def endpoints(group, policies):
    shape_keys = ['split', 'shape']
    cells = {}
    for mode, data in group.groupby('mode'):
        response = data.pivot(index=shape_keys, columns='device', values='log_response')
        cells[mode, 'knob', 'device_average', 0] = response.mean(axis=1)
        for device in response:
            cells[mode, 'knob', device, 0] = response[device]
        for a, b in itertools.combinations(response, 2):
            cells[mode, 'knob_interaction', a + '/' + b, 0] = response[a] - response[b]
        policy_regret = data.target_log_regret - data.average_log_regret
        cells[mode, 'binary_selection_latency', 'target/average', 0] = (
            data.assign(delta=policy_regret).groupby(shape_keys).delta.mean())
        # Reuse the original policy replay. Every case has the same held-out choice set.
        subset = policies[policies['mode'].eq(mode)]
        for budget, part in subset.groupby('budget'):
            wide = part.pivot(index=shape_keys + ['device'], columns='policy',
                              values=['success', 'log_ratio'])
            for metric, name in [('success', 'tuner_success'), ('log_ratio', 'tuner_latency')]:
                delta = wide[metric, 'target_adaptive'] - wide[metric, 'average_adaptive']
                cells[mode, name, 'target/average', budget] = delta.groupby(level=shape_keys).mean()
    wide = pd.DataFrame(cells)
    assert np.isfinite(wide.to_numpy()).all()
    return wide


def intervals(wide, family, dtype):
    strata = wide.groupby(level='split').indices
    rng = np.random.default_rng(47593)
    estimate = np.zeros(len(wide.columns))
    boot = np.zeros((20000, len(wide.columns)))
    for positions in strata.values():
        block = wide.to_numpy()[positions]
        n = len(block)
        estimate += block.mean(0) / len(strata)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=len(boot))
        boot += (weights / n) @ block / len(strata)
    se = boot.std(0, ddof=1)
    varying = se > 1e-12
    # Bonferroni across the twelve family/precision groups; paired max-t within each.
    critical = np.quantile(np.max(abs((boot[:, varying] - estimate[varying]) / se[varying]), axis=1),
                           1 - .05 / (len(KNOBS) * 2))
    rows = []
    for i, (mode, metric, contrast, budget) in enumerate(wide.columns):
        values = estimate[i] + np.array([0, -1, 1]) * critical * se[i]
        scaled = 100 * (values if metric == 'tuner_success' else np.expm1(values))
        rows.append((family, dtype, mode, metric, contrast, budget, len(wide), *scaled))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['root', 'policy_cases', 'output']:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    data, splits, hardware = read_data(args.root)
    policies = pd.read_csv(args.policy_cases)
    summaries = []
    cases = []
    traces = []
    for (family, dtype), block in data[data.kernel_family.isin(KNOBS)].groupby(['kernel_family', 'dtype']):
        group, extra = measure(block, splits, hardware, family, dtype)
        traces.extend(extra)
        compare = policies[(policies.family == family) & (policies.dtype == dtype)]
        keys = ['mode', 'split', 'shape', 'device']
        assert not group.duplicated(keys).any()
        assert set(group[keys].itertuples(index=False, name=None)) == set(compare[keys].itertuples(index=False, name=None))
        cases.append(group)
        summaries.extend(intervals(endpoints(group, compare), family, dtype))
    trace = pd.concat(traces, ignore_index=True)
    trace.to_csv(args.output / 'profile-trace.csv.gz', index=False)
    keys = ['family', 'dtype', 'mode', 'device', 'split']
    outcomes = [c for c in trace if c not in keys + ['shape']]
    by_device = trace.groupby(keys)[outcomes].mean().groupby(level=keys[:-1]).mean()
    all_devices = by_device.groupby(level=keys[:3]).mean().reset_index().assign(device='all')
    pd.concat([all_devices, by_device.reset_index()]).to_csv(args.output / 'profile-summary.csv', index=False)
    pd.concat(cases, ignore_index=True).to_csv(args.output / 'cases.csv.gz', index=False)
    cols = ['family', 'dtype', 'mode', 'metric', 'contrast', 'budget', 'shapes',
            'effect', 'sim95_low', 'sim95_high']
    pd.DataFrame(summaries, columns=cols).to_csv(args.output / 'summary.csv', index=False)


if __name__ == '__main__':
    main()
