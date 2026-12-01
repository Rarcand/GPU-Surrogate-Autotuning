"""Measure the empirical value of GPU-specific choices on repeated exhaustive grids."""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.reporting.independent_random import (
    MODES, PASS_PAIRS, PASSES, TOLERANCE,
)

METHODS = ('device', 'shared', 'other_devices')
BOOTSTRAP_DRAWS = 10000


def load_grids(archive):
    """Read both timing modes for each device, workload, pass and configuration."""
    grids = defaultdict(dict)
    with archive.open('candidate_passes.csv') as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw)):
            family = row['kernel_family']
            shape = family, row['workload_id']
            candidate = row['config_id']
            key = row['device'], row['dtype'], shape
            index = int(row['pass_index']), candidate
            times = tuple(float(row[m + '_median_ms']) for m in MODES)
            if (index in grids[key] or row['correctness_pass'] != '1'
                    or not np.isfinite(times).all() or min(times) <= 0):
                raise ValueError(f'Invalid timing for {key} {index}')
            grids[key][index] = times
    return grids


def choices(latency):
    """Select from one pass of [device, candidate] latencies; ties use grid order."""
    relative = latency / latency.min(axis=1, keepdims=True)
    log_relative = np.log(relative)
    mean_log = log_relative.mean(axis=0)
    hits = (relative <= 1 + TOLERANCE).sum(axis=0)
    top = np.flatnonzero(hits == hits.max())
    coverage_shared = top[mean_log[top].argmin()]
    n = len(latency)
    return {
        'device': latency.argmin(axis=1),
        'shared': np.repeat(mean_log.argmin(), n),
        'other_devices': np.array([log_relative[np.arange(n) != d].mean(axis=0).argmin()
                                   for d in range(n)]),
        'coverage_shared': np.repeat(coverage_shared, n),
    }


def score(grids, coverage):
    """Require identical per-shape candidates across all eligible devices and passes."""
    expected_keys = set()
    for dtype, meta in sorted(coverage['matched_by_dtype'].items()):
        devices = meta['devices']
        shapes = sorted(shape for device, precision, shape in grids
                        if device == devices[0] and precision == dtype)
        counts = {}
        candidates_by_family = {}
        for family, workload in shapes:
            counts[family] = counts.get(family, 0) + 1
            key = (family, workload)
            first = grids[devices[0], dtype, key]
            configs = sorted(c for p, c in first if p == 0)
            candidates_by_family[family] = candidates_by_family.get(family, 0) + len(configs)
            indices = {(p, c) for p in PASSES for c in configs}
            values = []
            for device in devices:
                expected_keys.add((device, dtype, key))
                grid = grids[device, dtype, key]
                if grid.keys() != indices:
                    raise ValueError(f'Unmatched grid for {device}, {dtype}, {workload}')
                values.append([[grid[p, c] for c in configs] for p in PASSES])
            # [device, pass, configuration, mode]
            array = np.asarray(values)
            for m, mode in enumerate(MODES):
                times = array[:, :, :, m]
                selections = [choices(times[:, p]) for p in PASSES]
                for p, q in PASS_PAIRS:
                    for d, device in enumerate(devices):
                        row = dict(family=family, workload=workload, dtype=dtype, mode=mode,
                                   device=device, select_pass=p, score_pass=q, candidates=len(configs),
                                   best_ms=times[d, q].min())
                        for name, winners in selections[p].items():
                            c = winners[d]
                            row[name + '_id'] = configs[c]
                            row[name + '_ms'] = times[d, q, c]
                            row[name + '_repeat_id'] = c == selections[q][name][d]
                        yield row
        if (counts != coverage['all_three_passes_workload_coverage']['complete_by_family']
                or candidates_by_family != meta['all_three_passes_by_family']):
            raise ValueError(f'Incomplete workload coverage for {dtype}')
    if expected_keys != grids.keys():
        raise ValueError('Unexpected workload or device in matched panel')


def metrics(cases, methods):
    frame = cases[['family', 'workload', 'dtype', 'mode', 'device', 'select_pass', 'score_pass']].copy()
    for name in methods:
        ratio = cases[name + '_ms'] / cases.best_ms
        frame[name + '_near_pct'] = 100 * (ratio <= 1 + TOLERANCE).astype(float)
        frame[name + '_over_best'] = np.log(ratio)
        frame[name + '_repeat_id_pct'] = 100 * cases[name + '_repeat_id'].astype(float)
    for name in methods[1:]:
        frame['device_minus_' + name + '_pp'] = frame.device_near_pct - frame[name + '_near_pct']
        frame[name + '_over_device'] = np.log(cases[name + '_ms'] / cases.device_ms)
    return frame


def summarize(cases, methods=METHODS):
    frame = metrics(cases, methods)
    dimensions = ['dtype', 'mode', 'family', 'workload']
    fields = list(frame.columns[7:])
    shape_means = frame.groupby(dimensions, sort=True)[fields].mean()
    # Repeat the entire shape-level contrast on each ordered pass pair.
    by_pair = frame.groupby(dimensions[:3] + ['select_pass', 'score_pass'])[fields].mean()
    contrasts = [f for f in fields if f.endswith(('_pp', '_over_device'))]
    contrast_ix = [fields.index(f) for f in contrasts]
    rows = []
    for (dtype, mode), panel in shape_means.groupby(level=['dtype', 'mode']):
        rng = np.random.default_rng(55931)
        blocks = {}
        draws = {}
        for family, group in panel.groupby(level='family'):
            block = group.to_numpy()
            blocks[family] = block
            n = len(block)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS) / n
            draws[family] = weights @ block[:, contrast_ix]
        for family in ['all', *blocks]:
            members = list(blocks) if family == 'all' else [family]
            point = np.mean([blocks[f].mean(axis=0) for f in members], axis=0)
            replicas = np.mean([draws[f] for f in members], axis=0)
            lower, upper = np.quantile(replicas, [0.025, 0.975], axis=0)
            pairs = pd.concat([by_pair.loc[dtype, mode, f] for f in members]).groupby(
                level=['select_pass', 'score_pass']).mean()
            row = dict(dtype=dtype, mode=mode, family=family,
                       shapes=sum(len(blocks[f]) for f in members),
                       devices=cases.loc[cases.dtype == dtype, 'device'].nunique())
            for field, value in zip(fields, point):
                row[field] = np.exp(value) if '_over_' in field else value
            for i, field in enumerate(contrasts):
                endpoints = [lower[i], upper[i], pairs[field].min(), pairs[field].max()]
                if '_over_' in field:
                    endpoints = np.exp(endpoints)
                for suffix, value in zip(('ci_low', 'ci_high', 'pair_min', 'pair_max'), endpoints):
                    row[field + '_' + suffix] = value
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    with ZipFile(args.root / 'results/datasets/gpu-tuning-five-device-current.zip') as archive:
        coverage = json.loads(archive.read('coverage.json'))
        grids = load_grids(archive)
    cases = pd.DataFrame(score(grids, coverage))
    summary = summarize(cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.output_dir / 'cases.csv.gz', index=False,
                 compression={'method': 'gzip', 'mtime': 0, 'compresslevel': 6})
    summary.to_csv(args.output_dir / 'summary.csv', index=False)
    coverage_summary = summarize(cases, ('device', 'coverage_shared'))
    coverage_summary.to_csv(args.output_dir / 'coverage-shared.csv', index=False)


if __name__ == '__main__':
    main()
