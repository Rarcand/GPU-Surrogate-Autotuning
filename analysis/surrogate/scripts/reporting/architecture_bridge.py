"""Compare exhaustive specialization and hardware-guided choices on identical held-out cases."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.hardware_belief_replay import read_data

CASE = ['family', 'shape', 'split', 'dtype', 'mode', 'device']
PANEL = ['dtype', 'mode', 'comparison', 'metric']
COMPARISONS = ['local_vs_shared', 'target_vs_average_b1', 'target_vs_average_b4']
FAMILIES = {'gemm': 'GEMM', 'conv2d': 'Conv2D', 'attention': 'Attention',
            'residual_layernorm': 'Residual layer norm', 'gather': 'Gather',
            'softmax': 'Softmax', 'cross_entropy': 'Cross-entropy'}


def load_inputs(root, comparisons):
    timings, splits, _ = read_data(root)
    mapping = timings[['kernel_family', 'workload_id', 'dtype', 'shape']].drop_duplicates().rename(
        columns={'kernel_family': 'family', 'workload_id': 'workload'})
    del timings
    assert not mapping.duplicated(['family', 'workload', 'dtype']).any()
    assert not mapping.duplicated(['family', 'shape', 'dtype']).any()
    assignment = pd.DataFrame([(shape, split) for split, labels in splits.items()
                               for shape, fold in labels.items() if fold == 'test'], columns=['shape', 'split'])
    assert assignment['shape'].is_unique
    heldout = mapping.merge(assignment, on='shape', validate='many_to_one')
    assert len(heldout) == 2 * len(assignment) == 796
    assert heldout.groupby('shape')['dtype'].nunique().eq(2).all()

    opportunity = pd.read_csv(comparisons / 'cross-device-opportunity/cases.csv.gz')
    opportunity = opportunity.merge(mapping, on=['family', 'workload', 'dtype'], how='left',
                                    validate='many_to_one', indicator=True)
    assert opportunity['_merge'].eq('both').all()
    opportunity = opportunity.merge(assignment, on='shape', validate='many_to_one')
    assert not opportunity.duplicated(CASE + ['select_pass', 'score_pass']).any()
    assert opportunity.select_pass.ne(opportunity.score_pass).all()
    assert opportunity[['select_pass','score_pass']].isin([0, 1, 2]).all().all()
    assert opportunity.groupby(CASE).size().eq(6).all()
    near = opportunity[['device_ms', 'shared_ms']].div(opportunity.best_ms, axis=0).le(1.05 + 1e-12)
    opportunity['success'] = near.device_ms.astype(float) - near.shared_ms.astype(float)
    opportunity['latency'] = np.log(opportunity.device_ms / opportunity.shared_ms)
    exhaustive = opportunity.groupby(CASE)[['success', 'latency']].mean()

    policies = pd.read_csv(comparisons / 'hardware-feedback/cases.csv.gz')
    # Absolute rates share the exact same shapes, scoring pass and family/range weights.
    abs_pieces = []
    for name, field in [('exhaustive_local', 'device_ms'), ('exhaustive_shared', 'shared_ms')]:
        ratio = opportunity[field] / opportunity.best_ms
        task = opportunity.assign(success=(ratio <= 1.05 + 1e-12).astype(float),
                                  log_ratio=np.log(ratio)).groupby(CASE)[['success', 'log_ratio']].mean()
        abs_pieces.append(task.reset_index().assign(policy=name))
    for name in ('average_fixed', 'average_adaptive', 'target_adaptive', 'target_fixed'):
        abs_pieces.append(policies[(policies.budget == 4) & (policies.policy == name)])
    absolute = pd.concat(abs_pieces).groupby(['family','split','dtype','mode','policy'])[['success','log_ratio']].mean()
    rates = absolute.groupby(level=['dtype','mode','policy']).mean().reset_index()
    rates['success_pct'] = 100 * rates.pop('success')
    rates['selected_over_best'] = np.exp(rates.pop('log_ratio'))
    (comparisons / 'architecture-bridge').mkdir(exist_ok=True, parents=True)
    rates.to_csv(comparisons / 'architecture-bridge/absolute-rates.csv', index=False)

    joined = pd.concat(abs_pieces).pivot(index=CASE, columns='policy', values=['success','log_ratio'])
    assert not joined.isna().any().any()
    pairs = [('average_fixed','exhaustive_local'), ('target_adaptive','exhaustive_local'),
             ('average_fixed','exhaustive_shared'), ('target_adaptive','exhaustive_shared')]
    differences = []
    for selected, reference in pairs:
        delta = joined.xs(selected, axis=1, level='policy') - joined.xs(reference, axis=1, level='policy')
        differences.append(delta.rename(columns={'log_ratio':'latency'}).assign(comparison=selected+'_vs_'+reference))
    deployment = summarize(pd.concat(differences).reset_index())
    deployment.to_csv(comparisons / 'architecture-bridge/deployment-vs-exhaustive.csv', index=False)
    policies = policies[policies.budget.isin([1, 4]) & policies.policy.isin(['target_adaptive','average_adaptive'])]
    wide = policies.pivot(index=CASE, columns=['budget', 'policy'], values=['success', 'log_ratio'])
    assert not wide.isna().any().any() and exhaustive.index.equals(wide.index)
    pieces = [exhaustive.assign(comparison=COMPARISONS[0])]
    for budget, label in zip([1, 4], COMPARISONS[1:]):
        diff = (wide.xs((budget, 'target_adaptive'), axis=1, level=['budget','policy']) -
                wide.xs((budget, 'average_adaptive'), axis=1, level=['budget','policy']))
        pieces.append(diff.rename(columns={'log_ratio':'latency'}).assign(comparison=label))
    paired = pd.concat(pieces).reset_index()
    assert len(paired) == 3582 * 2 * 3 and np.isfinite(paired[['latency', 'success']]).all().all()
    counts = paired.groupby(['shape', 'dtype', 'mode', 'comparison']).device.nunique()
    assert counts.loc[(slice(None), 'float16', slice(None), slice(None))].eq(5).all()
    assert counts.loc[(slice(None), 'bfloat16', slice(None), slice(None))].eq(4).all()
    return paired


def summarize(paired, draws=20000):
    shape = ['family', 'split', 'shape']
    values = paired.melt(id_vars=CASE + ['comparison'], value_vars=['success', 'latency'],
                         var_name='metric', value_name='effect')
    panel = values.groupby(shape + PANEL).effect.mean().unstack(PANEL)
    assert np.isfinite(panel.to_numpy()).all()
    rng = np.random.default_rng(337039)
    families, points, samples, counts = [], [], [], []
    for family, local in panel.groupby(level='family'):
        local_point, local_draws = [], []
        for _, split in local.groupby(level='split'):
            x = split.to_numpy()
            n = len(x)
            weights = rng.multinomial(n, np.full(n, 1/n), size=draws) / n
            local_point.append(x.mean(axis=0))
            local_draws.append(weights @ x)
        assert len(local_draws) == 2
        families.append(family)
        counts.append(len(local))
        points.append(np.mean(local_point, axis=0))
        samples.append(np.mean(local_draws, axis=0))

    points, samples = np.array(points), np.array(samples)
    points = np.concatenate([points, points.mean(axis=0, keepdims=True)])
    samples = np.concatenate([samples, samples.mean(axis=0, keepdims=True)])
    se = samples.std(axis=1, ddof=1)
    deviation = abs(samples - points[:, None, :])
    z = np.divide(deviation, se[:, None, :], out=np.zeros_like(deviation), where=se[:, None, :] > 1e-12)
    # Family bands span all seven families for the specified precision, mode, comparison and metric.
    family_cutoff = np.quantile(z[:-1].max(axis=0), .95, axis=0)
    # The optional global band spans every reported contrast, including aggregate rows.
    global_cutoff = np.quantile(z.max(axis=(0, 2)), .95)
    lower, upper = np.quantile(samples, [.025,.975], axis=1)
    rows = []
    for f, name in enumerate(families + ['all']):
        for j, (dtype, mode, comparison, metric) in enumerate(panel.columns):
            estimate = points[f,j]
            delta = se[f,j] * family_cutoff[j] if name != 'all' else np.nan
            global_delta = se[f,j] * global_cutoff
            numbers = np.array([estimate, lower[f,j], upper[f,j], estimate - delta, estimate + delta,
                                estimate - global_delta, estimate + global_delta])
            scaled = 100 * (numbers if metric == 'success' else np.expm1(numbers))
            rows.append((name, dtype, mode, comparison, metric, (counts + [sum(counts)])[f], *scaled))
    return pd.DataFrame(rows, columns=['family', *PANEL, 'shapes', 'effect', 'point95_low', 'point95_high',
                                       'family7_low', 'family7_high', 'global95_low', 'global95_high'])


def draw_figure(summary, path):
    data = summary.query("dtype == 'float16' and mode == 'graph' and metric == 'success'")
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 8})
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.7), sharey=True, sharex=True)
    for ax, comparison, title, color in zip(axes, COMPARISONS[:2],
            ['Exhaustive grid\nGPU-specific minus shared', 'First query\nTarget minus average profile'], ['#235469', '#965223']):
        v = data[data.comparison == comparison].set_index('family').loc[list(FAMILIES)]
        y = np.arange(len(v))
        ax.axvline(0, color='#4c5052', linewidth=.8, zorder=1)
        ax.grid(axis='x', color='#dddfe0', linewidth=.55, zorder=0)
        ax.errorbar(v.effect, y, xerr=[v.effect-v.family7_low, v.family7_high-v.effect], fmt='o',
                    ms=3.6, capsize=2.0, lw=1.2, color=color, zorder=3)
        ax.set_title(title, fontsize=9, fontweight='bold', pad=7)
        ax.tick_params(axis='both', length=0, pad=4)
        for side in ax.spines:
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(np.arange(len(FAMILIES)), list(FAMILIES.values()))
    axes[0].invert_yaxis()
    axes[0].set_xticks([-20, 0, 20, 40])
    axes[0].set_xlim(-21.5, 52)
    fig.text(.59, .045, 'Change in near-best success (percentage points)', ha='center', fontsize=8)
    fig.subplots_adjust(left=.22, right=.985, top=.82, bottom=.19, wspace=.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={'Title':'Exhaustive and hardware-guided choices on matched FP16 graph workloads'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4],
                        help='Repository root containing results/ and paper/')
    args = parser.parse_args()
    comparisons = args.root / 'results/comparisons'
    output = comparisons / 'architecture-bridge'
    paired = load_inputs(args.root, comparisons)
    summary = summarize(paired)
    output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output / 'paired-cases.csv.gz', index=False,
                  compression={'method':'gzip','mtime':0})
    summary.to_csv(output / 'summary.csv', index=False)
    draw_figure(summary, args.root / 'paper/architecture_bridge.pdf')


if __name__ == '__main__':
    main()
