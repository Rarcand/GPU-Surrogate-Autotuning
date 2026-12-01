"""First-choice transitions in residual normalization on identical held-out workloads."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparisons', type=Path)
    args = parser.parse_args()
    trace = pd.read_csv(args.comparisons / 'family-mechanisms/profile-trace.csv.gz')
    trace = trace[trace.family.eq('residual_layernorm')].copy()
    effects = pd.read_csv(args.comparisons / 'hardware-feedback/cases.csv.gz')
    effects = effects[effects.family.eq('residual_layernorm') & effects.budget.eq(1)]
    keys = ['dtype','mode','device','split','shape']
    costs = effects.pivot(index=keys, columns='policy', values='log_ratio')
    trace = trace.merge((costs.target_adaptive - costs.average_adaptive).rename('latency'), on=keys, validate='one_to_one')
    trace['success'] = trace.target_success - trace.source_success
    direction = np.sign(trace.rows_target - trace.rows_average)
    trace['more'] = direction > 0
    trace['fewer'] = direction < 0
    trace['same'] = direction == 0
    assert np.array_equal(trace.changed_block_rows, ~trace.same)
    graph = trace[trace['mode'].eq('graph')]
    assert np.array_equal(graph.changed, ~graph.same)
    tables = []
    for (dtype, mode), data in trace.groupby(['dtype','mode']):
        wide = data.pivot(index=['split','shape'], columns='device', values=['success','latency'])
        est = wide.groupby(level='split').mean().mean().to_numpy()
        rng = np.random.default_rng(29127)
        boot = np.zeros((10000,len(est)))
        for _, piece in wide.groupby(level='split'):
            n = len(piece)
            boot += (rng.multinomial(n, np.full(n,1/n), size=len(boot))/n) @ piece.to_numpy() / 2
        se = boot.std(0, ddof=1)
        active = se > 1e-12
        crit = np.quantile((abs(boot[:,active] - est[active]) / se[active]).max(1), 1 - .05/4)
        counts = data.groupby('device')[['more','fewer','same']].sum()
        for i,(metric,device) in enumerate(wide.columns):
            band=est[i] + np.array([0,-1,1])*crit*se[i]
            numbers=100*(band if metric=='success' else np.expm1(band))
            tables.append([dtype,mode,device,*counts.loc[device],metric,*numbers])
    out=args.comparisons/'architecture-bridge/layernorm-directions.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tables,columns=['dtype','mode','device','more','fewer','same','metric','effect','lo','hi']).to_csv(out,index=False)


if __name__ == '__main__':
    main()
