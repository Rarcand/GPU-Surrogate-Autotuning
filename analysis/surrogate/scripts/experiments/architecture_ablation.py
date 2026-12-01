"""Descriptor corrections to a fixed resource-aware Gaussian prior, on held-out GPUs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from analysis.surrogate.scripts.experiments.hardware_belief_replay import fit_mean, read_data, shrink
from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family

METRICS = ('first_success', 'four_success', 'selected_log_latency', 'forecast_mape')
DOT = {'gemm', 'conv2d', 'attention'}
FAMILIAR = ['sm_count', 'l2_cache_bytes', 'bandwidth_gbs']
EXTRA = ['fp32_results_per_sm_cycle', 'unified_pool_kib', 'tensor_per_sm']
CONTRASTS = [('familiar', 'resources'), ('all', 'familiar'), ('all', 'no_scalar'),
             ('all', 'no_pool'), ('all', 'no_tensor'), ('all', 'wrong_extra')]


def mean_adjustments(spec, source, target, residual, dot_fp16):
    """Fit one hardware slope per candidate to device-averaged source errors."""
    columns = FAMILIAR + EXTRA[:2] + (['tensor_per_sm'] if dot_fp16 else [])
    log_spec = np.log2(spec[columns].to_numpy())
    # Each source GPU gets one vote, independent of its number of observations.
    center = log_spec[source].mean(axis=0)
    scale = log_spec[source].std(axis=0)
    scale[scale < 1e-10] = 1
    x = (log_spec - center) / scale
    y = residual.mean(axis=1)
    y -= y.mean(axis=1, keepdims=True)
    y -= y.mean(axis=0)

    def fit(cols):
        ids = [columns.index(c) for c in cols]
        train = x[source][:, ids]
        coef = np.linalg.solve(train.T @ train + len(source) * np.eye(len(ids)), train.T @ y)
        return x[target, ids] @ coef, coef

    full, coef = fit(columns)
    offsets = {'resources': np.zeros_like(full), 'familiar': fit(FAMILIAR)[0], 'all': full}
    for name, dim in zip(('no_scalar', 'no_pool', 'no_tensor'), EXTRA):
        offsets[name] = fit([c for c in columns if c != dim])[0]
    wrong = x[source].copy()
    wrong[:, :len(FAMILIAR)] = x[target, :len(FAMILIAR)]
    return offsets, wrong @ coef


def condition(mean, covariance, ids, log_times):
    rows = np.arange(len(mean))[:, None]
    cross = covariance[ids, :]
    sub = covariance[ids[:, :, None], ids[:, None, :]] + .05**2 * np.eye(ids.shape[1])
    solved = np.linalg.solve(sub, cross)
    prediction = mean + np.einsum('nk,nkc->nc', log_times[rows, ids] - mean[rows, ids], solved)
    variance = covariance.diagonal() - np.einsum('nkc,nkc->nc', cross, solved)
    return prediction, np.maximum(variance, 1e-12)


def query_order(mean, covariance, log_times, budget):
    rows = np.arange(len(mean))[:, None]
    ids = mean.argmin(axis=1)[:, None]
    for _ in range(1, min(budget, mean.shape[1])):
        prediction, variance = condition(mean, covariance, ids, log_times)
        delta = log_times[rows, ids].min(axis=1)[:, None] - prediction
        sd = np.sqrt(variance)
        z = delta / sd
        ei = delta * ndtr(z) + sd * np.exp(-.5*z*z) / np.sqrt(2*np.pi)
        ei[rows, ids] = -np.inf
        ids = np.column_stack((ids, ei.argmax(axis=1)))
    return ids


def order_four(mean, covariance, log_times):
    return query_order(mean, covariance, log_times, 4)


def score(mean, covariance, times, common):
    # Independent scoring passes. All forecasts get exactly the baseline's four probes.
    n = len(mean)
    rows = np.arange(n)
    out = np.zeros((n, len(METRICS)))
    for p in range(3):
        observed = np.log(times[:, p])
        ids = order_four(mean, covariance, observed)
        win = ids[rows, observed[rows[:, None], ids].argmin(axis=1)]
        pred, _ = condition(mean, covariance, common[p], observed)
        mask = np.ones_like(mean, dtype=bool)
        mask[rows[:, None], common[p]] = False
        for q in range(3):
            if q == p:
                continue
            actual = times[:, q]
            best = actual.min(axis=1)
            out[:, 0] += actual[rows, ids[:, 0]] <= (1.05+1e-12)*best
            out[:, 1] += actual[rows, win] <= (1.05+1e-12)*best
            out[:, 2] += np.log(actual[rows, win])
            out[:, 3] += (mask * abs(np.exp(pred)/actual-1)).sum(axis=1)/mask.sum(axis=1)
    return out/6


def run(root, spec_file):
    data, splits, hw = read_data(root)
    specs = pd.read_csv(spec_file).set_index('device').join(pd.DataFrame(hw).T[['sm_count','l2_cache_bytes']])
    specs['tensor_per_sm'] = specs.dense_fp16_fp32_tflops / specs.sm_count.astype(float)
    records = []
    for (family, dtype), df in data.groupby(['kernel_family','dtype']):
        devices, shapes, configs = [sorted(df[k].unique()) for k in ('device','shape','candidate')]
        idx = pd.MultiIndex.from_product([devices, shapes, configs, range(3)], names=['device','shape','candidate','pass_index'])
        times = df.set_index(idx.names)[['graph_median_ms','individual_median_ms']].reindex(idx).to_numpy()
        dims = (len(devices),len(shapes),len(configs))
        times = times.reshape(*dims,3,2)
        assert np.isfinite(times).all() and times.min()>0
        raw = [{**hw[d], **json.loads(s.split(':',1)[1]), **json.loads(c), 'kernel_family':family,
                'dtype':'float16'} for d in devices for s in shapes for c in configs]
        g,r,_ = features_for_family(raw)  # Both measured precisions have two-byte operands.
        x = np.log1p(np.column_stack((g,r))).reshape(*dims,-1)
        for split, assignment in splits.items():
            train = [i for i,s in enumerate(shapes) if assignment[s]=='train']
            test = [i for i,s in enumerate(shapes) if assignment[s]=='test']
            for di, device in enumerate(devices):
                src = [j for j in range(len(devices)) if j!=di]
                for mi, mode in enumerate(('graph','individual')):
                    ys = np.median(times[...,mi][src][:,train],axis=-1)
                    pred,covs = fit_mean(x[src][:,train],ys)
                    prior = pred(x[di,test])
                    resid = np.log(ys/ys.min(axis=-1,keepdims=True))-pred(x[src][:,train])
                    offsets,wrong = mean_adjustments(specs.loc[devices].astype(float),src,di,resid,family in DOT and dtype=='float16')
                    cov = shrink(covs.mean(0))+25
                    target = times[di,...,mi][test].transpose(0,2,1)
                    common = [order_four(prior,cov,np.log(target[:,p])) for p in range(3)]
                    scores = {name: score(prior+v,cov,target,common) for name,v in offsets.items()}
                    scores['wrong_extra'] = np.mean([score(prior+v,cov,target,common) for v in wrong],axis=0)
                    for arm,v in scores.items():
                        for i,row in zip(test,v):
                            records.append((family,dtype,split,shapes[i],device,mode,arm,*row))
    return pd.DataFrame(records,columns=['family','dtype','split','shape','device','mode','arm',*METRICS])


def summarize(cases, label, draws=10000):
    cols=['family','split','shape','mode','arm']
    means=cases.groupby(cols+['dtype'])[list(METRICS)].mean().groupby(cols).mean()
    wide=means.unstack(['arm','mode'])
    ids=[(t,c,m,k) for t,c in CONTRASTS for m in ('graph','individual') for k in METRICS]
    diffs=np.column_stack([wide[k,t,m]-wide[k,c,m] for t,c,m,k in ids])
    rng=np.random.default_rng(51163)
    est=np.zeros(diffs.shape[1])
    boot=np.zeros((draws,diffs.shape[1]))
    blocks=wide.groupby(level=['family','split']).indices
    for positions in blocks.values():
        a=diffs[positions]
        est+=a.mean(axis=0)/len(blocks)
        weights=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=draws)/len(a)
        boot+=weights@a/len(blocks)
    se=boot.std(axis=0,ddof=1)
    good=se>1e-13
    critical=np.quantile(np.max(abs((boot[:,good]-est[good])/se[good]),axis=1),.95) if good.any() else 0.
    result=[]
    for i,(t,c,m,k) in enumerate(ids):
        lo,hi=np.quantile(boot[:,i],[.025,.975])
        vals=np.array([est[i],lo,hi,est[i]-critical*se[i],est[i]+critical*se[i]])
        # Negative latency or forecast-error change is an improvement.
        scaled=100*(np.expm1(vals) if k=='selected_log_latency' else vals)
        result.append((label,t,c,m,k,*scaled))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path,help='Directory containing device-specs.csv')
    args=ap.parse_args()
    frame=run(args.root,args.output/'device-specs.csv')
    assert len(frame)==3582*2*7 and np.isfinite(frame[list(METRICS)]).all().all()
    frame.to_csv(args.output/'cases.csv.gz',index=False)
    tables=summarize(frame,'all')
    fp16_dot = frame[(frame.dtype == 'float16') & frame.family.isin(DOT)]
    tables.extend(summarize(fp16_dot, 'fp16_dot'))
    for field in ('family','device','dtype'):
        for group,block in frame.groupby(field):
            tables.extend(summarize(block,group))
    pd.DataFrame(tables,columns=['group','treatment','control','mode','metric','delta','lo95','hi95',
                                 'simultaneous_lo95','simultaneous_hi95']).to_csv(args.output/'summary.csv',index=False)
