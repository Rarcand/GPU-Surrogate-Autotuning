"""Five-device leave-one-out replay. Run from the repo with python -m and an output directory."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.features.kernel_resource_features import features_for_family
from analysis.surrogate.scripts.features.gemm_resource_features import _shared_capacity

SHAPE = 'm n k rows reduction_width batch height in_channels out_channels kernel stride heads q_len kv_len head_dim causal vocab lookups width'.split()
SPLITS = {'largest': 'split-largest-shapes.json', 'next_largest': 'capacity_split_upper_middle.json'}
METHODS = ('geometry', 'hardware_mean', 'hardware_update', 'geometry_ridge')
NORMAL_CDF = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2)), otypes=[float])


def shape_key(family, fields):
    dims = {k: float(fields[k]) for k in SHAPE if k in fields}
    if 'locality' in fields:
        dims['locality'] = fields['locality']
    return family + ':' + json.dumps(dims, sort_keys=True)


def read_data(root):
    dataset = root / 'results/datasets'
    splits = {key: json.loads((dataset / 'splits' / name).read_text())['assignment']
              for key, name in SPLITS.items()}
    with ZipFile(dataset / 'gpu-tuning-five-device-current.zip') as timings:
        hw = {k: v['architecture'] for k, v in json.loads(timings.read('hardware.json')).items()}
        df = pd.read_csv(timings.open('candidate_passes.csv'))
    assert len(df) == 405000 and df.correctness_pass.eq(1).all()
    df['shape'] = [shape_key(f, json.loads(w)) for f, w in zip(df.kernel_family, df.workload_features_json)]
    # Block size for row reductions depends on shape; the multiplier indexes the candidate.
    configs = {}
    for raw in df.config_features_json.unique():
        c = json.loads(raw)
        if 'block_multiplier' in c:
            c.pop('block_size', None)
        configs[raw] = json.dumps(c, sort_keys=True)
    df['candidate'] = df.config_features_json.map(configs)
    return df, splits, hw


def fit_mean(x, times):
    flat = x.reshape(-1, x.shape[-1])
    center, scale = flat.mean(0), flat.std(0)
    scale[scale < 1e-10] = 1.
    normalized = (flat - center) / scale
    target = np.log(times / times.min(axis=-1, keepdims=True)).reshape(-1)
    beta = np.linalg.solve(normalized.T @ normalized + 30 * np.eye(len(scale)),
                           normalized.T @ (target - target.mean()))

    def predict(features):
        return ((features - center) / scale) @ beta + target.mean()
    residual = target.reshape(times.shape) - predict(x)
    residual -= residual.mean(-1, keepdims=True)
    covs = residual.transpose(0, 2, 1) @ residual / residual.shape[1]
    return predict, covs


def shrink(cov):
    return .75 * cov + .25 * np.diag(np.maximum(cov.diagonal(), .025 ** 2))


def posterior(mean, cov, ids, values, anchored=False):
    if anchored:
        anchor = ids[0]
        cov = cov - cov[:, [anchor]] - cov[[anchor], :] + cov[anchor, anchor]
        mean = mean - mean[anchor] + values[anchor]
        ids = ids[1:]
    if not ids:
        return mean, cov.diagonal()
    cross = cov[:, ids]
    noise = .05 ** 2 * (np.eye(len(ids)) + int(anchored))
    gain = np.linalg.solve(cross[ids] + noise, cross.T)
    return mean + gain.T @ (values[ids] - mean[ids]), cov.diagonal() - (cross * gain.T).sum(1)


def choose(mean, cov, values, anchored):
    ids = [int(mean.argmin())]
    for _ in range(3):
        mu, var = posterior(mean, cov, ids, values, anchored)
        sd = np.sqrt(np.maximum(var, 1e-12))
        delta = values[ids].min() - mu
        z = delta / sd
        ei = delta * NORMAL_CDF(z) + sd * np.exp(-.5 * z**2) / math.sqrt(2 * math.pi)
        ei[ids] = -np.inf
        ids.append(int(ei.argmax()))
    return ids


def evaluate(means, covs, labels):
    hits = np.zeros((4, 2))
    errors = np.zeros(4)
    for p, observed in enumerate(labels):
        log = np.log(observed)
        orders = [choose(mu, k, log, method == 'geometry_ridge')
                  for mu, k, method in zip(means, covs, METHODS)]
        assert orders[1][0] == orders[2][0]
        others = np.delete(labels, p, axis=0)
        ratios = others / others.min(1, keepdims=True)
        common = orders[0]
        unseen = np.ones(len(log), dtype=bool)
        unseen[common] = False
        for j, ids in enumerate(orders):
            winners = [ids[0], ids[int(observed[ids].argmin())]]
            hits[j] += (ratios[:, winners] <= 1.05).sum(0)
            mu, _ = posterior(means[j], covs[j], common, log, METHODS[j] == 'geometry_ridge')
            errors[j] += np.abs(np.exp(mu[unseen]) / others[:, unseen] - 1).mean(axis=1).sum()
    return np.column_stack((hits, errors)) / 6


def run(root):
    df, splits, hw = read_data(root)
    out = []
    for (family, dtype), block in df.groupby(['kernel_family', 'dtype']):
        devices, shapes, configs = [sorted(block[col].unique()) for col in ('device', 'shape', 'candidate')]
        index = pd.MultiIndex.from_product([devices, shapes, configs, range(3)], names=['device','shape','candidate','pass_index'])
        vals = block.set_index(index.names)[['graph_median_ms','individual_median_ms']].reindex(index).to_numpy()
        assert np.isfinite(vals).all() and (vals > 0).all()
        dims = len(devices), len(shapes), len(configs)
        labels = vals.reshape(*dims, 3, 2)
        raw = [{**hw[d], **json.loads(s.split(':',1)[1]), **json.loads(c),
                'kernel_family': family, 'dtype': 'float16'}
               for d in devices for s in shapes for c in configs]
        # Both precisions occupy two bytes, as assumed by the static feature builder.
        g, r, _ = features_for_family(raw)
        geom = np.log1p(g).reshape(*dims, -1)
        full = np.log1p(np.column_stack((g,r))).reshape(*dims,-1)
        descriptors = np.log2([[float(hw[d][k]) for k in ('sm_count','l2_cache_bytes','max_threads_per_sm')] +
                               [_shared_capacity(hw[d])] for d in devices])
        assert np.isfinite(descriptors).all()
        for split, assignment in splits.items():
            train = [i for i,s in enumerate(shapes) if assignment[s]=='train']
            test = [i for i,s in enumerate(shapes) if assignment[s]=='test']
            for di, dev in enumerate(devices):
                src = [j for j in range(len(devices)) if j!=di]
                # Fixed before replay: inverse squared distance with a one-unit offset,
                # equal units per hardware descriptor (one log2 unit = one doubling).
                dist = ((descriptors[src]-descriptors[di])**2).mean(axis=1)
                weights = 1 / (1 + dist)
                for col,mode in enumerate(('graph','individual')):
                    times = np.median(labels[...,col][src][:,train], axis=-1)
                    pg,cg = fit_mean(geom[src][:,train],times)
                    ph,ch = fit_mean(full[src][:,train],times)
                    kg,kh = shrink(cg.mean(0)),shrink(ch.mean(0))
                    weighted = shrink(np.average(ch,axis=0,weights=weights))
                    # Condition correlations only. Match the shared model's marginal variances.
                    rescale = np.sqrt(kh.diagonal()/weighted.diagonal())
                    kw = weighted * np.outer(rescale,rescale)
                    covs = [kg+25,kh+25,kw+25,kg]
                    wrong_first = np.stack([ph(full[j,test]).argmin(-1) for j in src])
                    for ti,i in enumerate(test):
                        a,b = pg(geom[di,i]),ph(full[di,i])
                        scores = evaluate([a,b,b,a],covs,labels[di,i,:,:,col].T)
                        # A first pick uses no pass observations. Averaging over scoring passes
                        # equals the six ordered-pair mean. Weight all wrong devices equally.
                        target_grid = labels[di,i,:,:,col]
                        relative = target_grid / target_grid.min(axis=0)
                        placebo = (relative[wrong_first[:,ti]] <= 1.05).mean()
                        for method,(s1,s4,mape) in zip(METHODS,scores):
                            out.append((family,dtype,split,shapes[i],dev,mode,method,s1,s4,mape,placebo))
    return pd.DataFrame(out,columns='family dtype split shape device mode method s1 s4 mape wrong_descriptor_s1'.split())


def summarize(rows):
    outputs = []
    contrasts = [('hardware_mean','geometry','s1'),('hardware_mean','geometry','s4'),
                 ('hardware_update','hardware_mean','s4'),('hardware_update','hardware_mean','mape'),
                 ('hardware_update','geometry_ridge','s4'),('hardware_mean','placebo','s1')]
    for mode, group in rows.groupby('mode'):
        for dim in ('all','device','family'):
            subsets = [('all',group)] if dim=='all' else group.groupby(dim)
            for name, part in subsets:
                # First average eligible devices in each precision, then precisions within shape.
                cols = ['family','split','shape','method']
                paired = part.groupby(cols+['dtype'])[['s1','s4','mape']].mean().groupby(cols).mean()
                wide = paired.unstack('method')
                placebo = part[part.method=='hardware_mean'].groupby(['family','split','shape','dtype']).wrong_descriptor_s1.mean()
                wide['s1','placebo'] = placebo.groupby(['family','split','shape']).mean()
                rng = np.random.default_rng(20261129)
                for t,c,metric in contrasts:
                    draws,means = [],[]
                    for _,g in wide.groupby(['family','split']):
                        v = (g[metric,t]-g[metric,c]).to_numpy()*100
                        means.append(v.mean())
                        draws.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(1))
                    lo,hi = np.quantile(np.mean(draws,axis=0),[.025,.975])
                    outputs.append((mode,dim,name,t,c,metric,np.mean(means),lo,hi))
    return pd.DataFrame(outputs,columns='mode grouping group treatment control metric delta_pp lo95 hi95'.split())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    data = run(args.root)
    assert len(data)==3582*2*4 and np.isfinite(data[['s1','s4','mape']]).all().all()
    args.output.mkdir(exist_ok=True,parents=True)
    data.to_csv(args.output/'cases.csv.gz',index=False)
    summary = summarize(data)
    summary.to_csv(args.output/'summary.csv',index=False)
    print(summary[summary.grouping=='all'].to_string(index=False))
