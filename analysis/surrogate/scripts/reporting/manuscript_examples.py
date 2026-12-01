"""Reproduce the paper's row-grouping, timing-spread and fifth-trial examples."""

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.surrogate.scripts.experiments.hardware_belief_replay import read_data


def row_grouping():
    timings = {}
    with zipfile.ZipFile("results/datasets/gpu-tuning-five-device-current.zip") as archive:
        with archive.open("candidate_passes.csv") as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream)):
                if (row["workload_id"] == "residual_layernorm-128-1024-float16"
                    and row["device"] in ("H100", "T4")
                    and row["config_id"] in ("block_rows1-num_warps8", "block_rows2-num_warps8")):
                    key = row["device"], int(row["pass_index"]), row["config_id"]
                    assert key not in timings and row["correctness_pass"] == "1"
                    timings[key] = float(row["graph_median_ms"])
    print("Change in replay latency from one row to two (%)")
    print("Device    Pass 0    Pass 1    Pass 2")
    for device in ("H100", "T4"):
        changes = []
        for p in range(3):
            ratio = timings[device, p, "block_rows2-num_warps8"] / timings[device, p, "block_rows1-num_warps8"]
            changes.append(f"{100 * (ratio - 1):+8.1f}")
        print(f"{device:6s}", *changes)


def success_rates(report, metric):
    with (Path("results/comparisons/unqueried-preferences") / report).open() as stream:
        rates = {}
        for row in csv.DictReader(stream):
            if (row["family"], row["mode"], row["metric"], row["reference"]) == ("all", "graph", metric, "offset"):
                rates["offset"] = float(row["reference_value"])
                rates[row["update"]] = float(row["update_value"])
        return rates


def timing_sensitivity(root):
    data, _, _ = read_data(root)
    fp16 = data[data.dtype == 'float16']
    times = fp16.pivot(index=['device', 'workload_id', 'config_id'],
                       columns='pass_index', values='graph_median_ms')
    spread = 100 * (times.max(axis=1) / times.min(axis=1) - 1)
    print("\nFP16 graph replay spread across three passes (%)")
    print(spread.groupby(level='device').quantile([.5, .9]).unstack().round(2).to_string())

    results = root / 'results/comparisons'
    policies = pd.read_csv(results / 'hardware-feedback/cases.csv.gz')
    fixed = policies.query("dtype == 'float16' and mode == 'graph' and budget == 4 and policy == 'average_fixed'")
    exhaustive = pd.read_csv(results / 'cross-device-opportunity/cases.csv.gz')
    exhaustive = exhaustive.query("dtype == 'float16' and mode == 'graph'").copy()
    exhaustive['local_log_ratio'] = np.log(exhaustive.device_ms / exhaustive.best_ms)
    names = fp16[['workload_id', 'shape']].drop_duplicates().rename(columns={'workload_id': 'workload'})
    local = exhaustive.merge(names, on='workload', validate='many_to_one')
    local = local.groupby(['family', 'shape', 'device']).local_log_ratio.mean()
    paired = fixed.merge(local, on=['family', 'shape', 'device'], how='left', validate='one_to_one')
    assert paired.local_log_ratio.notna().all() and len(paired) == 398 * 5
    paired['log_gap'] = paired.log_ratio - paired.local_log_ratio
    print("\nFixed shortlist slowdown vs exhaustive tuning (FP16 graph replay)")
    for label, rows in [('All five GPUs', paired), ('Excluding A100 from scoring', paired[paired.device != 'A100'])]:
        by_shape = rows.groupby(['family', 'split', 'shape']).log_gap.mean()
        by_range = by_shape.groupby(level=['family', 'split']).mean()
        mean_log_gap = by_range.groupby(level='family').mean().mean()
        print(f"{label}: {100 * np.expm1(mean_log_gap):.2f}%")


if __name__ == "__main__":
    row_grouping()
    fifth = success_rates("recommendations.csv", "recommend_success")
    retained = success_rates("deployment.csv", "final_success")
    print("\nGraph-replay near-best success (%)")
    print("Forecaster             Fifth  Retained")
    for method, label in (("offset", "Offset only"), ("gaussian", "Gaussian surrogate"),
                          ("anchored", "Anchored ridge"),
                          ("neighbor", "Nearest-source matching")):
        print(f"{label:23s} {fifth[method]:5.2f}    {retained[method]:5.2f}")
    timing_sensitivity(Path.cwd())
