"""Compare two adaptive four-trial policies on the same held-out workloads."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(folder):
    keys = ["family", "split", "shape", "dtype", "device", "mode"]
    cases = pd.read_csv(folder / "cases.csv.gz")
    methods = ["hardware_mean", "geometry_ridge"]
    paired = cases[cases.method.isin(methods)].pivot(
        index=keys, columns="method", values="s4"
    )
    feedback = pd.read_csv(folder.parent / "hardware-feedback" / "cases.csv.gz")
    target = feedback[(feedback.policy == "target_adaptive") & (feedback.budget == 4)]
    target = target.set_index(keys).success.sort_index()
    if not paired.index.equals(target.index) or len(paired) != 7164:
        raise ValueError("Four-trial policy cases do not match the full comparison panel")
    if paired.isna().any().any() or not np.allclose(
        paired.hardware_mean, target, rtol=0, atol=1e-12
    ):
        raise ValueError("Incomplete outcomes or inconsistent target-profile success")

    # Average devices within precision, then give both precisions equal weight.
    shape_keys = ["family", "split", "shape", "mode"]
    by_dtype = paired.groupby(shape_keys + ["dtype"]).mean()
    by_shape = 100 * by_dtype.groupby(shape_keys).mean()
    rates = by_shape.groupby(["family", "split", "mode"]).mean().groupby("mode").mean()
    delta = (by_shape.hardware_mean - by_shape.geometry_ridge).unstack("mode")

    # Resample each shape as a unit across devices, precisions, methods and modes.
    rng = np.random.default_rng(20261129)
    draws = np.zeros((10000, len(delta.columns)))
    strata = delta.groupby(["family", "split"])
    for _, stratum in strata:
        values = stratum.to_numpy()
        indices = rng.integers(len(values), size=(len(draws), len(values)))
        draws += values[indices].mean(axis=1) / strata.ngroups
    estimate = rates.hardware_mean - rates.geometry_ridge
    sd = draws.std(axis=0, ddof=1)
    max_z = np.max(np.abs((draws - estimate.to_numpy()) / sd), axis=1)
    half_width = np.quantile(max_z, 0.95) * sd
    return pd.DataFrame({
        "world_model_success_pct": rates.hardware_mean,
        "geometry_ridge_success_pct": rates.geometry_ridge,
        "difference_pp": estimate,
        "simultaneous_95_low_pp": estimate - half_width,
        "simultaneous_95_high_pp": estimate + half_width,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hardware_belief_folder", type=Path)
    folder = parser.parse_args().hardware_belief_folder
    compare(folder).to_csv(folder / "four-trial-geometry-ridge.csv", float_format="%.10f")
