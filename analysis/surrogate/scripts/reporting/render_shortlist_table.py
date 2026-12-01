"""Render the graph-replay body of the four-trial comparison from replay outputs."""
import argparse
from pathlib import Path

import pandas as pd


POLICIES = {
    "exhaustive_shared": "Exhaustive, one shared choice",
    "exhaustive_local": "Exhaustive, local choice",
    "uniform_random_four": "Uniform random, four trials",
    "portfolio_coverage": "Reusable source portfolio",
    "lowest_four": "Source average, four lowest",
    "average_fixed": "Source average, fixed order",
    "average_adaptive": "Source average, adaptive order",
    "target_fixed": "Target profile, fixed order",
    "target_adaptive": "Target profile, adaptive order",
}


def render(comparisons):
    directory = comparisons / "architecture-bridge"
    portfolio = pd.read_csv(directory / "matched-portfolio-rates.csv")
    lowest = pd.read_csv(directory / "lowest-four.csv").query("family == 'all'")
    lowest = lowest.pivot(index=["dtype", "mode"], columns="metric", values="lowest_four")
    rates = pd.concat([
        pd.read_csv(directory / "absolute-rates.csv"),
        pd.read_csv(directory / "random-four.csv"),
        portfolio.query("family == 'all' and policy == 'portfolio_coverage'").rename(
            columns={"near_best_pct": "success_pct"}),
        lowest.reset_index().assign(policy="lowest_four").rename(
            columns={"success": "success_pct", "latency": "selected_over_best"}),
    ])
    rates = rates.query("mode == 'graph'").set_index(["policy", "dtype"], verify_integrity=True)
    rows = []
    for policy, label in POLICIES.items():
        cells = [label]
        for precision in ("float16", "bfloat16"):
            row = rates.loc[(policy, precision)]
            cells.extend([f"{row.success_pct:.2f}", f"{row.selected_over_best:.3f}"])
        rows.append(" & ".join(cells) + r"\\")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path)
    print(render(parser.parse_args().comparisons))
