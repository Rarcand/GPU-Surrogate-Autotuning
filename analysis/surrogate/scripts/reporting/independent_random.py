"""Exact sampling probabilities for four trials without replacement."""
from itertools import permutations
from math import comb

import numpy as np

BUDGET = 4
MODES = ('graph', 'individual')
PASSES = range(3)
PASS_PAIRS = tuple(permutations(PASSES, 2))
TOLERANCE = 0.05 + 1e-12


def winning_probabilities(latency, budget):
    """Return each candidate's chance of being the first sampled minimum."""
    n = len(latency)
    if not 1 <= budget <= n:
        raise ValueError(f'Cannot sample {budget} candidates from {n}')
    _, groups, counts = np.unique(latency, return_inverse=True, return_counts=True)
    total = comb(n, budget)
    remaining = n
    probabilities = []
    for group_size in map(int, counts):
        slower = remaining - group_size
        # Count subsets with this minimum. Random draw order gives each tied
        # candidate the same unconditional chance of winning.
        subsets = comb(remaining, budget) - comb(slower, budget)
        probabilities.append(subsets / (total * group_size))
        remaining = slower
    return np.asarray(probabilities)[groups]
