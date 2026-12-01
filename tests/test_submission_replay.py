"""Regression checks for the selection rules and the published shortlist table."""
from itertools import permutations
from pathlib import Path
import unittest

import numpy as np

from analysis.surrogate.scripts.reporting.independent_random import winning_probabilities
from analysis.surrogate.scripts.reporting.matched_portfolio_four import greedy_portfolio, shape_distances
from analysis.surrogate.scripts.reporting.render_shortlist_table import render

ROOT = Path(__file__).resolve().parents[1]


class SubmissionReplayTests(unittest.TestCase):
    def test_random_winner_probabilities_include_ties(self):
        latency = np.array([3., 1., 4., 1., 2.])
        orders = list(permutations(range(len(latency)), 4))
        winners = [min(order, key=latency.__getitem__) for order in orders]
        expected = np.bincount(winners, minlength=len(latency)) / len(orders)
        np.testing.assert_allclose(winning_probabilities(latency, 4), expected)

    def test_coverage_portfolio_breaks_ties_by_index(self):
        timings = np.array([[1., 4., 1., 4.], [4., 1., 4., 1.]])
        self.assertEqual(greedy_portfolio(timings), [0, 1, 2, 3])

    def test_nearest_shape_accounts_for_gather_locality(self):
        local = 'gather:{"width": 32, "locality": "local"}'
        random = 'gather:{"width": 32, "locality": "random"}'
        np.testing.assert_array_equal(shape_distances([local, random], [local]), [[0., 2.]])

    def test_shortlist_rows_match_manuscript(self):
        manuscript = (ROOT / 'paper/main.tex').read_text()
        rows = render(ROOT / 'results/comparisons').splitlines()
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertIn(row, manuscript)
