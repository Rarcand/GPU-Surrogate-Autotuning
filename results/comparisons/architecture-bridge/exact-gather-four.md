# Exact four-configuration portfolios for embedding gather

On 40 held-out gather shapes, the shape-specific source-average list reached 90.42% near-best success in FP16 graph replay and 90.73% in BF16. Enumerating every possible four-configuration set gave the following held-out results. Each interval covers the paired advantage of the shape-specific list. A negative latency change means its retained kernel ran faster.

| Precision | Objective on source training grids | Exact portfolio success | Success difference (pp), 95% CI | Selected latency change, 95% CI |
|---|---|---:|---:|---:|
| FP16 | Maximize near-best coverage | 70.92% | +19.50 [9.71, 29.29] | −2.35% [−3.59, −1.10] |
| BF16 | Maximize near-best coverage | 73.96% | +16.77 [8.12, 25.43] | −2.56% [−4.12, −0.97] |
| FP16 | Minimize mean log slowdown | 65.42% | +25.00 [15.09, 34.91] | −3.36% [−4.97, −1.71] |
| BF16 | Minimize mean log slowdown | 78.23% | +12.50 [4.17, 20.83] | −1.98% [−3.49, −0.44] |

All eight individual-launch intervals include zero. The gather replay advantage survives exact source optimization under either objective. The fitted prior and its trial-selection rule also differ from these portfolios, so attributing the full gap to shape features would require a matched model ablation.

## Selection and scoring

Each fold holds out one target GPU and one size range. For each precision and timing mode, the search enumerates all 4,845 four-element subsets of the 20 candidates. Every source GPU and training shape contributes one grid of three-pass median timings. The coverage objective maximizes the number of source grids with a member within 5% of the grid minimum, then minimizes mean best-member log slowdown. The latency objective directly minimizes that mean. Any remaining tie uses the lexicographically first sorted tuple of canonical candidate indices.

Trial order can change which kernel is retained when target measurements tie. Within the chosen set, we order trials greedily using that same source objective, with ties resolved by canonical index after the objective's own tie rules. This preserves the earlier greedy portfolio's ordering whenever it selected the same set. Both procedures retain the first tied minimum on the selection pass and score it on each other pass, giving six ordered pairs per case. The replay checks the archived source-average results for all 720 gather device/shape/precision/mode cases.

The paired bootstrap resamples shapes within each of the two held-out ranges, carrying all of a shape's devices and policy outcomes together. Estimates weight eligible devices and the two ranges equally. The table uses 20,000 bootstrap draws and a simultaneous 95% band over the 16 gather contrasts (two objectives, two precisions, two modes, and two endpoints). These intervals condition on the measured devices, source folds and timing passes.

[All results](exact-gather-four.csv) gives absolute near-best percentages and geometric mean selected-to-minimum latency ratios in the two outcome columns. It also reports paired effects, pointwise intervals and the simultaneous bands in the `global95` columns. [Training results and trial orders](exact-gather-four-orders.csv) records the exact and greedy source objectives and the exact portfolio's four ordered configuration keys for each fold. Exact sets matched the corresponding greedy sets in 15 of 36 coverage folds and 19 of 36 latency folds.

Run from the repository root.

```sh
python -m analysis.surrogate.scripts.reporting.exact_gather_four . results/comparisons/architecture-bridge
```
