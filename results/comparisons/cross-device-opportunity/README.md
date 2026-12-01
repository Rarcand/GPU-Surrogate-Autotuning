# How much does a separate configuration for each GPU buy?

For the same workload shape, a configuration chosen separately for each GPU more often stayed within 5% of the fastest kernel on a fresh CUDA graph timing pass. The advantage over one shared configuration was 11.37 percentage points for FP16 and 9.50 for BF16. The shared configuration also ran 1.66% and 1.22% slower, respectively, in geometric mean latency. The difference between these two endpoints matters for workloads with several similarly fast candidates.

| Timing and precision | Device-specific near-best | Shared near-best | Other GPUs only, near-best | Device-specific minus shared, pp (95% interval) | Shared latency above device-specific (95% interval) |
|---|---:|---:|---:|---:|---:|
| Graph replay, FP16 | 86.88% | 75.51% | 70.43% | +11.37 [10.41, 12.36] | +1.66% [1.49, 1.84] |
| Graph replay, BF16 | 89.57% | 80.07% | 74.23% | +9.50 [8.53, 10.46] | +1.22% [1.06, 1.38] |
| Individual launch, FP16 | 63.00% | 59.42% | 58.32% | +3.58 [2.87, 4.31] | +0.46% [0.03, 0.88] |
| Individual launch, BF16 | 68.97% | 65.08% | 63.49% | +3.89 [3.12, 4.67] | +0.90% [0.50, 1.29] |

## Differences by workload

The table gives the device-specific gain in near-best rate over a shared choice. The latency columns express the geometric mean shared/device-specific ratio as a percentage change under graph replay.

| Family | Shapes | FP16 graph, pp | BF16 graph, pp | FP16 graph, latency | BF16 graph, latency | FP16 individual, pp | BF16 individual, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| GEMM | 75 | +39.73 | +35.72 | +5.49% | +4.39% | +10.27 | +13.61 |
| Conv2D | 104 | +16.15 | +11.26 | +2.25% | +1.31% | +5.64 | +6.05 |
| Attention | 250 | +14.03 | +10.82 | +2.05% | +1.35% | +7.11 | +6.50 |
| Residual layer normalization | 187 | +6.29 | +3.90 | +0.85% | +0.37% | +1.00 | +0.56 |
| Gather | 100 | +3.87 | +4.67 | +0.88% | +1.10% | +0.40 | −1.04 |
| Softmax | 142 | −0.14 | +0.18 | +0.18% | +0.13% | +1.13 | +1.23 |
| Cross-entropy | 142 | −0.35 | −0.03 | +0.04% | −0.04% | −0.49 | +0.29 |

For graph replay, the near-best gain was positive on every ordered pass pair for GEMM, Conv2D, attention, residual layer normalization, and gather, in both precisions. For softmax and cross-entropy the gain changed sign across pass pairs, and their pointwise shape-bootstrap intervals included zero. Individual-launch rankings were less stable. On FP16, selecting the exact same device-specific winner twice happened 61.12% of the time under graph replay and 18.19% under individual launch. In BF16 the rates were 63.85% and 19.05%. Across the six individual-launch pass pairs the overall shared/device-specific latency change ranged from −0.94% to +1.99% in FP16 and −0.65% to +2.67% in BF16.

## Sensitivity to the shared selection objective

A second shared selector directly maximizes the number of GPUs on which a candidate is within 5% of the fastest configuration on the selection pass. Ties go first to the smaller equal-device mean log slowdown, then to the sorted configuration ID. The shared choice is scored on each different pass, exactly as above.

| Timing and precision | Coverage-maximizing shared success | Device-specific minus coverage-maximizing shared, pp (95% interval) | Shared latency above device-specific (95% interval) |
|---|---:|---:|---:|
| Graph replay, FP16 | 77.17% | +9.71 [8.82, 10.61] | +1.67% [1.49, 1.85] |
| Graph replay, BF16 | 81.17% | +8.40 [7.51, 9.27] | +1.26% [1.10, 1.42] |
| Individual launch, FP16 | 60.98% | +2.02 [1.38, 2.67] | +0.32% [−0.11, 0.77] |
| Individual launch, BF16 | 66.83% | +2.14 [1.46, 2.81] | +0.71% [0.30, 1.11] |

The same five families retain a positive device-specific graph-replay advantage, with pointwise 95% shape intervals above zero for each precision. The FP16/BF16 gains in percentage points are 36.71/33.72 for GEMM, 12.12/9.38 for Conv2D, 11.89/9.38 for attention, 4.39/2.85 for residual layer normalization and 3.30/3.38 for gather. Softmax gives 0.00/0.03 and cross-entropy gives −0.45/0.03. The [coverage-maximizing comparison](coverage-shared.csv) includes latency and near-best results for all seven families and all four precision/mode combinations.

## Selection and scoring

This empirical diagnostic uses exhaustive timing grids and measures how much specialization recurs across passes. It covers all 1,000 workload shapes and 15,000 shape/configuration combinations per precision. FP16 covers A100, H100, RTX 3070 (WSL), RTX A5000 and T4. BF16 covers the first four. Precision comparisons therefore describe different device panels. Device, software stack and execution environment vary together. Attributing the differences to a particular hardware feature would require independent variation of that feature.

For each shape, precision, mode and selection pass, the primary comparison chooses three configurations for each target GPU.

- **Device-specific** chooses the fastest candidate on the target GPU.
- **Shared** chooses one candidate across all eligible GPUs, including the target. It minimizes the equal-device mean log ratio of candidate latency to the corresponding device minimum. This objective gives each GPU equal weight and minimizes geometric mean relative latency.
- **Other GPUs only** uses the same objective on all eligible GPUs except the target. This is a higher-information reference for transfer to new shapes because every source GPU has already run every candidate on the exact test shape.

All three procedures break exact ties by sorted configuration ID. The first two require an exhaustive target grid on the selection pass. Their difference describes an empirical opportunity for specialization. Few-probe deployment and any formal upper bound require separate evaluation. The other-GPU choice uses zero target timings for selection. We score each selected candidate on both remaining passes, relative to the exhaustive minimum on that scoring pass. The scoring-pass identities enter only the exact-repeat check. This yields 108,000 target/mode/precision/shape/pass-pair records.

We average over the six ordered pass pairs and eligible devices for each shape, then equally over shapes within family and equally over the seven families. Latency ratios use the same weights in log space. Intervals use 10,000 paired shape-bootstrap draws within family, retaining each shape's devices and all six pass pairs. These pointwise percentile intervals condition on the observed devices and passes. The minimum and maximum over the six pass-pair summaries are reported separately.

## Reproduction

From the repository root, run

```sh
python -m analysis.surrogate.scripts.reporting.cross_device_opportunity . results/comparisons/cross-device-opportunity
```

The [pass-level results](cases.csv.gz) include the primary and coverage-maximizing configuration IDs, their scoring-pass latencies in milliseconds, the scoring minimum, and exact ID agreement between passes. The [summary](summary.csv) reports the near-best rates, geometric latency ratios, exact repeat rates, paired intervals, and pass-pair ranges for each family and the equal-family aggregate.
