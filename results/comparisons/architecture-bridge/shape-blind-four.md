# Input shape in the four-query Gaussian list

Averaging the prior over training shapes gives the Gaussian planner one reusable four-candidate list per kernel family, precision, execution mode, training split and held-out GPU. Table II's source-average fixed policy instead evaluates the prior on the particular test shape. Both use the same fitted regression, source GPUs, candidate grid, covariance, expected-improvement rule and four local measurements. The comparison estimates the effect of supplying the deployment shape to this fitted planner.

| Execution | Precision | Training-shape average, near-best | Test shape, near-best | Difference in near-best rate, pp | Change in selected latency |
|---|---|---:|---:|---:|---:|
| Graph | FP16 | 67.25% | 86.42% | +19.17 [15.53, 22.81] | −4.51% [−5.31, −3.70] |
| Graph | BF16 | 71.33% | 89.13% | +17.80 [13.63, 21.97] | −4.68% [−5.60, −3.76] |
| Individual | FP16 | 61.27% | 61.15% | −0.12 [−2.03, 1.79] | −0.18% [−1.29, 0.94] |
| Individual | BF16 | 64.69% | 65.89% | +1.20 [−1.14, 3.54] | −0.56% [−1.55, 0.45] |

Each source GPU and training shape receives equal weight when averaging the model's predicted relative log latencies candidate by candidate. The reusable list is constructed before evaluating any test-shape prior or target timing. On the same grids, the shape-specific policy evaluates each source GPU's profile on the test shape and averages across sources. Both policies substitute their own predicted means for observations during list construction. The retained candidate minimizes measured latency among the four on the selection pass, with ties resolved by list order. Each of the other two passes scores that choice. Near-best means within 5% of the scoring-pass grid minimum. Latency changes compare geometric means of selected kernel times.

Across both precisions, the graph gains concentrate in Conv2D (+65.38 to +67.38 points), GEMM (+34.67 to +35.28) and gather (+19.79 to +26.50). The four remaining families each gained at most 2.43 points. A reusable list learned by optimizing source-task coverage directly is a different policy. These estimates describe the effect of the shape input under the fitted Gaussian planner and the archived held-out input ranges.

The reproduction checks both shape-specific metrics against every archived four-query fixed source-average case to absolute tolerance 10⁻¹². The 7,164 cases span 398 distinct shapes, with five FP16 GPUs, four BF16 GPUs and two timing modes. The paper's weights average eligible GPUs within shape, then shapes within each family and range. The two ranges have equal weight in each family and all seven families have equal weight in the overall result. The paired bootstrap uses 20,000 draws of shapes within each family and range. Intervals in the table cover all 64 family and aggregate contrasts jointly and condition on the fitted models, timing passes and devices. The [full results](shape-blind-four.csv) also include pointwise intervals and seven-family bands. The two policy columns report absolute near-best rates in percent or geometric mean latency relative to the scoring-pass best.

From the repository root, run

```sh
python -m analysis.surrogate.scripts.reporting.shape_blind_four . results/comparisons
```
