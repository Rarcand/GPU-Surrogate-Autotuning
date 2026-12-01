# What do four target timings reveal about unmeasured kernels?

A target-aware Gaussian policy chooses four distinct candidates on one timing pass. Each forecaster receives the same four candidate IDs and the same timings. We score predictions for the remaining candidates on each of the other two passes, rotating the selection pass. The outcome measures predictive accuracy conditional on the Gaussian policy's probes. Deployment performance is measured separately in the [hardware and feedback comparison](../hardware-feedback/README.md).

| Execution and endpoint | Offset | Full Gaussian | Difference (simultaneous 95% interval) |
| --- | ---: | ---: | ---: |
| Graph replay, all pairs | 78.47% | 80.60% | +2.13 points [+1.66, +2.61] |
| Graph replay, pairs separated by over 5% | 85.24% | 87.92% | +2.69 points [+2.00, +3.37] |
| Graph replay, absolute log error | 0.2027 | 0.1893 | −0.0134 [−0.0165, −0.0102] |
| Individual launch, all pairs | 57.99% | 58.21% | +0.22 points [−0.15, +0.58] |
| Individual launch, pairs separated by over 5% | 58.77% | 59.24% | +0.47 points [−0.13, +1.07] |
| Individual launch, absolute log error | 0.2987 | 0.2921 | −0.0066 [−0.0076, −0.0056] |

Among replay pairs separated by over 5%, the full update improved ordering in GEMM (+5.21 points), Conv2D (+4.46), attention (+3.50) and residual layer normalization (+3.39), with simultaneous intervals above zero. Gather already reached 96.72% with the offset model. Under individual launches, gather gained 2.21 points [+0.87, +3.55]. The anchored update achieved aggregate ordering accuracy within 0.004 points of the full update on both pair sets and in both modes. The full Gaussian update had lower mean absolute log error than the anchored update by 0.0049 under replay and 0.0082 under individual launch.

Each mode contributed 2,448,360 unqueried pair comparisons across the pass rotations. Of those, 2,098,216 replay comparisons and 1,918,723 individual-launch comparisons exceeded the 5% gap. Of the 3,582 cases per mode, 347 under replay and 596 under individual launch had no separated pairs across their six rotations.

## Forecasts

The experiment reuses the resource-aware relative prior, shrunken source residual covariance and geometry-only workload scale estimated by [ridge regression](../../../analysis/surrogate/scripts/experiments/unqueried_preferences.py). Fitting holds out the target device and target shape range. Both precisions use two-byte operand geometry. The shared initial forecast is the centered relative prior plus the scale estimate, in natural-log milliseconds. Probe selection exactly follows the resource policy's original expected-improvement rule. It starts from the original relative prior.

* **Prior** uses the common initial forecast. Evaluating it on the same four-probe complement holds the scoring set fixed.
* **Offset** fits one additive shift to all candidates using the four residuals (measured minus predicted log latency). Its prior variance is 25 and its observation variance is 0.0025. This is the Gaussian update restricted to a common shift. Its ranking is identical to the initial ranking.
* **Gaussian** uses the same scalar prior plus the full shrunken candidate covariance. Its posterior mean can change the predicted ordering among unmeasured candidates.
* **Anchored** uses the existing ridge update that takes the first measured latency as its anchor and conditions on the other three measured log-latency differences using the same residual covariance. This applies the comparison update to the same four Gaussian probes.
* **Neighbor** searches the eligible source training shapes and devices from the same family, precision and mode. Each donor supplies its complete grid of three-pass median log latencies. For each donor, subtract its four-probe mean from its four log latencies and do the same for the target observations. Choose the four donors with the smallest squared Euclidean distance between these centered vectors, breaking ties by sorted source device and shape. Shift each donor's full grid to the target's observed four-probe mean and average the four grids, with equal weight. The neighbor rule has no fitted covariance or hardware-feature mapping. The choice of four neighbors was fixed for this retrospective comparison.
* **Uniform** predicts the same log latency, the mean of the four measured values, for all remaining candidates. This gives half credit on every pair. For a recommendation we average each endpoint exactly over all remaining candidates.

The anchored and full Gaussian updates share the same source covariance. Subtracting the first observation removes a common device/shape offset. With a diffuse prior on that offset, Gaussian conditioning on observed contrasts gives essentially the same candidate ordering. Their matched ranking scores check this expected agreement. The neighbor predictor provides a separate test of the value of the Gaussian modeling assumptions.

## A recommendation after four probes

For every selection pass, each method picks its single lowest predicted latency among the unmeasured candidates, breaking exact ties by candidate index. For each independent scoring pass, divide its measured latency by the fastest among those same remaining candidates. We report the arithmetic mean of these latency ratios and the percentage within 5% of that remaining minimum. Each recommendation receives its score without exposing any fifth timing to the predictor. The uniform recommendation is the exact expectation over a single random remaining candidate. These endpoints evaluate use of the forecast for the next choice and have a different denominator from the deployed tuner's best-of-four result.

| Execution | Gaussian | Offset | Source neighbor | Uniform |
| --- | ---: | ---: | ---: | ---: |
| Graph replay, fifth pick within 5% | 73.88% | 67.39% | 66.44% | 31.31% |
| Graph replay, mean latency ratio to best remaining | 1.051 | 1.077 | 1.086 | 1.558 |
| Individual launch, fifth pick within 5% | 56.55% | 56.22% | 53.61% | 47.33% |
| Individual launch, mean latency ratio to best remaining | 1.380 | 1.382 | 1.401 | 1.497 |

Under replay, the Gaussian fifth pick gained 6.50 points [4.23, 8.77] over offset calibration and 7.44 points [3.82, 11.07] over the source neighbor. Both Gaussian formulations reached 73.88%. Under individual launches, the Gaussian advantage was 0.33 points [−0.85, 1.52] over offset calibration and 2.95 points [1.01, 4.88] over the neighbor. The neighbor nonetheless had lower individual-launch absolute log error (0.249 vs 0.292). Among separated replay pairs, the neighbor trailed the Gaussian overall by 6.51 points [4.53, 8.49] and led in GEMM by 1.92 points [0.76, 3.08].

The [fifth-pick results](recommendations.csv) use the same weighting and paired shape resampling as the forecast scores. For each contrast a simultaneous 95% band covers the 32 recommendation endpoints (two endpoints, two modes, seven families and their average). The ratio difference is expressed in units of the scoring-pass remaining minimum.

## What survives when the current winner is retained?

We measure the proposed fifth candidate on the selection pass and retain it if it beats the fastest of the four probes on that pass. Ties retain the incumbent. The scoring pass then evaluates the retained candidate against the fastest of the **whole** grid. For a uniform fifth probe we average the result over every possible remaining candidate. The four-probe success rates reproduce the resource-aware policy in the archived hardware-feedback experiment.

| Final success within 5% | Stop at four | Gaussian fifth | Offset fifth | Source-neighbor fifth | Uniform fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Graph replay | 88.69% | 89.83% | 89.17% | 90.08% | 89.08% |
| Individual launch | 62.22% | 63.27% | 63.23% | 63.57% | 63.15% |

Under replay, measuring the Gaussian fifth choice gained 1.14 points [0.40, 1.88] over stopping at four and 0.65 points [0.10, 1.20] over using an offset-only fifth choice. Its success difference from a neighbor fifth was −0.26 points [−0.91, 0.39]. The neighbor gave a lower mean final latency ratio (1.0218 versus 1.0234 for Gaussian). A forecaster can improve fifth-choice quality on tasks that already have a near-best incumbent. The incremental value to the retained winner depends on the tasks for which the fifth timing improves that incumbent. Under individual launches, the Gaussian fifth gained 1.05 points [0.47, 1.63] over stopping at four and 0.12 [−0.41, 0.65] over the uniform fifth. The [full-grid results](deployment.csv) give a separate simultaneous 95% band over the 32 deployment endpoints per contrast.

## Scores and intervals

For each pass rotation we score every unordered pair of unqueried candidates. Agreement earns one, disagreement earns zero, and a tie in either the forecast or measurement earns half. A difference within 1e-12 natural log units is treated as a tie. We report accuracy on all pairs and on pairs for which the slower candidate takes over 1.05 times as long on the scoring pass (comparison tolerance 1e-12 in natural-log units). Mean absolute log error weights each unqueried candidate equally in each rotation.

In each device, shape, precision and mode we sum pair counts and credits across the six ordered pass rotations. Cases without eligible separated pairs contribute zero to both numerator and denominator for that endpoint. Each shape receives equal weight within its family and size range. Within shape we average device counts and credits for each precision, then average the two precisions. Within each family and range the accuracy is the ratio of accumulated credit to eligible pairs, so each eligible pair in a weighted case receives the same weight. The family result averages the two range accuracies. The overall estimate weights the seven families equally. Intervals resample shapes within family and size range, preserving devices, precisions, modes, passes and methods for each shape. The 10,000 paired bootstrap draws yield pointwise percentile intervals and simultaneous bands using the maximum standardized absolute bootstrap deviation over all 48 endpoints (seven families plus their average, two modes, three metrics), separately for each method contrast. They condition on the five device environments and fitted models.

[Summary estimates](summary.csv) give percentages and percentage-point differences for accuracy and natural-log units for error. [Pair counts](counts.csv) give raw denominators by mode and family before the macro weights, including cases with zero separated pairs. [Case outcomes](cases.csv.gz) retain pass-summed denominators, credits and mean absolute log errors.

From the repository root, run

```sh
python -m analysis.surrogate.scripts.experiments.unqueried_preferences . results/comparisons/unqueried-preferences
```

[Retention transitions](retention.csv) record when the fifth trial replaced the incumbent on the selection pass and whether the retained kernel crossed the 5% cutoff on the scoring pass. In 10,746 graph-replay decisions, the surrogate replaced its incumbent 855 times (7.96%) and nearest-source matching did so 983 times (9.15%). With equal family, size-range and precision weights, the rates were 9.89% and 10.87%. The surrogate moved 1.66% of weighted cases inside the cutoff and 0.53% outside it. For nearest-source matching the corresponding rates were 1.91% and 0.51%. Subtracting losses from gains gives the improvement over stopping at four, up to rounding.
