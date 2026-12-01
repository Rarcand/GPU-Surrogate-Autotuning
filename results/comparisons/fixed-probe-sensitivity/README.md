# Fixed source-average probes

Does the Gaussian predictor still recommend a good fifth kernel when a different policy chose the first four? For each held-out device and shape, the archived source-average policy takes the mean of the eligible source profiles' predicted log latencies. Expected improvement fixes the entire probe order using those predictions in place of target timings. Every forecaster then receives the same four real timings. The Gaussian and offset forecasters retain the original target-aware initial latency profile. Training shapes, source devices, neighbor rule, and paired shape bootstrap follow the [common-probe experiment](../unqueried-preferences/README.md).

| Execution and decision | Stop at four | Gaussian | Offset | Neighbor | Uniform |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay, fifth pick within 5% of best remaining | — | 76.64% | 70.73% | 66.82% | 31.47% |
| Replay, measured winner within 5% of full-grid best | 87.77% | 89.08% | 88.42% | 89.46% | 88.15% |
| Individual launch, fifth pick within 5% of best remaining | — | 54.20% | 53.62% | 53.05% | 47.34% |
| Individual launch, measured winner within 5% of full-grid best | 63.52% | 64.06% | 63.76% | 64.83% | 64.53% |

For the fifth pick alone, the Gaussian replay advantage was 5.90 points [3.67, 8.14] over offset calibration and 9.81 points [6.36, 13.27] over the neighbor. The corresponding individual-launch differences were 0.59 [−0.47, 1.64] and 1.15 [−0.61, 2.92]. Each score uses a different timing pass from probe selection and observation. [Fifth-pick estimates by family and mode](recommendations.csv)

When the tuner measured the fifth candidate and returned its fastest measurement across all five, Gaussian replay success gained 1.30 points [0.45, 2.15] over stopping at four. It gained 0.66 [0.12, 1.20] over the offset fifth and trailed the neighbor fifth by 0.38 [−0.21, 0.98]. Under individual launches, it gained 0.54 [−0.06, 1.15] over stopping at four. The neighbor fifth led by 0.77 [0.08, 1.47]. The arithmetic mean full-grid latency ratios for Gaussian and neighbor were 1.0243 and 1.0235 under replay and 1.3817 and 1.3712 under individual launches. The intervals displayed here are paired simultaneous 95% intervals across 32 endpoints per contrast within each evaluation. [Retained-winner estimates](deployment.csv)

We verified all 7,164 ordered four-candidate paths against the first four entries of a separate invocation of the original eight-query source-average fixed policy. For each of those cases, four-probe success matched the archived result within 1.2e−16. The probe IDs index the zero-based sorted configuration strings for each family and precision. [Fixed paths](probe-paths.csv.gz) · [Prediction scores](summary.csv) · [Pair counts](counts.csv) · [Case outcomes](cases.csv.gz)

From the repository root, run

```sh
python -m analysis.surrogate.scripts.experiments.unqueried_preferences . results/comparisons/fixed-probe-sensitivity --probe-policy fixed-source-average
```
