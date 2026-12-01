# Does cross-workload calibration improve the resource-aware Gaussian?

Four probes on a new workload reached 88.69% near-best success under CUDA graph replay with the existing resource-aware Gaussian. Measuring two reference candidates on each of seven other workloads beforehand raised success to 89.24%. The paired difference was +0.55 percentage points, with a simultaneous 95% interval of −0.08 to +1.17. The corresponding change in selected latency was −0.004% [−0.114%, +0.106%]. This experiment found little evidence that carrying a persistent device residual improves the strong resource-aware tuner in aggregate.

| Timing | Test probes | Original, 0 reference timings | Own family, 2 | Other families, 12 | All families, 14 | All minus original, pp (simultaneous 95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Graph replay | 1 | 68.26% | 68.02% | 67.63% | 67.34% | −0.92 [−2.09, +0.26] |
| Graph replay | 4 | 88.69% | 89.13% | 88.94% | 89.24% | +0.55 [−0.08, +1.17] |
| Individual launch | 1 | 51.14% | 50.84% | 50.91% | 51.13% | −0.003 [−0.99, +0.98] |
| Individual launch | 4 | 62.22% | 62.06% | 61.85% | 62.12% | −0.10 [−0.88, +0.68] |

Using only the two own-family reference timings gave +0.44 points [−0.02, +0.90] at four graph probes. Adding the other six families gave a further +0.11 points [−0.28, +0.50]. Under individual launches, using only the six other families increased first-pick latency by 1.27% [+0.36%, +2.20%] relative to the original Gaussian. Across-family borrowing could move a choice in the wrong direction. For example, all-family calibration reduced graph first-pick success for gather by 7.77 points [−12.07, −3.48] in the exploratory family breakdown.

## Model

We reuse the original target resource profile, source-only ridge fit, covariance shrinkage, common offset variance of 25, local timing-noise standard deviation of 0.05 and expected-improvement search. We partition its existing residual covariance into a persistent component and a workload-specific remainder. All calculations take place within a precision, timing mode and blocked split.

1. On each source device, compute the fitted model's log-latency residuals for training workloads and center each candidate vector across candidates. Average across training workloads on that device, then subtract the equal-device mean vector. For a family with $D$ source devices, stack the resulting vectors in device order as columns of $L$, scaled by $\sqrt{0.75/D}$. Each family has its own loadings. The same standard normal latent vector $z$ indexes source device directions across families.
2. A test workload gets a correction $Lz$ to the existing resource mean. The remaining within-workload candidate covariance is $K-LL^T$, where $K$ is the original shrunk residual covariance. The shared scale component of 25 remains intact. Without reference observations the latent state integrates out to exactly the original prior and covariance. An unconditioned state that receives and discards the reference timings therefore reproduces the original policy on every case.
3. Choose one reference workload in each family's training shape range, nearest the center after standardizing the training workload's log-size, categorical and causal features. Choose the candidate pair whose modeled persistent contrast variance is largest relative to its local contrast variance plus twice the observation-noise variance. Only source timings and training-shape features enter these choices.
4. Measure both candidates on the target device on pass $p$. Subtract the target resource model's expected log-latency contrast and the source-average residual contrast at this reference shape. Condition the common device state on those observations under independent local errors across reference workloads. Each arm uses the same prior, local variance model and observation noise. After conditioning, query the target test workload using the posterior mean and covariance and return its fastest measured probe.

Each reference contrast costs two target timings per precision and mode. With four test probes, the original and the three calibrated arms respectively consume 4, 6, 16 and 18 target timings for a single workload. The reference measurements can be reused across workloads sharing that fitted state. For example, using all seven references for $N$ test workloads costs $14+4N$ timings in that device/precision/mode/fold. The comparison estimates the incremental value of calibration given the same number of local probes.

## Evaluation and replication

The target device and the archived test shape range are held out of each fit. Only the chosen reference contrasts on distinct training-range workloads enter calibration. Anchors and local probes use pass $p$. Each chosen candidate is scored on both other passes, using the exhaustive minimum of that scoring pass for the 5% criterion and latency ratio. The six ordered pass pairs stay together. Overall rates average equally over eligible devices within precision, then precisions, shapes within family/range, and the fourteen family/range strata. FP16 covers five devices and BF16 covers four. The 10,000-draw paired shape-bootstrap bands simultaneously cover the five contrasts, two modes, two budgets and two outcomes within each table group. Family, device and precision breakdowns are exploratory and have separate groupwise bands. Inference conditions on the measured devices, passes, fitted models and selected anchors.

All 14,328 original-arm success values match the archived hardware-mean comparison exactly. Selected log-latency ratios reproduce the separate target-adaptive replay to numerical precision. [Resource-aware Gaussian](../hardware-belief/README.md) · [Target-adaptive replay](../hardware-feedback/README.md)

From the repository root, run

```sh
python -m analysis.surrogate.scripts.experiments.resource_state_calibration . results/comparisons/resource-state
```

The [anchor list](anchors.csv) identifies every reference shape, candidate pair and modeled signal and local variances. The [case file](cases.csv.gz) records the local and calibration budgets, six-pair near-best rate, and average selected log-latency ratio on each test workload. The [rates](rates.csv) and [paired contrasts](summary.csv) report overall, family, device and precision results. For a latency contrast, a negative percentage means that the first arm chose the faster kernel.
