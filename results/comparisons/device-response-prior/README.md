# Device-conditioned empirical response surfaces

## Design fixed before target replay

Each source GPU supplies a response surface in workload-shape space. A profile is the vector of natural log candidate latencies, centered over candidates, using three-pass medians. For each test shape, average training profiles on each donor with Gaussian weights on the squared Euclidean distance between log2 numerical workload dimensions. The fourth nearest eligible shape sets the bandwidth. Match the categorical locality and causal fields when available. The comparator takes an equal mean across these donor profiles. The hardware model uses donor weights proportional to 1 / (0.25 + mean squared log2 distance), with equal weight for SM count, L2 capacity, peak board memory bandwidth, and unified cache/shared-memory pool per SM.

Shrink the hardware prediction toward the equal mean. Fit one coefficient between zero and one per outer device, shape split, kernel family, precision and timing mode by least squares on centered profiles. Every inner prediction holds out one source GPU and the predicted shape on every donor. Estimate one covariance from the uniform model’s inner residuals. Both models use that covariance with the repository’s diagonal shrinkage, common offset variance 25, observation noise variance 0.0025 and expected improvement. For absolute location before feedback both candidate profiles have mean zero in log milliseconds. Predicted differences determine the first query and the shared Gaussian offset calibrates once queries begin.

The matched primary contrast compares the hardware model with the uniform model. A secondary contrast compares the hardware model with the archived target-resource adaptive Gaussian from the hardware-feedback experiment. Budgets are 1, 2, 4 and 8, under graph and individual launch timing. Report held-out-pass 5% success and selected/best latency ratio. Paired shape-cluster bootstrap intervals simultaneously cover both contrasts, both metrics, both timing modes and all four budgets in the overall table. The two archived shape ranges have disjoint test shapes. Individual GPU and family results describe heterogeneity.

## Results

Under graph replay, adding hardware donor weights reduced first-choice latency by 0.85% relative to uniform mixing. The simultaneous 95% interval spans a 0.43% to 1.27% reduction. The hardware model selected a candidate within 5% of the held-out best on 55.51% of first queries, compared with 54.43% for uniform mixing. The paired success difference was +1.08 percentage points [−0.26, +2.41]. By GPU, the first-choice graph latency changes were −4.30% on A100, −0.29% on H100, +0.15% on RTX 3070, +0.66% on RTX A5000 and +0.32% on T4. These descriptive subsets have different precision coverage.

| Mode | Queries | Hardware success | Uniform success | Resource Gaussian success | Hardware / best latency | Uniform / best latency | Resource / best latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph | 1 | 55.51% | 54.43% | 68.26% | 1.1380 | 1.1477 | 1.0654 |
| Graph | 4 | 84.72% | 85.24% | 88.69% | 1.0296 | 1.0276 | 1.0229 |
| Individual | 1 | 46.28% | 46.23% | 51.14% | 1.2676 | 1.2675 | 1.2398 |
| Individual | 4 | 59.26% | 59.94% | 62.22% | 1.2051 | 1.2032 | 1.2006 |

At four queries, the hardware-minus-uniform success difference was −0.52 points [−1.79, +0.76] on graph replay and −0.68 points [−1.22, −0.15] on individual launches. The corresponding latency changes were +0.20% [−0.02, +0.42] and +0.16% [−0.25, +0.58]. At eight queries the individual-launch success difference was −0.61 points [−1.09, −0.12]. The archived resource Gaussian achieved higher success than the hardware surface on both timing modes at one and four queries. Its four-query advantage was 3.97 points [1.85, 6.08] on graph replay and 2.96 points [1.50, 4.42] on individual launches.

Across 126 outer fits per mode, the source-selected hardware coefficient had median 1 on graph timings and 0 on individual timings. It hit the lower bound in 2 graph fits and 67 individual fits. The hardware specifications identify a device/software environment and several descriptors vary together. The first-choice result estimates the combined predictive value of those descriptors on these measured boards.

## Evaluation and reproduction

Each outer fold withholds one device and one archived test-shape range. Four source GPUs contribute to an FP16 fit and three to a BF16 fit. All seven kernel families contribute, for 3,582 held-out device/precision/shape cases per mode and 398 distinct held-out workload specifications. Each of three passes supplies selection timings in turn and the other two supply held-out scores. Each policy returns the fastest measured candidate among its probes. Success is the fraction of ordered pass pairs within 5% of that scoring pass's best. Selected/best is the geometric mean of the pass-paired latency ratios. The scoring-pass oracle cancels in the paired log-ratio difference, so the reported percent contrasts also describe selected latency directly.

The macro mean first averages eligible devices within precision, then precisions within shape, shapes within each family/range, and finally the 14 family/range means. The 10,000 paired within-family/range shape bootstrap samples keep all passes, devices, precisions, policies, budgets and timing modes together. The maximum standardized centered bootstrap deviation gives simultaneous 95% intervals across the 32 overall contrasts. These intervals condition on the archived devices, passes, outer fits and shape ranges. The source-validation errors served to fit the shrinkage coefficient. The outer scores measure its performance on unseen devices and shapes.

From the repository root with Python, NumPy, pandas, SciPy and Matplotlib:

```sh
python -m analysis.surrogate.scripts.experiments.device_response_prior \
  . \
  results/comparisons/architecture-ablation/device-specs.csv \
  results/comparisons/hardware-feedback/cases.csv.gz \
  results/comparisons/device-response-prior
```

- [Source-validation diagnostics](source-validation.csv) give the fitted coefficient, inner profile mean squared errors, and per-GPU donor weights for each outer fit.
- [Paired contrasts](summary.csv) give percentage-point differences in success and percentage changes in latency, with simultaneous bounds.
- [Absolute rates](rates.csv) include all budgets and descriptive family, device and precision breakdowns.
- [Case scores](cases.csv.gz) retain all 85,968 policy, budget and timing-mode rows. The resource rows come from the repository's previously run [hardware-feedback experiment](../hardware-feedback/README.md), joined by device, shape, precision, split, mode and budget. The matched hardware-versus-uniform contrast shares all model components except the donor mixture. The comparison with the resource Gaussian evaluates complete policies with different priors and covariances.
