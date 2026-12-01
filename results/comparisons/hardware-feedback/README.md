# Does timing feedback still help a tuner that knows its target GPU?

The crossed experiment holds the trained resource-feature model and the source residual covariance fixed. One switch controls which GPU specifications the tuner sees when it sets its initial per-candidate mean. The other controls whether each measured latency can affect the next trial. Measurements from the target are available to every arm when it returns its fastest measured configuration. These are offline replays of the same five-device archive.

| Profile rule | Information used before the first target timing |
| --- | --- |
| Target | Evaluate the fitted mean on the target workload, candidate and target resource descriptors. These include SM count, L2 capacity and SM resource limits. |
| Source average | Evaluate the same fitted mean at the **same target shape and candidate** using each eligible source GPU's descriptors. Average those predicted log latencies with equal weight. No target descriptors select or weight a source. |
| Nearest source | Evaluate at the target shape using a source GPU's descriptors. Choose the source by mean squared distance in log2 SM count, L2 capacity, and peak memory bandwidth. All three coordinates get equal weight. Average predictions across exact distance ties. |

Both target and source-average profiles are tested with either a fixed expected-improvement order or the measured-latency update. The nearest-source policy uses the same adaptive update and provides an additional test of donor selection. For a fixed order the tuner conditions on the prior mean of each trial and uses that mean to calculate expected improvement. The adaptive rule conditions on observed log latency. Every search uses the same candidate grids, observation noise, source covariance, offset prior variance, acquisition code, and tie breaking. No hyperparameters were selected by comparing target results.

Each fit holds out one GPU and either the largest or next-largest shapes, then trains only on source training shapes. Source training uses the medians of the three archived passes. All eligible GPUs serve as targets in turn, including A100. Each FP16 fit uses four source GPUs, and each BF16 fit uses three.

There are 3,582 device/shape/precision cases per execution mode, seven families, five devices in FP16, and four in BF16. At each of 1, 2, 4 or 8 distinct queries, the tuner returns the fastest trial on the selection pass. Its latency on a separate pass gives both near-best success (within 5% of the fastest available there) and the latency ratio to that pass's optimum. Each cell averages the six ordered selection/scoring pass pairs. Shapes retain the same weight regardless of candidate count. Mean outcomes weight devices equally within precision, precisions equally within shape, and the 14 family/shape-range strata equally.

[Policy rates](rates.csv) report absolute success and geometric mean latency ratios. [Paired contrasts](summary.csv) report percentage-point differences in success and percentage changes in geometric mean selected latency. The interaction is the feedback gain for the target profile minus the feedback gain for the source-average profile, or a ratio of ratios for latency. A negative latency change favors the first policy in a contrast. Simultaneous 95% bands use the maximum standardized absolute deviation over the six specified contrasts, four budgets, two endpoints and two modes (96 entries, including structural zeros at one trial). The 10,000 bootstrap draws resample paired shapes within family and size range with the fitted models fixed. Groups outside the overall table have separately calibrated intervals. These intervals quantify variation across the sampled workloads, conditional on the recorded GPU environments and timing passes. Two physical H100 boards contributed timings. [Collection pass provenance](../../datasets/README.md#collection-passes)

Run `make hardware-feedback` from the repository root, or invoke the experiment directly.

```sh
python -m analysis.surrogate.scripts.experiments.hardware_feedback . results/comparisons/architecture-ablation/device-specs.csv results/comparisons/hardware-feedback
```

## Results

The target and source-average profiles gave graph-replay first-choice success of 68.26% and 67.60%. The paired difference of +0.66 points had a simultaneous interval of −0.95 to +2.28. For individual launch, the same comparison favored the source average by 4.28 points [2.20, 6.36]. Averaging the *predictions* of all eligible profiles is a stronger deployable reference than the previous diagnostic that averages the *outcomes* of picks made separately using each wrong profile. The two controls answer different questions.

With four graph-replay trials, feedback improved the target-profile policy by 1.69 points [0.52, 2.85] and the source-average policy by 0.16 [−0.75, 1.07]. The paired interaction was +1.52 [0.32, 2.73]. The target profile had the lower fixed-order success and the higher adaptive success. The head-to-head difference between the adaptive policies was +0.75 [−0.60, 2.11]. Relative to its own fixed order, the target-profile adaptive policy reduced selected latency by 0.28% [0.11, 0.45]. The continuous interaction was −0.20% [−0.40, +0.01]. Choosing the nearest donor instead of averaging source predictions changed four-trial adaptive success by +0.45 points [−0.95, 1.85] for replay and −2.75 [−4.16, −1.33] for individual launch.

The four-trial replay success interaction was positive on each of the five GPUs as a point estimate, with device-level intervals spanning zero on four of them. In the common FP16 data it was +1.72 points [0.16, 3.28]. It was +11.03 points for GEMM and −0.25 [−0.76, 0.25] after excluding both GEMM and Conv2D. At two and eight replay trials, the interaction estimates were +0.01 and +0.42 points, with intervals spanning zero. The four-trial individual-launch interaction was +0.29 [−0.41, 0.98]. These findings support a budget-, family- and mode-specific feedback effect.

Across both execution modes, the adaptive target-profile arm reproduced the existing resource-aware replay's one- and four-trial success on every individual case. The fixed and adaptive forms of each profile also returned identical one-trial outcomes as required by their design.

[The four-trial deployment comparison](deployment-four.csv) evaluates these policies directly, with a separately calibrated simultaneous band across its two modes and two endpoints. Under replay the target-adaptive policy gained 0.92 success points [−0.16, 1.99] and changed selected-kernel latency by −0.11% [−0.30, +0.07]. Under individual launch the changes were −1.30 success points [−2.43, −0.17] and +0.24% latency [−0.33, +0.82]. The comparison changes both factors at once and is post hoc.
