# Which workload choices depend on the target GPU?

We asked two questions about the six non-GEMM kernels. How much does changing one launch setting alter measured latency, with the rest of the configuration held fixed? When the surrogate chooses a configuration on an unseen device, does supplying that device's profile improve the kernel it returns? The first question describes the kernel response. The second tests whether the tuner can use the information.

## Measured changes in the kernels

The settings below were chosen from the kernel definitions and the pairs present in the archived grid before computing the response estimates. A matched pair has the same workload, device, precision, pass, timing mode and values of every other configuration field. In the two row reductions, the block multiplier changes the padded width while the number of useful columns stays fixed. The gather grid is incomplete, so only the seven matching pairs contribute to its estimate. Each row below is a percentage change in the geometric mean latency for the larger setting, across the five FP16 devices under CUDA graph replay. Negative values mean the larger setting ran faster.

| Family | Setting changed | Held-out shapes | Matched pairs per shape and device | Change in latency (simultaneous 95% interval) |
| --- | --- | ---: | ---: | ---: |
| Attention | Key/value positions per loop iteration, 32 → 64 | 100 | 4 | −22.49% [−24.69, −20.23] |
| Conv2D | Input reduction elements per dot-product tile, 16 → 32 | 42 | 12 | −27.26% [−31.01, −23.30] |
| Gather | Embedding columns per tile, 32 → 64 | 40 | 7 | −28.01% [−30.81, −25.09] |
| Residual layer normalization | Rows per program, 1 → 2 | 74 | 2 | −6.03% [−10.59, −1.23] |
| Cross-entropy | Padded reduction width multiplier, 1 → 2 | 56 | 6 | +5.11% [+3.44, +6.80] |
| Softmax | Padded reduction width multiplier, 1 → 2 | 56 | 6 | +2.14% [+1.11, +3.17] |

For attention, the wider tile reduced replay latency by 29.1% on H100 and 16.5% on T4. The H100/T4 ratio of those two latency ratios was 0.849 [0.828, 0.870]. In gather the wider tile helped more on T4 than H100 (33.6% and 25.4% lower latency respectively). Both profiles' first-choice models made the same choice within every matched FP16 attention tile-width pair and gather column-width pair under replay, as confirmed by the pairwise selection audit. An architecture can thus alter the magnitude of a gain without requiring a different decision. Board, compiler, drivers and host environment travel together in this comparison. Hardware counters, compiled register use, actual occupancy and achieved bandwidth were unobserved.

[Attention, Conv2D, gather and residual normalization kernels](../../../collection/shared/kernels/extra_triton_kernels.py) · [Row reduction kernels](../../../collection/shared/kernels/benchmark_reductions.py) · [Triton fused-softmax example](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)

## Where the hardware-aware surrogate helped

The target policy uses the held-out board's resource proxy values. The source-average policy evaluates the same fitted model on exactly the same shape and candidates with each eligible source GPU's resource values, then averages its predicted log latencies. Both run expected improvement and return the fastest measured candidate. We score that candidate against the exhaustive best on a separate pass. Success means latency within 5% of that best. At one trial the policies act before observing any target timing.

| Family and precision, graph replay | First-pick success, average → target | Paired gain (percentage points) | Change in first pick's latency | Four-trial success difference |
| --- | ---: | ---: | ---: | ---: |
| Residual layer normalization, FP16 | 67.57% → 77.84% | +10.27 [2.21, 18.33] | −1.52% [−2.64, −0.39] | −0.18 [−2.13, 1.77] |
| Residual layer normalization, BF16 | 72.18% → 84.01% | +11.82 [2.65, 21.00] | −1.57% [−2.72, −0.40] | +1.01 [−1.11, 3.13] |
| Attention, FP16 | 45.87% → 52.13% | +6.27 [1.05, 11.48] | −1.20% [−2.37, −0.005] | +0.57 [−1.18, 2.31] |
| Attention, BF16 | 56.75% → 57.83% | +1.08 [−5.13, 7.29] | −0.13% [−1.31, 1.06] | +0.58 [−0.87, 2.04] |

Residual layer normalization showed its largest first-choice gains on A100 and H100. FP16 success differences on A100, H100, A5000, RTX 3070 and T4 were +21.2, +29.7, +7.7, −1.8, and −5.4 points. All four-trial graph intervals for target-profile versus source-average selection included zero across all six families and both precisions, for both success rate and selected latency. Individual launches produced different results. For example, target-profile FP16 attention lost 2.77 success points at four individual-launch trials [−5.36, −0.17].

A descriptive follow-up traces which model inputs changed the first pick for attention and residual normalization. The linear prior permits restoring the target values of just one group of inputs while keeping the remaining inputs at their source means in the fitted feature space. The **block-packing** group consists of blocks per SM, wave fill, estimated thread-limited wave count and fill, and the fraction of the SM thread limit assigned to one block. The **cache** group consists of estimated working set and panel size relative to L2 capacity. This substitution describes the decision of the fitted model. Transfers across devices cannot identify why a particular silicon component made the selected kernel run faster.

* Residual normalization, FP16 replay: 138 of 370 first picks changed when the complete target profile was supplied. Every change altered rows per program and retained the warp count. Restoring only the packing inputs reproduced 136 of those 138 choices. It also changed other picks on which the complete profiles agreed. In BF16, packing reproduced 124 of 125 changed choices.
* Attention, FP16 replay: the two profiles differed on 65 of 500 first picks. All 65 changes altered the query tile height, and packing alone reproduced all 65. Neither key/value tile width nor warp count changed in these decisions. The width contrast in the first table and the height change in the actual tuner answer different questions.

## Uncertainty and reproduction

We use the existing two shape holdouts, separately hold out each target device, fit each surrogate only on source training shapes, and analyze FP16 on five boards and BF16 on the four supporting boards. The three timing passes, candidates and devices attached to a shape stay together. Matched log-latency ratios average equally over passes and available configuration pairs. Within a precision the overall result weights devices equally and gives the two shape ranges equal weight. Pairwise GPU interactions compare the same shapes on both GPUs. Binary selection latency compares the speed of the setting each profile prefers within a matched pair. Full-grid tuning outcomes use all the candidates and the six ordered selection/scoring pass pairs. The [case file](cases.csv.gz) contains the matched responses and binary-selection errors; the archived [policy cases](../hardware-feedback/cases.csv.gz) supply the full-grid choices' scored outcomes.

For each family and precision we used 20,000 paired shape bootstrap draws stratified by shape range. Simultaneous bands use the maximum standardized absolute deviation across modes, device and device-pair estimates, the binary decision, and both full-grid endpoints at budgets 1, 2, 4 and 8. We apply a Bonferroni correction over the twelve family/precision groups. [All estimates](summary.csv) include negative and inconclusive results. Intervals condition on fixed fitted models and observed device environments. The subsequent [choice trace](profile-trace.csv.gz) and its [per-device summary](profile-summary.csv) are descriptive. These are retrospective analyses of a previously explored benchmark. FP16 and BF16 share shapes and four GPUs.

Run `make family-mechanisms` from the repository root. To reuse the existing hardware-feedback results, run

```sh
python -m analysis.surrogate.scripts.experiments.family_mechanisms . results/comparisons/hardware-feedback/cases.csv.gz results/comparisons/family-mechanisms
```
