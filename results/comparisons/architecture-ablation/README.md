# What do GPU descriptors add to a transferred prior?

This exploratory CPU replay asks two distinct questions. Does hardware information change which kernel a tuner returns on an unseen GPU? Does it improve the predicted latency of kernels that remain unmeasured? We evaluate all seven families, five GPU environments in FP16, four in BF16, and the two archived shape holdouts. Each timing mode has 3,582 device/precision/shape cases. For each target, we fit the model on training workloads from all other GPUs that support the precision.

## What changes in the model

The reference prior fits the existing family-specific resource and geometry proxies, including tile counts, SM packing, working set relative to L2, and register or shared-memory demand estimates. These last quantities describe a template. They do not measure compiled register counts, spills, cache traffic, or instruction issue. The standalone [resource-feature and state-update comparison](../hardware-belief/README.md) evaluates what those features buy over geometry alone.

We add an offset for each configuration to that reference prior. For each family, precision, execution mode and fold, we center the source model's log-latency residuals within each configuration grid and average over the training shapes on each source device. This leaves one vector of relative errors per source GPU. A ridge fit maps centered, source-standardized log2 device descriptors to those errors, with one coefficient per descriptor and configuration. Its squared-error objective gives each device one vote and uses a penalty equal to the number of source devices. A target outside the source range can require extrapolation. The offset varies by configuration within a family, and is constant across that family's target shapes. The underlying resource model still varies with both shape and configuration.

The **familiar** descriptor set is SM count, total L2 capacity, and nominal off-chip bandwidth. The **all** fit additionally uses native FP32 arithmetic results per SM per clock, the unified L1/texture/shared-memory capacity per SM, and dense FP16 Tensor Core throughput with FP32 accumulation per SM. The tensor term appears only for FP16 GEMM, convolution, and attention, where the Triton template contains a dense dot product. An omitted descriptor is removed from training and inference. For **wrong extra**, we hold the actual target's base resource features and familiar descriptors fixed and substitute each source GPU's extra descriptor block into the same fitted model, averaging the resulting outcomes. This is a diagnostic substitution and can produce a hardware combination that does not exist. The repository records the [five nominal profiles](device-specs.csv) and [vendor sources and assumptions](SOURCES.md).

All arms use the reference model's residual covariance, shared-offset variance, observation noise, expected-improvement rule and final measured-winner rule. Each arm chooses its own trials when evaluating selection. For latency forecasts, all arms observe exactly the same four reference queries and predict the remaining candidates on separate passes.

## Estimates and uncertainty

[Summary CSV](summary.csv) reports treatment minus control for first- and fourth-trial near-best success (percentage points, higher is better), change in held-out candidate MAPE after four common observations (percentage points, lower is better), and percentage change in the geometric mean selected-kernel latency at four trials (lower is better). The latter uses paired log ratios and exponentiates after averaging. Each case averages the six ordered pass pairs. [Case data](cases.csv.gz) preserve the inputs to aggregation.

We average eligible devices within precision, then precisions within shape, then shapes within family and size range, giving each family and range equal weight. Ten thousand paired shape bootstraps keep each shape's hardware, precision, pass and policy measurements together. The overall simultaneous 95% bands use the 95th percentile of the maximum standardized absolute bootstrap deviation across six contrasts, two modes, and four endpoints (48 cells). Bands in the subgroup rows are calibrated separately within that subgroup. Subgroup results are descriptive. None of these intervals samples new architectures or accounts for exploratory design choices made on this benchmark.

| Overall comparison | Effect | Simultaneous 95% interval |
| --- | ---: | ---: |
| All vs. familiar, graph replay, first-choice success | +0.27 pp | −0.36 to +0.89 |
| All vs. familiar, graph replay, four-trial success | −0.23 pp | −0.65 to +0.19 |
| All vs. familiar, individual launch, four-trial success | −0.08 pp | −0.59 to +0.43 |
| Add per-SM scalar throughput to the other terms, graph replay, first-choice success | +0.71 pp | +0.02 to +1.40 |
| Add unified cache/shared capacity to the other terms, individual launch, forecast MAPE | −0.26 pp | −0.29 to −0.24 |
| Add FP16 dot-throughput descriptor to the other terms, graph replay, forecast MAPE (all cases) | −0.23 pp | −0.25 to −0.20 |
| Same dot descriptor, individual launch, first-choice success (all cases) | −0.92 pp | −1.34 to −0.50 |

The scalar first-pick effect varied by device, from about −0.40 points on H100 to +2.80 on A100. Adding the cache/shared capacity term slightly worsened replay forecast error (+0.05 pp) despite improving individual-launch forecasts. The tensor result averages in structurally unchanged cases outside the eligible FP16 dot kernels; among FP16 GEMM, Conv2D and attention alone it reduced replay forecast MAPE by 1.05 percentage points (subgroup simultaneous interval 0.93 to 1.17). Four-trial replay success rose by 1.67 points in this subset, with an interval of −0.36 to +3.70 points. The joint richer model increased individual-launch forecast MAPE by +0.14 pp [0.09, 0.19] versus the familiar fit. A favorable single-column ablation therefore does not imply that adding all the terms improves the tuner. The data do not independently identify a causal cache, SM or tensor execution effect. Capacity and throughput covary with generation, and software and device are coupled.

## Limits of the hardware descriptors

All five devices report 65,536 32-bit registers per SM. That field is constant across the devices. The archive contains template-level estimates of resource demand. The timing runs did not record compiled registers per thread, spills, achieved occupancy or memory traffic for each candidate.

## Reproduce

From the repository root, run

```sh
python -m analysis.surrogate.scripts.experiments.architecture_ablation . results/comparisons/architecture-ablation
```

The reference arm reproduced the earlier resource-model winner success case by case at budgets one and four. A parity check of the batched expected-improvement calculation against the original scalar implementation also selected identical candidates on 21 synthetic profiles with 8, 24 or 48 candidates.
