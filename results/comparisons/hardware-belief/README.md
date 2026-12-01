# Hardware information before and after a target measurement

This exploratory replay evaluates a hardware-aware Gaussian surrogate on the existing five-device, three-pass archive. A search succeeds when its returned configuration runs within 5% of the best on a different pass. The primary adaptation comparison uses four queries, the same hardware-aware mean and first query, and either shared or device-conditioned correlations. Separate comparisons measure first-choice success, four-query selection against adaptive geometry ridge, and prediction error for the unqueried configurations.

## Protocol

Each fold holds out one GPU and one of the two archived shape ranges. We refit by kernel family, precision, timing mode, and fold using only training shapes on the other eligible devices. All five devices contribute to FP16 and all except T4 contribute to BF16. Source labels are the three-pass median. As in the paper’s other transfer experiments, A100 contributes source timings when another device is held out.

Geometry ridge regression uses standardized log-transformed static features and a penalty of 30. Hardware-aware regression adds the existing family-specific resource proxies. The Gaussian surrogate uses a shared log-latency offset and expected improvement. To condition its update on the device, we estimate residual covariances per source device and weight them by 1/(1 + mean squared log2 hardware distance). The four dimensions are SM count, L2 size, maximum threads per SM, and shared-memory capacity per SM. The diagonal shrinkage, marginal variances, observation noise, prior mean, and acquisition rule match the shared-correlation control. We fixed the weighting rule without a target-data parameter search. The ridge comparator updates log-latency differences relative to its first observation.

The replay aligns candidate IDs across devices, shapes, and passes by their sorted configuration fields. Both first-choice models have a unique minimum on every test case under both timing modes, including when scores within 1e−12 are counted as ties. Each of the three passes supplies selection measurements in turn. The other two supply held-out scores. For forecast MAPE all models receive the same four queries chosen by the geometry-only Gaussian policy on the selection pass. Only the remaining candidates contribute error. Macro summaries first average the six ordered pass pairs, then weight eligible GPUs within precision, precisions within shape, and shapes within family and size range. Pointwise paired 95% intervals use 10,000 bootstrap samples of shapes within family and size range. They condition on these GPUs, passes, and fitted models. Prior exploration of the benchmark and multiplicity across comparisons are outside the intervals. Device and family breakdowns are descriptive.

After inspecting the family results we added a diagnostic for device identity. It keeps the hardware-aware regression fixed and predicts its first candidate using each other eligible device's resource descriptors in turn. We score those candidates on the true target and average equally over the alternative descriptors. This separates the benefit of supplying the correct descriptors from simply adding engineered features to a linear regression.

The recorded resource fields have limited variation. All five devices report 65,536 registers per SM and 32 threads per warp. For T4, the shared-memory input is the 64 KiB architectural maximum because the archive omits this field. Device and software environment vary together. The RTX 3070 ran under WSL, the T4 used an older Torch/Triton stack, and the H100 timings came from two physical boards. The descriptor substitution measures the value of the recorded profile as a whole. The experiment cannot estimate the independent causal effect of an individual specification.

## Reproduction

From the repository root, run the following with Python, NumPy, and pandas.

```sh
python -m analysis.surrogate.scripts.experiments.hardware_belief_replay . results/comparisons/hardware-belief
```

The input archive contains 405,000 timing records. The case file has four models for each of 3,582 held-out device/precision/shape cases per timing mode. The summary gives paired treatment-minus-control differences in percentage points. Positive success differences and negative MAPE differences favor the treatment.

## Findings

At the first graph-replay query, hardware-relative features raised success from 57.52% to 68.26%, a gain of 10.74 percentage points [8.55, 12.93]. The largest family gains were Conv2D (+60.54 points) and residual layer normalization (+14.67). GEMM declined by 3.03 points. Substituting the correct descriptors for other devices' descriptors in the already fitted model gained 1.22 points [0.51, 1.95]. On individual launches, adding resource features reduced first-choice success by 1.56 points [−2.75, −0.37]. The correct-descriptor difference was −0.63 points [−1.54, 0.28].

At four queries the hardware-aware mean with its shared residual covariance gained 0.57 points over the geometry model under graph replay [−0.37, 1.51]. Switching to hardware-conditioned correlations with identical initial predictions changed success by −0.07 points [−0.37, 0.22] under graph replay and +0.08 [−0.18, 0.33] under individual launches. On identical observations the conditioned correlations reduced MAPE by 0.04 and 0.34 percentage points, respectively. Against refitted geometry ridge, the full model gained 0.51 success points [−0.52, 1.50] under graph replay and lost 1.60 [−2.44, −0.75] under individual launches. On these devices, the resource features improved the first graph-replay choice. By four queries, the correlation weighting yielded little change in selection success under either timing mode.
