# Exhaustive and hardware-guided decisions on the same held-out shapes

The paired comparison covers the same 398 held-out workload specifications in FP16 and BF16. Each precision uses its full eligible panel, five GPUs in FP16 and four in BF16. Both exhaustive selection and surrogate deployment use the same target GPU, shape, candidate grid, timing protocol and scoring passes within precision.

| Timing | Precision | Exhaustive local minus shared | First query, target minus average profile | Four queries, target minus average profile |
|---|---|---:|---:|---:|
| Graph | FP16 | +12.99 pp, −1.79% | −0.09 pp, +0.46% | +0.09 pp, +0.17% |
| Graph | BF16 | +11.52 pp, −1.64% | +1.42 pp, −0.11% | +1.42 pp, −0.23% |
| Individual | FP16 | +4.99 pp, −0.49% | −4.91 pp, +1.97% | −1.19 pp, +0.28% |
| Individual | BF16 | +5.31 pp, −0.62% | −3.65 pp, +0.25% | −0.84 pp, +0.60% |

Each cell gives the change in 5%-near-best success in percentage points, followed by the percent change in geometric mean selected latency. A negative latency change indicates a faster returned candidate.

On graph replay, exhaustive local selection improved near-best success in GEMM, Conv2D, attention, residual layer normalization and gather in both precisions, using 95% bands adjusted across the seven families for each precision. Softmax and cross-entropy intervals crossed zero. When hardware information guided the first FP16 graph choice, the seven-family bands showed higher success for attention and residual layer normalization and lower success for GEMM and gather. On FP16 graph workloads the omnibus band covering every contrast includes zero for the exhaustive gather effect. T4 contributes solely to FP16, so between-precision differences include a change in device panel.

## Choices and scoring

For the exhaustive comparison, each GPU either chooses its fastest configuration on one pass or uses the single configuration minimizing the mean log relative latency across the eligible GPUs on that pass, including the target. Both choices access complete grids on the exact test shape. The paper’s Gaussian policies instead learn from the other GPUs on the designated training shapes. The target-profile policy evaluates the learned candidate scores using the held-out GPU’s resource features. The source-average policy uses the average of those scores evaluated with each source GPU’s features. At budget one each policy chooses its minimum predicted cost. At budget four both follow the same Gaussian-update and expected-improvement rules and return the fastest candidate they measured. The full-grid comparison quantifies repeatable specialization under exhaustive measurement. The policy comparison quantifies the effect of supplying target-specific resource features in this deployed model.

Each of the three passes supplies selection measurements in turn, and each of the other two supplies a score. All six ordered pairs contribute to each device/shape estimate. We use the archived raw workload IDs to map exhaustive choices to the replay shape keys and verify that the two archived held-out ranges are disjoint. We require an exact match across device, family, precision, mode, shape and split for every compared policy. The resulting 3,582 device/precision/shape cases have two modes and three comparisons. The 96 one- and four-query effects also reported independently in the six-family mechanism table match to numerical precision.

## Intervals and outputs

The paired bootstrap resamples shapes within the 14 family/range strata. Every draw carries each shape’s outcomes across devices, passes, modes, precisions, model variants and budgets together. Shapes have equal weight within each range, both ranges have equal weight within each family, and all seven families have equal weight in the aggregate. There are 20,000 draws. Intervals condition on the archived hardware/software environments, fits and passes.

- [Summary](summary.csv) gives all 192 family and overall contrasts with shape counts. Columns prefixed `point95` are pointwise percentile intervals. Columns prefixed `family7` use the bootstrap maximum standardized absolute deviation across seven families for one precision, mode, metric and comparison. They apply only to family rows. Columns prefixed `global95` cover all 192 rows jointly, including the aggregate. Latency bounds are transformed from the paired log-latency scale.
- [Paired cases](paired-cases.csv.gz) contains per-device and shape success differences as fractions and latency effects as log ratios for all three comparisons.
- [Figure](../../../paper/architecture_bridge.pdf) shows FP16 graph success. Whiskers use seven-family bands calculated separately for each panel.

From the repository root, run the following with the timing dataset in `results/datasets/` and the cross-device opportunity and hardware-feedback case files under `results/comparisons/`. The root flag resolves all input and output paths.

```sh
python -m analysis.surrogate.scripts.reporting.architecture_bridge --root .
```


[Absolute outcomes](absolute-rates.csv) compares shared and local exhaustive choices with all four profile and search-order combinations on the same cases. [Paired deployment differences](deployment-vs-exhaustive.csv) gives latency and success differences with simultaneous intervals. The fixed source-average four-trial list ran 0.67% slower than exhaustive local selection on held-out FP16 replay shapes, with interval 0.18–1.16%. [Rows per normalization program](layernorm-directions.csv) documents the direction of the target-profile decisions on each GPU. To recreate this last table, run `python -m analysis.surrogate.scripts.reporting.layernorm_choices results/comparisons` after the family-mechanism replay.

## What four draws alone buy

[Uniform random control](random-four.csv) gives the exact expectation for four distinct candidates drawn without replacement. The probability that a candidate wins on the selection pass includes selection-time ties resolved by draw order. We then score that candidate on each other pass. The script checks all 7,164 case IDs against the matched comparison before applying its family and size-range weights. In FP16 graph replay, four random trials reached 59.17% near-best success, compared with 86.42% for the source-average fixed order. In BF16 the corresponding values were 61.09% and 89.13%. Run `python -m analysis.surrogate.scripts.reporting.matched_random_four . results/comparisons` from the repository root. The assignments are in `results/datasets/`, under `splits/split-largest-shapes.json` and `splits/capacity_split_upper_middle.json`.

## Four trials from a source-trained portfolio

For each held-out GPU, size split, family, precision and timing mode, we train one ordered portfolio of four configurations and use it for every test shape in that fold. Each source GPU and training shape contributes one grid of three-pass median timings. At each step the coverage portfolio adds the configuration giving the largest number of source grids with a member within 5% of the grid minimum. Ties favor lower mean best-member log slowdown and then the lower candidate index. The latency sensitivity directly minimizes mean best-member log slowdown at each step. Candidate indices follow the sorted canonical configuration keys used by the Table II replay. Both portfolios and the shape-specific source-average fixed list retain the first selection-pass minimum in trial order and score that choice on each other pass.

On graph replay the coverage portfolios reach 81.15% near-best success in FP16 and 82.19% in BF16. The latency objective yields 81.94% and 83.81%. The shape-specific fixed list reaches 86.42% and 89.13%. Against the coverage portfolio, its selected kernels run 0.87% faster in FP16 and 1.03% faster in BF16 in geometric mean. Gather has the largest gain in near-best rate for both precisions.

- [Rates](matched-portfolio-rates.csv) gives near-best percentages and geometric mean selected-to-best latency ratios for all seven families and their equal-weight aggregate, separately for each precision and mode.
- [Effects](matched-portfolio-effects.csv) reports fixed-list success minus portfolio success in percentage points, and percent change in geometric mean selected latency from portfolio to fixed list. The 20,000 shape bootstrap draws use the same 14 family/range strata as the other paired comparisons. The `global95` columns cover all 128 contrasts simultaneously, including both portfolio objectives, both metrics and both modes.
- [Portfolio orders](matched-portfolio-orders.csv) records the four candidate keys in trial order for each training fold and objective.

The following command reads the timing grids, split assignments and frozen Table II case outcomes from the repository. It reconstructs the fixed list and checks both scores against the archived `average_fixed` results for all 7,164 device/shape/precision/mode cases before writing any outputs.

```sh
python -m analysis.surrogate.scripts.reporting.matched_portfolio_four . results/comparisons/architecture-bridge
```

The timing CSV used for these comparisons has SHA-256 `81e11a727d8e825c57f8c81bdc7ea0dd3e5cb665864af545d1511bf3478444de` in both archive versions. [Archive checksums and provenance correction](../../datasets/README.md)

The [eight-nearest-shape sensitivity](matched-portfolio-nearest-eight.csv) builds a fresh coverage portfolio for each test shape using the eight closest training shapes on every eligible source GPU. We kept the archived neighbor count and distance rule. The distance is Euclidean in log(1 + dimension), scaled by each dimension’s training standard deviation (unit scale if below 0.1), with two units added for a locality mismatch. Under graph replay this portfolio reaches 82.14% success and a 1.0343 latency ratio in FP16, and 85.37% and 1.0283 in BF16. Relative to this portfolio, the source-average fixed list cuts geometric mean latency by 0.79% in FP16 (0.30–1.28%) and 0.62% in BF16 (0.10–1.14%). The file gives absolute portfolio outcomes and paired fixed-list effects. Its simultaneous intervals cover the 64 family/aggregate, precision, mode and metric combinations in this sensitivity. The same command above reproduces it.

The [same-model test](shape-blind-four.md) holds the regression, covariance and acquisition rule fixed while changing whether the surrogate receives the test shape. The [exact gather portfolios](exact-gather-four.md) enumerate every four-entry set on the source training grids. Run `make matched` to rebuild the Table II inputs and `make tables` to print the nine rows.

The [four-lowest-predictions control](lowest-four.csv) compares choosing the four lowest source-average ridge predictions for the new shape with sequential planning by expected improvement from the same ridge predictions. Run `make matched` from the repository root to refit the two policies and score them on all six ordered pass pairs. The `average_fixed` and `lowest_four` columns give absolute results, and `effect` gives the success difference in percentage points or the relative change in geometric mean latency, taking the four lowest as the reference.

In the same directory, `make geometry-ridge` rebuilds the adaptive four-trial comparison from the saved case outcomes. The `make manuscript-examples` target prints the pass-by-pass 128 × 1,024 row-grouping example and the fifth-choice and retained success rates for Table V. Run `make forecasts` to recompute Table V from the timing data.
