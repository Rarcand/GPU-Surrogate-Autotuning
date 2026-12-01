# Five-GPU architecture transfer

The current paper compares tuners on held-out GPUs and workload specifications.
The 398 test specifications span 336 distinct sets of tensor dimensions within
families. Attention mask mode and gather index locality also distinguish workloads.
Two gather test cases have the same dimensions as a training case with a different
index pattern. [Largest-workload split](../datasets/splits/split-largest-shapes.json) · [Next-largest-workload split](../datasets/splits/capacity_split_upper_middle.json)

| Question | Matched evidence |
|---|---|
| Does giving each device its own configuration pay on another timing pass? | [Full grids, common configurations and coverage objective](cross-device-opportunity/README.md) |
| Can target resource limits improve the first kernel choice on a held-out GPU and workload? | [Exhaustive and deployable policies on the same cases](architecture-bridge/README.md) and [family resource interactions](family-mechanisms/README.md) |
| How close does a fixed four-trial shortlist come to exhaustive tuning? | [Matched shortlist and exhaustive results](architecture-bridge/README.md#what-four-draws-alone-buy) |
| Do four observed timings help rank kernels the tuner has yet to try? | [Common probes, fifth recommendations and returned kernels](unqueried-preferences/README.md) and [fixed-probe sensitivity](fixed-probe-sensitivity/README.md) |
| Is reusable device calibration worth its extra trials? | [Calibration added to the resource-aware prior](resource-state/README.md) and [donor interpolation](device-response-prior/README.md) |

Table III uses the FP16 graph-replay rows in the [normalization choices by GPU](architecture-bridge/layernorm-directions.csv). Table IV uses the graph-replay comparison of the Gaussian and offset forecasts on pairs separated by over 5% in the [forecast summary](unqueried-preferences/summary.csv).

The [device specifications](architecture-ablation/SOURCES.md), [feature ablation](architecture-ablation/README.md), [hardware-profile comparisons](hardware-feedback/README.md), and [adaptive ridge comparison](hardware-belief/four-trial-geometry-ridge.csv) support the controls in Section IV. The [root Makefile](../../Makefile) reproduces these results.
