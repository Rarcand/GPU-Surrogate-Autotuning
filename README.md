# Transferring GPU Kernel Configurations with Few Shot Measurements

We study how many configurations an autotuner needs to try when a kernel moves to a new GPU. The dataset covers seven Triton kernel families on five GPUs, with separate timing passes for selecting and scoring configurations.

On held-out FP16 workloads under CUDA graph replay, timing four configurations chosen in advance yielded kernels 0.67% slower in geometric mean than exhaustive local tuning. After four common trials, the Gaussian surrogate recommended a near-best fifth candidate more often than nearest-source matching. Both methods retained near-best kernels at similar rates. [Read the paper](paper/main.pdf) or [inspect the comparisons](results/comparisons/README.md).

| Task | Start here |
|---|---|
| Measure GPU workloads | [GPU entry points, qualification and checkpoints](collection/README.md) |
| Inspect the timing protocol | [One shared production worker](collection/shared/timing_validation.py) and [Triton kernels](collection/shared/kernels/) |
| Inspect surrogate code | [Analysis scripts](analysis/surrogate/scripts/) |
| Review the data | [405,000 timing rows](results/datasets/gpu-tuning-five-device-current.zip), [comparison tables by workload, GPU, budget, and precision](results/comparisons/README.md) |
| Edit the paper | [LaTeX source](paper/main.tex). Run `make -C paper` to build the PDF or `make -C paper overleaf` to rebuild the [Overleaf source ZIP](artifacts/overleaf.zip). |

## Reproduce the paper

From the project root in the checkout or extracted submission ZIP, use Python 3.11 and Make to replay the saved GPU measurements on a CPU.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make tables PYTHON=.venv/bin/python
```

`make tables` prints the shortlist comparison (Table II), the normalization example, and the fifth-trial results (Table V). It also reports the spread across FP16 replay passes and compares the fixed shortlist with exhaustive selection when A100 is omitted from scoring.

Run `.venv/bin/python -m unittest discover -s tests` to check the analysis and collection code. Run `make reproduce PYTHON=.venv/bin/python` to refit the models, rerun the controls and regenerate the figure and comparison tables. To rebuild the manuscript, run `make -C paper` with pdfLaTeX, BibTeX and the IEEEtran class installed.

[Holdout assignments](results/datasets/splits/) · [Measurement receipts](results/datasets/receipts/) · [Hardware specification sources](results/comparisons/architecture-ablation/SOURCES.md)

## Package the submission

Run `make -C paper` after editing the manuscript. Then run `make submission-artifact` to rebuild the [reviewer artifact](artifacts/submission-artifact.zip) from the current working files. It includes the replay code, measurements, collection scripts, tests, saved comparisons, and manuscript source and PDF. The [file manifest](tools/submission-files.txt) lists the inputs. Extract the ZIP into an empty directory and follow the replay instructions above.

The public dataset at commit `c5b57ce` contains the same measured pass medians as this submission. The bundled dataset updates the coverage metadata. [Public dataset](https://github.com/Rarcand/GPU-Surrogate-Autotuning/blob/c5b57ce60f26df1650e65c3a36e302183d242a67/results/datasets/gpu-tuning-five-device-current.zip) · [Dataset provenance](results/datasets/README.md)
