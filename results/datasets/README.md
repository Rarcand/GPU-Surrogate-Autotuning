# Five-GPU timing dataset

The [dataset ZIP](gpu-tuning-five-device-current.zip) contains 405,000 rows. Each row gives the individual-launch and graph-replay medians, in milliseconds, for one device, workload, configuration and pass. FP16 covers all five GPU environments. BF16 covers the four newer GPUs.

## Checksum correction for the published ZIP

The paper links to the original archive. Its 420 entries under `coverage.json` → `checkpoint_sha256` contain the SHA-256 values of the raw A100 and RTX A5000 measurement files. To check those entries in the original ZIP, replace each key’s final `.protocol.json` with `.jsonl` and hash that file in the historical checkpoint tree. All 420 hashes were verified. The corrected ZIP uses the measurement filenames directly. Both archives contain byte-identical `candidate_passes.csv` and `hardware.json`. [Original archive at the paper’s commit](https://github.com/Rarcand/GPU-Surrogate-Autotuning/blob/c5b57ce60f26df1650e65c3a36e302183d242a67/results/datasets/gpu-tuning-five-device-current.zip)

| File | SHA-256 |
|---|---|
| Original ZIP | `17c0a298f2bc1a9665310122cac8599fcd730f6cd32db65e1f7d6c935218db9d` |
| Corrected ZIP | `3bde27c93d449e03821c4a4bfe1ef3ac154d74d1012015a0cae34ffb6c827dbd` |
| Timing CSV inside either ZIP | `81e11a727d8e825c57f8c81bdc7ea0dd3e5cb665864af545d1511bf3478444de` |

From this directory, run `unzip -p gpu-tuning-five-device-current.zip candidate_passes.csv | shasum -a 256` to check the measurements used for analysis.

## Collection passes

| GPU environment | Rows per pass | Host and board evidence |
|---|---:|---|
| H100 PCIe | 30,000 | Passes 0 and 1 used the same GPU on `c318-002`. Pass 2 used a different GPU on `c318-001`. Four of the six ordered selection/scoring pairs cross boards. |
| A100 PCIe 40 GB | 30,000 | All three passes ran on `c315-006` in Slurm job `3614578`. The production protocols omit the physical GPU UUID. |
| RTX A5000 | 30,000 | All three passes used the same GPU UUID on `cybertron2`. |
| RTX 3070 under WSL | 30,000 | The legacy export identifies the host as `DESKTOP-0LAALBN` and omits the board UUID. |
| Colab T4 | 15,000 | Pass 0 and passes 1–2 have different VM hostnames. The physical board identities are unknown. |

The A100 stability receipt covers 168 candidates on `c301-003` in job `3614440`, a separate allocation in `gpu-a100-dev`. The full-grid timings used the shared short-warm-up protocol on `c315-006`. [Pilot results](receipts/native-a100-stability-pilot.json) · [Full-grid protocol](receipts/A100-protocol.json)

For each of the 15,000 FP16 workload/configuration pairs per GPU, we divided the slowest of its three CUDA graph replay pass medians by the fastest. The table gives the percentage increase at the median and 90th percentile across pairs.

| GPU environment | Median increase | 90th percentile |
|---|---:|---:|
| H100 PCIe | 1.80% | 3.69% |
| A100 PCIe 40 GB | 1.02% | 51.54% |
| RTX A5000 | 1.27% | 10.40% |
| RTX 3070 under WSL | 1.40% | 31.40% |
| Colab T4 | 6.43% | 46.35% |

The submission includes the per-pass medians used in the paper. Verifying their derivation requires the separate historical collection archives. For A100, H100, RTX A5000 and T4, recomputing the medians of 50 raw samples in each mode reproduced all 630,000 exported values. The remaining 180,000 RTX 3070 values matched the checksum-verified per-pass export. Individual RTX 3070 samples were unavailable in the inspected archives. The pass receipt records hostnames, recorded board UUIDs, job IDs and representative protocol digests. [Pass provenance](receipts/pass-provenance.json) · [RTX 3070 export receipt](receipts/RTX3070-timing-export.json)
