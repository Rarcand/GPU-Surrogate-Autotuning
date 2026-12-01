# Device specifications for the architecture ablation

The `device` keys match `hardware.json` in the [five-device archive](../../datasets/gpu-tuning-five-device-current.zip). The CSV records nominal board and architecture limits. The archive provides the active SM count for converting a whole-board rate to a per-SM rate.

## Board bandwidth and Tensor Core throughput

`bandwidth_gbs` is peak off-chip GPU memory bandwidth in decimal GB/s. `dense_fp16_fp32_tflops` is peak whole-board throughput for dense FP16 matrix multiplication with FP32 accumulation, in trillions of floating-point operations per second. A multiply-add counts as two operations. Use the throughput descriptor for FP16 dot kernels. Inferring which instructions a particular compiled kernel executed requires additional evidence.

| Archive key | Board and source of the two rates |
|---|---|
| `T4` | Tesla T4. Table 5 lists 320 GB/s and 65 TFLOP/s for FP16 inputs with FP32 accumulation. Turing lacks native BF16 matrix multiplication, and the T4 collection excludes BF16. [NVIDIA Turing architecture whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf) · [Collection filter](../../../collection/t4/collect.py) |
| `A100` | A100 PCIe 40 GB. The PCIe 40 GB column gives 1,555 GB/s and 312 dense TFLOP/s. The corresponding sparse rate is 624. NVIDIA also lists 312 dense TFLOP/s for BF16. [A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) |
| `H100` | H100 PCIe 80 GB. The board brief gives 2,000 GB/s. The Hopper whitepaper's PCIe column gives 756 dense and 1,513 sparse TFLOP/s for FP16 with FP32 accumulation, with the same rates for BF16. [H100 PCIe board brief, Table 2](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf) · [Hopper architecture whitepaper](https://resources.nvidia.com/en-us-hopper-architecture) |
| `RTXA5000` | Desktop RTX A5000, 24 GB. NVIDIA lists 768 GB/s and 222.2 effective Tensor TFLOP/s. Footnotes 3 and 4 specify FP16 multiplication with FP16 or FP32 accumulation and Ampere structured sparsity. Dividing the sparse peak by two gives the **derived** dense rate of 111.1 TFLOP/s. These footnotes specify FP16 inputs only, so this table makes no BF16 rate assignment for the A5000. [Professional Graphics Solutions line card, Desktop GPUs and footnotes 3–4](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/design-visualization/quadro-product-literature/quadro-ampere-linecard-us-nvidia-web.pdf) · [NVIDIA on the 2× sparse rate](https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/) |
| `RTX3070-WSL` | Desktop GeForce RTX 3070. Table 10 gives 448 GB/s and 40.6 dense TFLOP/s with FP32 accumulation for both FP16 and BF16 inputs. FP16 input with FP16 accumulation reaches a separate 81.3 dense TFLOP/s. [NVIDIA Ampere GA102 whitepaper, Table 10](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf) |

## Per-SM architecture descriptors

`fp32_results_per_sm_cycle` counts scalar results for native FP32 add, multiply or FMA per SM per clock. Compute capabilities 7.5 and 8.0 produce 64 results per cycle. Capabilities 8.6 and 9.0 produce 128. Each FMA result represents two FLOPs. [CUDA C++ Best Practices Guide, Table 5](https://docs.nvidia.com/cuda/archive/13.0.3/pdf/CUDA_C_Best_Practices_Guide.pdf)

`unified_pool_kib` is the combined per-SM L1 and shared-memory capacity in KiB. It is 96 on Turing, 192 on Ampere 8.0, 128 on Ampere 8.6 and 256 on Hopper 9.0. The shared-memory carveout affects the capacity available for caching. [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) · [Ampere tuning guide](https://docs.nvidia.com/cuda/pdf/NVIDIA_Ampere_Tuning_Guide.pdf) · [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)
