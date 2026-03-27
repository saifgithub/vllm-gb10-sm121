# vLLM on NVIDIA GB10 (SM12.1) — Native FP8 + NVFP4 Patches

Patches and build system to run [vLLM v0.17.1](https://github.com/vllm-project/vllm) with **native SM12.1 CUTLASS kernels** on the NVIDIA DGX Spark GB10 (compute capability 12.1).

Without these patches, vLLM either crashes during model warmup or silently falls back to cuBLAS, leaving native Blackwell FP8 and NVFP4 performance on the table.

## What this fixes

### The root cause (FP8 crash)

vLLM's CUTLASS FP8 kernel wrappers use a guard struct `enable_sm120_only` defined in `csrc/cutlass_extensions/common.hpp`:

```cpp
struct enable_sm120_only : Kernel {
  CUTLASS_DEVICE void operator()(Args&&... args) {
  #if __CUDA_ARCH__ == 1200
    Kernel::operator()(std::forward<Args>(args)...);
  #else
    printf("This kernel only supports sm120.\n");
    asm("trap;");   // <-- fires on SM12.1
  #endif
  }
};
```

When SM12.1 (`12.1f`) is added to `SCALED_MM_ARCHS` (required for FP4), nvcc compiles sm_121f cubins with `__CUDA_ARCH__ = 1210`. The `asm("trap")` fires on every FP8 GEMM call → `cudaErrorLaunchFailure` during Torch Inductor warmup.

The fix (`patch_enable_sm120_family.py`) replaces `enable_sm120_only` with `enable_sm120_family` in two files:
- `csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh`
- `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm120_fp8_dispatch.cuh`

`enable_sm120_family` already exists in `common.hpp` with the correct guard:
```cpp
#if __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300  // SM12.0 and SM12.1
```

### Full patch stack

| Step | Script | What it fixes |
|------|--------|---------------|
| 1 | `integrate_gb10_sm121.sh` | Injects SM12.1 CUDA kernel sources into vLLM's csrc tree |
| 2 | `fix_cmake_sm120_archs_v113_corrected.sh` | Adds `12.1f` to `SCALED_MM_ARCHS` — enables sm_121f cubins for FP8 |
| 2b | `fix_cmake_fp4_archs_sm121.sh` | Adds `12.1a` to FP4 archs — enables sm_121a cubins for NVFP4 |
| 3 | `fix_capability_121_v112.py` | Routes SM12.1 capability to SM12.0 codepath in `scaled_mm_entry.cu` |
| 4 | `fix_dispatcher_flag_v115.sh` | Sets `ENABLE_SCALED_MM_SM120=1` build flag |
| 5 | `fix_dispatcher_v2.sh` | Fixes dispatcher routing in `scaled_mm_entry.cu` |
| 6 | `patch_nvfp4_utils_sw_e2m1.py` | Software E2M1 conversion (missing PTX instruction on SM12.1) |
| 7 | `fix_flashinfer_e2m1_sm121.py` | FlashInfer JIT patch for SM12.1 attention |
| 8 | `fix_flashinfer_nvfp4_moe_backend.py` | FlashInfer MoE backend fix for NVFP4 models |
| **9** | **`patch_enable_sm120_family.py`** | **THE key fix — `enable_sm120_only` → `enable_sm120_family`** |

Steps 1–8 are sourced from [Avarok's dgx-vllm repo](https://github.com/Avarok-Cybersecurity/dgx-vllm). Step 9 is our original contribution.

## Hardware

- **GPU**: NVIDIA GB10 (DGX Spark)
- **Compute capability**: SM12.1
- **Memory**: 128 GB LPDDR5X (unified CPU+GPU)

## Verified results

Tested with [Nemotron-3-Super-120B-A12B-NVFP4](https://huggingface.co/nvidia/Nemotron-3-Super-120B-A12B-NVFP4):

```
Selected CutlassFP8ScaledMMLinearKernel for ModelOptFp8LinearMethod  ✅
Using NvFp4LinearBackend.VLLM_CUTLASS for NVFP4 GEMM               ✅
```

**Concurrency scaling (prompt ~512 tokens, 256-token output):**

| Concurrency | Aggregate tok/s |
|-------------|-----------------|
| 1  | 15.67 |
| 2  | 27.32 |
| 4  | 41.59 |
| 8  | 60.16 |
| 10 | 59.53 |

**Stress test (32 workers, 10-minute soak):** 54.88 tok/s sustained, **0 errors**.

## Usage

### 1. Build the image

```bash
docker build -t vllm-gb10-sm121:latest .
```

Build takes ~60 minutes (nvcc compiles cubins for 8 CUDA architectures).

### 2. Run

```bash
export MODEL_PATH=/path/to/your/models
docker compose up -d
```

The model must be pre-downloaded to `$MODEL_PATH`. Adjust `--model` in `docker-compose.yml` to match your checkpoint path.

### 3. Requirements

- Docker with NVIDIA Container Toolkit
- CUDA 12.x host driver
- ~70 GB free disk for model weights
- 128 GB unified memory (GB10)

## Memory layout

| Component | Size |
|-----------|------|
| Model weights (NVFP4) | ~70 GB |
| KV cache (fp8_e4m3) | ~30 GB |
| OS + framework overhead | ~13 GB |

## Known limitations

- MoE layers use Marlin backend (not VLLM_CUTLASS) — this is a vLLM limitation, not patched here
- KV cache scaling factor is uncalibrated (scale=1.0) — may affect accuracy on edge cases
- Built on vLLM v0.17.1; not tested on later versions

## Credits

- SM12.1 kernel sources and patches 1–8: [Avarok Cybersecurity / dgx-vllm](https://github.com/Avarok-Cybersecurity/dgx-vllm)
- Original `enable_sm120_family` fix (patch 9): this repo
- Reasoning parser (`super_v3`): based on DeepSeek R1 parser, adapted for Nemotron Super
