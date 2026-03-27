# vLLM FP8 fix for NVIDIA GB10 / SM12.1 (DGX Spark)

Fixes a crash in vLLM that prevents native FP8 CUTLASS kernels from running on **SM12.1** (GB10, DGX Spark).

## The bug

vLLM's CUTLASS FP8 kernel wrappers use `enable_sm120_only`, defined in `csrc/cutlass_extensions/common.hpp`:

```cpp
struct enable_sm120_only : Kernel {
  CUTLASS_DEVICE void operator()(Args&&... args) {
  #if __CUDA_ARCH__ == 1200
    Kernel::operator()(std::forward<Args>(args)...);
  #else
    printf("This kernel only supports sm120.\n");
    asm("trap;");   // fires on SM12.1 (ARCH == 1210)
  #endif
  }
};
```

When SM12.1 (`12.1f`) is added to `SCALED_MM_ARCHS` (required for NVFP4 acceleration), nvcc compiles `sm_121f` cubins with `__CUDA_ARCH__ = 1210`. The `asm("trap")` fires on every FP8 GEMM call, producing `cudaErrorLaunchFailure` during Torch Inductor warmup.

The fix is one line: use `enable_sm120_family` instead, which already exists in the same file:

```cpp
struct enable_sm120_family : Kernel {
  CUTLASS_DEVICE void operator()(Args&&... args) {
  #if __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300   // SM12.0 and SM12.1
    Kernel::operator()(std::forward<Args>(args)...);
  #endif
  }
};
```

## Files affected in vLLM source

| File | Line | Change |
|------|------|--------|
| `csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh` | ~205 | `enable_sm120_only` → `enable_sm120_family` |
| `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm120_fp8_dispatch.cuh` | ~73 | `enable_sm120_only` → `enable_sm120_family` |

Note: `scaled_mm_blockwise_sm120_fp8_dispatch.cuh` already correctly uses `enable_sm120_family` — no change needed there.

## Applying the fix

### Option 1: Python patch script (recommended for Docker builds)

```bash
python3 patches/patch_enable_sm120_family.py
```

Expects vLLM source at `/app/vllm/`. Edit `BASE` in the script if your path differs.

### Option 2: Manual sed

```bash
VLLM_SRC=/path/to/vllm
sed -i 's/enable_sm120_only/enable_sm120_family/g' \
    $VLLM_SRC/csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh \
    $VLLM_SRC/csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm120_fp8_dispatch.cuh
```

## Additional patches in this repo

`scaled_mm_c3x_sm121.cu` and `scaled_mm_sm121_fp8_dispatch.cuh` fix two upstream routing bugs that also need to be corrected for SM12.1 FP8 to work end-to-end:

- `scaled_mm_c3x_sm121.cu`: routes to `cutlass_scaled_mm_sm121_fp8` (was incorrectly routing to `cutlass_scaled_mm_sm100_fp8`)
- `scaled_mm_sm121_fp8_dispatch.cuh`: uses `cutlass_3x_gemm_sm120` tile configs (was incorrectly using `cutlass_3x_gemm_sm100`)

These files are drop-in replacements for the equivalently named files added by [Avarok's dgx-vllm patches](https://github.com/Avarok-Cybersecurity/dgx-vllm).

## Why v0.17.1 was unaffected without this patch

vLLM v0.17.1 (and earlier) did not include `12.1f` in `SCALED_MM_ARCHS`, so no `sm_121f` cubins were compiled. CUDA fell back to PTX JIT from `sm_120f`, which was compiled with `__CUDA_ARCH__ = 1200` — the `enable_sm120_only` guard passed. Adding `12.1f` (needed for NVFP4) triggers the bug.

## Credits

The broader GB10 / SM12.1 bring-up work that makes these patches useful — including the SM12.1 CUDA kernel sources, cmake fixes, dispatcher patches, FlashInfer fixes, and NVFP4 E2M1 emulation — was done by **[Avarok Cybersecurity](https://github.com/Avarok-Cybersecurity/dgx-vllm)** and **[eugr](https://github.com/eugr/spark-vllm-docker)**. Without that foundation, there would be nothing to run these fixes on top of.

This repo contributes only the `enable_sm120_only` → `enable_sm120_family` fix and the associated dispatch routing corrections, which were the remaining blocker for native FP8 CUTLASS on SM12.1.

## Verified on

- **Hardware**: NVIDIA GB10, SM12.1 (DGX Spark)
- **vLLM**: v0.17.2.dev0 (based on v0.17.1)
- **Model**: Nemotron-3-Super-120B-A12B-NVFP4

**Result after fix:**
```
Selected CutlassFP8ScaledMMLinearKernel for ModelOptFp8LinearMethod  ✅
Using NvFp4LinearBackend.VLLM_CUTLASS for NVFP4 GEMM               ✅
```
