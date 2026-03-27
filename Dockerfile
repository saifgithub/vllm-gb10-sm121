# ==========================================
# LLM: NVIDIA Nemotron 3 Super 120B (NVFP4)
# Purpose: Builds a custom vLLM image based on vllm/vllm-openai:v0.17.1 with
#          Avarok's SM12.1 native CUDA kernels grafted in. This resolves the
#          cuBLAS-only fallback (~15 tok/s) and enables native SM12.1 FP8
#          scaled-matmul kernels (~35-42 tok/s target).
#          Strategy: clone vLLM v0.17.1 source, apply Avarok patches, recompile
#          the C extension in-place with SM12.1 in TORCH_CUDA_ARCH_LIST,
#          then install in editable mode to override the wheel install.
# Parameters: N/A (build via docker compose -f docker-compose.sm121.yml build)
# History:
#   - 2026-03-15: Created. Avarok patches sourced from dgx-vllm repo.
#   - 2026-03-16: v3-v6: FP8 SM12.1 Cutlass working. FP4 Cutlass crashing
#                 with "Error Internal". Root cause found 2026-03-25:
#                 CUDA_SUPPORTED_ARCHS in CMakeLists.txt listed only up to
#                 "12.0"; 12.1 was silently dropped before any arch
#                 intersection, so zero sm_121 cubins were compiled.
#                 fix_cmake_sm120_archs_v113_corrected.sh v18 now adds 12.1
#                 to CUDA_SUPPORTED_ARCHS as the first fix.
#   - 2026-03-25: v7: CUDA_SUPPORTED_ARCHS fix added. Expected result:
#                 sm_121f cubins for FP8, sm_121a cubins for FP4 and MoE.
#   - 2026-03-26: v8: Both CUDA_SUPPORTED_ARCHS branches patched (>= 13.0
#                 AND >= 12.8). Result: 31 sm_121 + 10 sm_121a FP4 cubins.
#                 FP4 Cutlass isolation test PASSED. FP8 crash at model load:
#                 scaled_mm_c3x_sm121.cu was routing to SM10.0 kernels
#                 (cutlass_scaled_mm_sm100_fp8) — "This kernel only supports
#                 sm120" → cudaErrorLaunchFailure during Inductor warmup.
#   - 2026-03-26: v9: Fix FP8 dispatch — scaled_mm_c3x_sm121.cu now calls
#                 cutlass_scaled_mm_sm121_fp8. Still crashed: dispatch header
#                 scaled_mm_sm121_fp8_dispatch.cuh used cutlass_3x_gemm_sm100
#                 (SM10.0) which asserts __CUDA_ARCH__ == 1200.
#   - 2026-03-26: v10: Fix dispatch header — all configs now use
#                 cutlass_3x_gemm_sm120 (SM12.0, no arch assertion, runs on
#                 SM12.1 via compute_121a JIT). Same kernel v5 used for FP8.
#   - 2026-03-27: v12: Fix enable_sm120_only -> enable_sm120_family in
#                 scaled_mm.cuh and scaled_mm_sm120_fp8_dispatch.cuh.
#                 enable_sm120_only guards with #if __CUDA_ARCH__ == 1200,
#                 rejecting every sm_121f cubin. enable_sm120_family uses
#                 >= 1200 && < 1300, covering both SM12.0 and SM12.1.
#                 This is the exact same fix that made v5 work for FP8.
# ==========================================

FROM vllm/vllm-openai:v0.17.1

# ---------------------------------------------------------------------------
# Build dependencies
# ---------------------------------------------------------------------------
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git ninja-build build-essential && \
    rm -rf /var/lib/apt/lists/*

# apt cmake is 3.22 but vLLM v0.17.1 requires >= 3.26; pip cmake is current
RUN pip install "cmake>=3.26"

# ---------------------------------------------------------------------------
# Copy Avarok SM12.1 kernel sources and patch scripts
# ---------------------------------------------------------------------------
COPY build_context/ /workspace/dgx-vllm-build/

# ---------------------------------------------------------------------------
# Clone vLLM v0.17.1 source (shallow — we only need the source tree)
# ---------------------------------------------------------------------------
WORKDIR /workspace
RUN git clone --branch v0.17.1 --depth 1 \
    https://github.com/vllm-project/vllm.git vllm-src

WORKDIR /workspace/vllm-src

# Patch scripts hardcode /app/vllm — symlink our clone there
RUN mkdir -p /app && ln -s /workspace/vllm-src /app/vllm

# Patch scripts expect Avarok's venv layout; base image uses dist-packages
RUN mkdir -p /opt/venv/lib/python3.12 && \
    ln -s /usr/local/lib/python3.12/dist-packages \
          /opt/venv/lib/python3.12/site-packages

# ---------------------------------------------------------------------------
# Apply Avarok SM12.1 patches in order
# ---------------------------------------------------------------------------

# 1. Copy SM12.1 CUDA kernel source files into vLLM's csrc tree and add
#    forward declarations to scaled_mm_kernels.hpp
RUN bash /workspace/dgx-vllm-build/integrate_gb10_sm121.sh

# 2. Add "12.1f" to CMake SCALED_MM_ARCHS so nvcc emits SM12.1 cubin (FP8)
RUN bash /workspace/dgx-vllm-build/fix_cmake_sm120_archs_v113_corrected.sh

# 2b. Add "12.1a" to CMake FP4_ARCHS so nvfp4_scaled_mm_sm120_kernels.cu
#     gets a sm_121a cubin — without this, FP4 Cutlass crashes on SM12.1
#     with "Error Internal" (no matching cubin for sm_121a).
RUN bash /workspace/dgx-vllm-build/fix_cmake_fp4_archs_sm121.sh

# 3. Route SM12.1 capability to SM12.0 codepath in scaled_mm_entry.cu
#    (changes == 120 guard to >= 120 && < 130)
RUN python3 /workspace/dgx-vllm-build/fix_capability_121_v112.py

# 4. Set ENABLE_SCALED_MM_SM120=1 dispatcher build flag
RUN bash /workspace/dgx-vllm-build/fix_dispatcher_flag_v115.sh

# 5. Fix dispatcher routing (script requires the dispatcher file as $1)
RUN DISP=$(find . -name scaled_mm_entry.cu -path "*/w8a8/cutlass/*" | head -1) && \
    echo "Dispatcher: $DISP" && \
    bash /workspace/dgx-vllm-build/fix_dispatcher_v2.sh "$DISP"

# 6. Software E2M1 conversion for NVFP4 — replaces missing PTX instruction
#    cvt.rn.satfinite.e2m1x2.f32 on SM12.1. This is the key fix that goes
#    from 1 tok/s to ~35 tok/s for NVFP4 models.
RUN python3 /workspace/dgx-vllm-build/patch_nvfp4_utils_sw_e2m1.py

# 7. FlashInfer JIT patch for SM12.1 (enables FlashInfer attention on GB10)
RUN python3 /workspace/dgx-vllm-build/fix_flashinfer_e2m1_sm121.py

# 8. FlashInfer MoE backend fix for NVFP4 model architecture
RUN python3 /workspace/dgx-vllm-build/fix_flashinfer_nvfp4_moe_backend.py

# 9. Fix enable_sm120_only -> enable_sm120_family in CUTLASS FP8 kernel files.
#    enable_sm120_only uses #if __CUDA_ARCH__ == 1200, which rejects SM12.1
#    (sm_121f cubins have __CUDA_ARCH__ = 1210). enable_sm120_family uses
#    >= 1200 && < 1300, covering both SM12.0 and SM12.1.
RUN python3 /workspace/dgx-vllm-build/patch_enable_sm120_family.py

# ---------------------------------------------------------------------------
# Recompile vLLM with SM12.1 in the CUDA arch list
# ---------------------------------------------------------------------------
# MAX_JOBS=16 saturates the 20-core GB10 CPU during nvcc compilation.
# --no-build-isolation reuses already-installed torch / dependencies from
# the base image rather than pulling them again.
# pip install -e . installs in editable mode, which overrides the wheel
# at /usr/local/lib/python3.12/dist-packages/vllm/ with the newly compiled
# .so that includes SM12.1 kernels.
ENV TORCH_CUDA_ARCH_LIST="8.0 8.6 9.0 10.0 12.0 12.1"
ENV VLLM_BUILD_WITH_SM121=1
ENV MAX_JOBS=16

# cmake find_library() requires unversioned .so symlinks; CUDA 12.9 on sbsa only
# ships .so.12 — create the missing symlinks and expose the lib dir to cmake
RUN ln -sf /usr/local/cuda/targets/sbsa-linux/lib/libnvrtc.so.12 \
           /usr/local/cuda/targets/sbsa-linux/lib/libnvrtc.so && \
    ln -sf /usr/local/cuda/targets/sbsa-linux/lib/libnvrtc-builtins.so.12 \
           /usr/local/cuda/targets/sbsa-linux/lib/libnvrtc-builtins.so
ENV CMAKE_LIBRARY_PATH="/usr/local/cuda/targets/sbsa-linux/lib"

# CUDA headers are split across pip nvidia packages — expose them all to the compiler
RUN export CPLUS_INCLUDE_PATH=$(find /usr/local/lib/python3.12/dist-packages/nvidia \
        -name include -type d | paste -sd:) && \
    pip install -e . --no-build-isolation 2>&1 | tee /tmp/vllm_sm121_build.log && \
    echo "=== Build complete ===" && \
    python3 -c "import vllm; print('vLLM import OK:', vllm.__version__)"

# pip install -e . removes dist-packages/vllm; patch_vllm_sm121.py targets that path.
# Symlink it back so the entrypoint patch modifies the files Python actually loads.
RUN ln -s /workspace/vllm-src/vllm \
          /usr/local/lib/python3.12/dist-packages/vllm

# ---------------------------------------------------------------------------
# Install fastsafetensors (not in base image, needed for NVFP4 weight loading)
# ---------------------------------------------------------------------------
RUN pip install fastsafetensors

WORKDIR /
