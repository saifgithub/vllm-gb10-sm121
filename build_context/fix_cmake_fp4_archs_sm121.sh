#!/bin/bash
# ==========================================
# LLM: NVIDIA Nemotron 3 Super 120B (NVFP4)
# Purpose: Patch CMakeLists.txt FP4_ARCHS to include SM12.1 (12.1a/12.1f)
#          so that nvfp4_scaled_mm_sm120_kernels.cu and related FP4 sources
#          get compiled with sm_121a cubins for GB10 native FP4 execution.
# Parameters: N/A
# History:
#   - 2026-03-16: Created for v6 image build. Root cause: FP4_ARCHS only
#                 listed "12.0a", so no sm_121a cubin was emitted. FP4 Cutlass
#                 crashed with "Error Internal" on SM12.1 (no matching cubin).
# ==========================================
# ============================================================
# DETAIL: Add SM12.1 to the FP4 CMake arch lists so that
#          nvfp4_scaled_mm_sm120_kernels.cu (and related FP4
#          sources) get compiled with sm_121a cubins.
#
# Root cause: the FP4 cmake block uses FP4_ARCHS (separate from
# SCALED_MM_ARCHS used by FP8). fix_cmake_sm120_archs_v113_corrected.sh
# only patches SCALED_MM_ARCHS. FP4_ARCHS is untouched, so the FP4
# kernels only get sm_120a cubins — Error Internal on SM12.1 at runtime.
#
# History:
#   - 2026-03-16: Created for v6 image build.
# ============================================================
set -e

CMAKELISTS="/app/vllm/CMakeLists.txt"

if [ ! -f "$CMAKELISTS" ]; then
    echo "ERROR: CMakeLists.txt not found at $CMAKELISTS"
    exit 1
fi

echo "Patching FP4_ARCHS in CMakeLists.txt to include SM12.1..."
cp "$CMAKELISTS" "${CMAKELISTS}.fp4_arch.backup"

# CUDA < 13.0 branch: "12.0a" -> "12.0a;12.1a"
sed -i 's/cuda_archs_loose_intersection(FP4_ARCHS "12\.0a"/cuda_archs_loose_intersection(FP4_ARCHS "12.0a;12.1a"/g' "$CMAKELISTS"

# CUDA >= 13.0 branch: "12.0f" -> "12.0f;12.1f"
sed -i 's/cuda_archs_loose_intersection(FP4_ARCHS "12\.0f"/cuda_archs_loose_intersection(FP4_ARCHS "12.0f;12.1f"/g' "$CMAKELISTS"

# Verify
if grep -q 'FP4_ARCHS "12\.0a;12\.1a"' "$CMAKELISTS"; then
    echo "  PASS: FP4_ARCHS now includes 12.1a (CUDA < 13.0 branch)"
else
    echo "  WARN: 12.1a not found in FP4_ARCHS — may not exist in this version"
fi

if grep -q 'FP4_ARCHS "12\.0f;12\.1f"' "$CMAKELISTS"; then
    echo "  PASS: FP4_ARCHS now includes 12.1f (CUDA >= 13.0 branch)"
else
    echo "  WARN: 12.1f not found in FP4_ARCHS — may not exist in this version"
fi

echo "FP4 arch patch complete."
