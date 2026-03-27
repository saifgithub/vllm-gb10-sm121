#!/bin/bash
set -e

echo "════════════════════════════════════════════════════════════"
echo "CMAKE SM_120 ARCHITECTURE FIX (Pattern-based, v19)"
echo "════════════════════════════════════════════════════════════"
echo ""
echo "PURPOSE:"
echo "  1. Add 12.1 to CUDA_SUPPORTED_ARCHS (CRITICAL — this gate filters"
echo "     CUDA_ARCHS before any per-kernel arch intersection; without it,"
echo "     zero sm_121 cubins are compiled regardless of other patches)."
echo "  2. Add 12.1f/12.1a to SCALED_MM_ARCHS for FP8 kernels."
echo ""
echo "  Uses PATTERN-BASED sed (not hardcoded line numbers) for resilience."
echo ""
echo "════════════════════════════════════════════════════════════"
echo ""

CMAKELISTS="/app/vllm/CMakeLists.txt"

if [ ! -f "$CMAKELISTS" ]; then
    echo "ERROR: CMakeLists.txt not found at $CMAKELISTS"
    exit 1
fi

echo "Fixing CMakeLists.txt..."
echo ""

# Create backup
cp "$CMAKELISTS" "${CMAKELISTS}.sm120_arch.backup"
echo "Backup created: ${CMAKELISTS}.sm120_arch.backup"

# ============================================================================
# FIX 1: Add 12.1 to CUDA_SUPPORTED_ARCHS (ALL branches)
#
# CMakeLists.txt has THREE branches selected by CMAKE_CUDA_COMPILER_VERSION:
#   >= 13.0  →  set(CUDA_SUPPORTED_ARCHS "7.5;...;12.0")
#   >= 12.8  →  set(CUDA_SUPPORTED_ARCHS "7.0;7.2;...;12.0")   ← CUDA 12.9 lands here
#   else     →  set(CUDA_SUPPORTED_ARCHS "7.0;7.2;...;9.0")
#
# Then ~line 160:
#   cuda_archs_loose_intersection(CUDA_ARCHS "${CUDA_SUPPORTED_ARCHS}" "${CUDA_ARCHS}")
# filters the user's TORCH_CUDA_ARCH_LIST through CUDA_SUPPORTED_ARCHS.
# If 12.1 is absent, it is silently dropped → no sm_121 cubins. vLLM bug #1.
# ============================================================================

# Branch 1: CUDA >= 13.0 — "7.5;8.0;8.6;8.7;8.9;9.0;10.0;11.0;12.0"
if grep -q '"7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;11\.0;12\.0"' "$CMAKELISTS"; then
    sed -i 's/"7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;11\.0;12\.0"/"7.5;8.0;8.6;8.7;8.9;9.0;10.0;11.0;12.0;12.1"/' "$CMAKELISTS"
    echo "PASS: Added 12.1 to CUDA_SUPPORTED_ARCHS (CUDA >= 13.0 branch)"
elif grep -q '"7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;11\.0;12\.0;12\.1"' "$CMAKELISTS"; then
    echo "INFO: CUDA >= 13.0 branch already contains 12.1"
else
    echo "WARN: CUDA >= 13.0 CUDA_SUPPORTED_ARCHS pattern not found (may be absent in this version)"
fi

# Branch 2: CUDA >= 12.8 — "7.0;7.2;7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;12.0"
# THIS is the branch hit by CUDA 12.9 (our actual compiler version).
if grep -q '"7\.0;7\.2;7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;10\.1;12\.0"' "$CMAKELISTS"; then
    sed -i 's/"7\.0;7\.2;7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;10\.1;12\.0"/"7.0;7.2;7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;12.0;12.1"/' "$CMAKELISTS"
    echo "PASS: Added 12.1 to CUDA_SUPPORTED_ARCHS (CUDA >= 12.8 branch — our CUDA 12.9 uses this)"
elif grep -q '"7\.0;7\.2;7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;10\.1;12\.0;12\.1"' "$CMAKELISTS"; then
    echo "INFO: CUDA >= 12.8 branch already contains 12.1"
else
    echo "WARN: CUDA >= 12.8 CUDA_SUPPORTED_ARCHS pattern not found (may be absent in this version)"
fi
echo ""

# ============================================================================
# FIX 2: Add 12.1f to SCALED_MM_ARCHS for FP8 kernels
# Pattern: cuda_archs_loose_intersection(SCALED_MM_ARCHS "12.0f"
# ============================================================================
BEFORE_COUNT=$(grep -c 'SCALED_MM_ARCHS "12\.0f"' "$CMAKELISTS" || true)

if [ "$BEFORE_COUNT" -gt 0 ]; then
    # Only replace instances that have exactly "12.0f" (not already "12.0f;12.1f")
    sed -i 's/cuda_archs_loose_intersection(SCALED_MM_ARCHS "12\.0f"/cuda_archs_loose_intersection(SCALED_MM_ARCHS "12.0f;12.1f"/g' "$CMAKELISTS"
    AFTER_COUNT=$(grep -c 'SCALED_MM_ARCHS "12\.0f;12\.1f"' "$CMAKELISTS" || true)
    echo "CUDA >= 13.0 branch: Changed $AFTER_COUNT instance(s) from \"12.0f\" to \"12.0f;12.1f\""
else
    # Check if already patched
    ALREADY=$(grep -c 'SCALED_MM_ARCHS "12\.0f;12\.1f"' "$CMAKELISTS" || true)
    if [ "$ALREADY" -gt 0 ]; then
        echo "CUDA >= 13.0 branch: Already contains 12.1f ($ALREADY instance(s))"
    else
        echo "WARNING: Could not find SCALED_MM_ARCHS with \"12.0f\" pattern"
        echo "  Upstream may have changed the arch list format"
        grep -n "SCALED_MM_ARCHS" "$CMAKELISTS" | head -5
    fi
fi

# ============================================================================
# CUDA < 13.0 branch: "12.0a" -> "12.0a;12.1a" (for completeness)
# ============================================================================
BEFORE_COUNT_A=$(grep -c 'SCALED_MM_ARCHS "12\.0a"' "$CMAKELISTS" || true)

if [ "$BEFORE_COUNT_A" -gt 0 ]; then
    sed -i 's/cuda_archs_loose_intersection(SCALED_MM_ARCHS "12\.0a"/cuda_archs_loose_intersection(SCALED_MM_ARCHS "12.0a;12.1a"/g' "$CMAKELISTS"
    AFTER_COUNT_A=$(grep -c 'SCALED_MM_ARCHS "12\.0a;12\.1a"' "$CMAKELISTS" || true)
    echo "CUDA < 13.0 branch:  Changed $AFTER_COUNT_A instance(s) from \"12.0a\" to \"12.0a;12.1a\""
else
    ALREADY_A=$(grep -c 'SCALED_MM_ARCHS "12\.0a;12\.1a"' "$CMAKELISTS" || true)
    if [ "$ALREADY_A" -gt 0 ]; then
        echo "CUDA < 13.0 branch:  Already contains 12.1a ($ALREADY_A instance(s))"
    else
        echo "INFO: No SCALED_MM_ARCHS with \"12.0a\" pattern found (may not exist in this vLLM version)"
    fi
fi

echo ""

# Verify the changes — at least the CUDA >= 12.8 branch (CUDA 12.9) must be fixed
echo "Verification:"
if grep -q '"7\.0;7\.2;7\.5;8\.0;8\.6;8\.7;8\.9;9\.0;10\.0;10\.1;12\.0;12\.1"' "$CMAKELISTS"; then
    echo "  PASS: CUDA >= 12.8 CUDA_SUPPORTED_ARCHS contains 12.1 (CUDA 12.9 branch)"
else
    echo "  FAIL: CUDA >= 12.8 CUDA_SUPPORTED_ARCHS does NOT contain 12.1!"
    echo "  Current CUDA_SUPPORTED_ARCHS lines:"
    grep 'CUDA_SUPPORTED_ARCHS' "$CMAKELISTS" | head -5
    exit 1
fi

if grep -q 'SCALED_MM_ARCHS "12\.0f;12\.1f"' "$CMAKELISTS"; then
    echo "  PASS: 12.1f present in SCALED_MM_ARCHS"
else
    echo "  FAIL: 12.1f NOT found in SCALED_MM_ARCHS!"
    exit 1
fi

if grep -q 'SCALED_MM_ARCHS "12\.0a;12\.1a"' "$CMAKELISTS"; then
    echo "  PASS: 12.1a present in SCALED_MM_ARCHS"
else
    echo "  INFO: 12.1a not found (may not exist in this vLLM version, non-critical)"
fi

echo ""
echo "Expected CMake output:"
echo "  'CUDA supported target architectures: ...12.0;12.1'"
echo "  'Building scaled_mm_c3x_sm120 for archs: 12.1f'"
echo ""
echo "════════════════════════════════════════════════════════════"
