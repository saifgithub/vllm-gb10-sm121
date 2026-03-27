#!/usr/bin/env python3
"""
Patch csrc/cutlass_extensions/common.hpp to allow SM12.1 (GB10) to run
SM12.0 Blackwell CUTLASS kernels. Both share the same ISA; the guard
#if __CUDA_ARCH__ == 1200 incorrectly rejects SM12.1 (__CUDA_ARCH__ == 1210).
"""
import re, sys
from pathlib import Path

target = Path("/app/vllm/csrc/cutlass_extensions/common.hpp")
if not target.exists():
    sys.exit(f"ERROR: {target} not found")

original = target.read_text()

# Allow SM12.1 alongside SM12.0 in the Blackwell FP8 kernel guard
patched = original.replace(
    "#if __CUDA_ARCH__ == 1200",
    "#if __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210  // SM12.1 (GB10) is SM12.0-compatible"
)

if patched == original:
    print("WARNING: pattern not found in common.hpp — may already be patched or structure changed")
    sys.exit(1)

count = original.count("#if __CUDA_ARCH__ == 1200")
target.write_text(patched)
print(f"Patched {count} instance(s) of SM12.0 guard in {target}")
