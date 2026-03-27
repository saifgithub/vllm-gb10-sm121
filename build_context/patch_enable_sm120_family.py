#!/usr/bin/env python3
"""
Patch enable_sm120_only -> enable_sm120_family in the two CUTLASS FP8 kernel files.

enable_sm120_only: #if __CUDA_ARCH__ == 1200  (rejects SM12.1)
enable_sm120_family: #if __CUDA_ARCH__ >= 1200 && < 1300  (accepts SM12.0 and SM12.1)

This is the same fix applied in v5 to make FP8 Cutlass work on GB10 (SM12.1).
Without it, every sm_121f cubin compiled for the SM12.0 FP8 kernels traps with
"This kernel only supports sm120." when executed on SM12.1 hardware.

Files patched:
  csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh               (line ~205)
  csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm120_fp8_dispatch.cuh  (line ~73)
"""
from pathlib import Path
import sys

BASE = Path("/app/vllm/csrc/quantization/w8a8/cutlass/c3x")
FILES = [
    BASE / "scaled_mm.cuh",
    BASE / "scaled_mm_sm120_fp8_dispatch.cuh",
]

errors = 0
for f in FILES:
    if not f.exists():
        print(f"ERROR: {f} not found")
        errors += 1
        continue
    original = f.read_text()
    patched = original.replace("enable_sm120_only", "enable_sm120_family")
    count = original.count("enable_sm120_only")
    if count == 0:
        print(f"WARNING: no enable_sm120_only found in {f.name} — may already be patched")
    else:
        f.write_text(patched)
        print(f"PASS: Replaced {count} instance(s) in {f.name}")

if errors:
    sys.exit(1)
print("enable_sm120_family patch complete.")
