#!/bin/bash
# ==========================================
# LLM: Nemotron 3 Super 120B
# Purpose: Entrypoint wrapper for the vLLM Docker container. Installs the
#          fastsafetensors dependency (not bundled in vllm/vllm-openai:v0.17.1)
#          then launches vLLM with the correct arguments for GB10 hardware.
# Parameters:
#   - None. All vLLM arguments are hardcoded for the GB10 solo deployment.
# History:
#   - 2026-03-15: Created to fix fastsafetensors missing from vllm-openai image.
#                 Root cause: vllm/vllm-openai:v0.17.1 does not include the
#                 fastsafetensors package. The reference recipe (eugr/spark-vllm-docker
#                 PR#93) uses a custom vllm-node image that has it pre-installed.
#                 Without --load-format fastsafetensors, NVFP4 weights load via
#                 the standard HF loader which does not correctly deserialize the
#                 quantized weight format, producing degenerate (empty) token output.
#   - 2026-03-15: Added SM12.1 FP8 kernel patch. Root cause of NaN inference output:
#                 FlashInferFP8ScaledMMLinearKernel and CutlassFP8ScaledMMLinearKernel
#                 are compiled for SM12.0 only. On SM12.1 (GB10) they produce
#                 NaN/garbage logits, causing token 0 (<unk>) to be sampled for
#                 every position → empty output. torch._scaled_mm (cuBLAS, used by
#                 PerTensorTorchFP8ScaledMMLinearKernel) works correctly on SM12.1.
#                 patch_vllm_sm121.py modifies is_supported() to reject SM12.1 for
#                 both broken kernel classes, forcing fallback to the torch backend.
# ==========================================

set -e

echo "[entrypoint] Installing fastsafetensors..."
pip install fastsafetensors --quiet --root-user-action=ignore

echo "[entrypoint] Applying SM12.1 FP8 kernel compatibility patch..."
python3 /vllm_scripts/patch_vllm_sm121.py

echo "[entrypoint] Starting vLLM server..."
exec vllm serve "$@"
