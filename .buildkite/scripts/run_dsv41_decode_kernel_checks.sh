#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -Eeuo pipefail
results="${1:?results directory is required}"
mkdir -p "$results"
# Keep these local TPU checks on the original 8-device host. Each process
# releases the TPU before the next check starts.
python -m pytest -q tests/kernels/fused_moe/test_fused_ep_moe_v2.py \
  -k "row_padded_flat_scales or prefill_trimmed or to_slots_pallas or two_slabs" --junitxml="$results/kernel-scales.xml"
python -m pytest -q tests/models/vllm/test_dsv41_common_mhc.py \
  -k "split_proj_mhc or try_arm_layer or defers_the_projection" --junitxml="$results/split-overlap.xml"
python -m pytest -q tests/kernels/deepseek_v41/test_shifted_post_pre_rms.py \
  --junitxml="$results/shifted-mhc.xml"
