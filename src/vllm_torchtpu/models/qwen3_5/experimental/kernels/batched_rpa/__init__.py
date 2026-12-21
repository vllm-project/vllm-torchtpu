# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copied from
# src/vllm_torchtpu/kernels/experimental/batched_rpa/__init__.py
# at main f65982e8d; modified for Qwen3.8-2.4T decode
# (models/qwen3_5/README.md, "Experimental kernel copies").
# Changes from the source: the docstring and the entry points it names.

# NOTE: all of the code in this directory is experimental and not fully tested!
# To enable usage of this kernel in a full run, pass `--attention-backend CUSTOM`
# to vLLM. `TpuPlatform.pre_register_and_update` registers
# `PallasBatchedRPAAttentionBackend` under `AttentionBackendEnum.CUSTOM`.
"""Qwen3.8-2.4T copy of the batched RPA kernel (kernels/experimental/batched_rpa).

Served through the shared feature `batched_rpa_kernel_module` under the
Qwen3.8-2.4T decode profile: the batched RPA attention layers and the MTP
proposer call its entry points `kernel_options`, `build_rpa_func` and
`mark_draft_layers` (`vllm_adapter`).
"""

from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa.vllm_adapter import (
    build_rpa_func,
    kernel_options,
    mark_draft_layers,
)

__all__ = ["build_rpa_func", "kernel_options", "mark_draft_layers"]
