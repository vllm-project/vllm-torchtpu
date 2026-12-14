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
"""TPU model runner on vLLM Model Runner V2 interfaces.

vLLM v0.34.0 has only Model Runner V2 (``vllm/v1/worker/gpu/model_runner.py``).
Its request state is device-side: Triton kernels, UVA buffers and CUDA streams,
none of which exist on TPU. This package holds the host-side replacements that
let a TPU runner subclass V2's ``GPUModelRunner`` and reuse its request
bookkeeping (``finish_requests``, ``add_requests``, ``update_requests``).

Tracking issue: https://github.com/vllm-project/vllm-torchtpu/issues/3723
"""
