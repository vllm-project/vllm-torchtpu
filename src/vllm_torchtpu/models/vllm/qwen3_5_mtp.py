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
"""Qwen3.5 MTP drafts that one pipeline stage hosts whole."""

from typing import ClassVar, Literal

from vllm.model_executor.models import qwen3_5_mtp as upstream

# Upstream's forward, kept for the drift pin in test_qwen3_next_patch.py.
# As of vLLM v0.35.0, upstream's `Qwen3_5MultiTokenPredictor.forward` embeds
# unconditionally without PP rank checks and keeps its SP chunk + all-gather,
# so no monkeypatch is needed.
UPSTREAM_PREDICTOR_FORWARD = upstream.Qwen3_5MultiTokenPredictor.forward


class Qwen3_5MTP(upstream.Qwen3_5MTP):
    """Upstream's draft, admitted under pipeline parallelism.

    vLLM's config check requires every model under a pipeline to satisfy
    `SupportsPP`; the upstream class inherits it and sets
    `make_empty_intermediate_tensors` on the instance in `__init__`, so this
    subclass must not shadow that attribute with a read-only property (doing
    so fails the assignment: "property ... has no setter"). The pipeline never
    splits this draft: the last stage builds and runs it whole.
    """

    supports_pp: ClassVar[Literal[True]] = True


class Qwen3_5MoeMTP(upstream.Qwen3_5MoeMTP):
    """The MoE draft, admitted under pipeline parallelism; see `Qwen3_5MTP`."""

    supports_pp: ClassVar[Literal[True]] = True
