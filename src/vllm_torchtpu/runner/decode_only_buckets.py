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
"""Token buckets that run pure-decode steps only.

With ``additional_config["tpu_decode_only_buckets"]`` on, the runner pads every
step that schedules more than one token for some request past the decode
bucket: the smallest token bucket that holds one token per request. Every
program at or below it then runs pure-decode steps only, so a model may compile
them without its prefill path (the Mamba-2 mixer drops the prefill branch of
its per-layer ``lax.cond``). A small mixed step pays the next larger bucket
instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_torchtpu.runner.utils import MIN_NUM_SEQS

if TYPE_CHECKING:
    from vllm.config import VllmConfig

KEY = "tpu_decode_only_buckets"


def decode_only_token_bucket(vllm_config: VllmConfig) -> int | None:
    """The largest token bucket that only pure-decode steps use, or None when
    ``KEY`` is off or the runner cannot keep mixed steps out of it.

    Only for a single data-parallel, pipeline and prefill-context-parallel rank
    without speculative decoding, which pad or split steps on other paths, and
    only with a token bucket past the decode bucket to pad mixed steps to.
    """
    extra: Any = vllm_config.additional_config
    enabled = extra.get(KEY, False) if isinstance(extra, dict) else False
    if not isinstance(enabled, bool):
        raise ValueError(f"additional_config[{KEY!r}] must be a bool, got {enabled!r}")
    parallel = vllm_config.parallel_config
    if (
        not enabled
        or parallel.data_parallel_size > 1
        or parallel.pipeline_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
        or vllm_config.speculative_config is not None
    ):
        return None
    buckets = sorted(
        int(size) for size in vllm_config.compilation_config.compile_sizes or ()
    )
    # The runner's request rows. The Mamba-2 op's own decode bucket
    # (`mamba_mixer2._runs_no_pure_decode`) comes from its seq_lens rows, never
    # more than these, so it is at most this one.
    max_reqs = max(vllm_config.scheduler_config.max_num_seqs, MIN_NUM_SEQS)
    decode_bucket = next((b for b in buckets if b >= max_reqs), None)
    if decode_bucket is None or decode_bucket == buckets[-1]:
        return None
    return decode_bucket
