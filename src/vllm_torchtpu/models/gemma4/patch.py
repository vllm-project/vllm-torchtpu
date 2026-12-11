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
"""Gemma 4: the data-parallel vision encoder's collectives on TPU.

With `--mm-encoder-tp-mode data`, upstream vLLM's
`Gemma4ForConditionalGeneration._dp_execute_and_gather` (v0.34.0) encodes a
different share of the images on each TP rank, then all-reduces the per-item
output lengths and all-gathers the padded outputs. `gemma4_mm` binds
`tensor_model_parallel_all_reduce` and `tensor_model_parallel_all_gather` at
module level and calls them only there, so rebinding the two names changes
nothing else.

On TPU this path runs eagerly: `MMEncoderManager` skips models with encoder
capture axes, which Gemma 4 declares, so Gemma 4 encodes through
`embed_multimodal` even with `cudagraph_mm_encoder`. In torch_tpu's eager mode
a collective is deferred and fused with the ops that produced its input, and
those ops differ across ranks here. This patch rebinds both names to
`isolated_all_reduce` / `isolated_all_gather` (`distributed/collectives.py`),
which run each collective in a small program of its own, the same on every
rank, including a rank with no images. Kimi-K3's and Muse Spark's
data-parallel encoders gather through the same helper.
"""

from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_GEMMA4_MM_ARCHITECTURE = "Gemma4ForConditionalGeneration"

# The wrappers look up `vllm.distributed`'s collectives and the
# `isolated_all_*` helpers at call time, so tests can monkeypatch them.


def _synchronized_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """`tensor_model_parallel_all_reduce` in a program of its own.

    `input_` is `_dp_execute_and_gather`'s `local_len_tensor`, a fresh
    `torch.zeros` filled in place; `isolated_all_reduce` still copies it with
    `fresh_buffer`, which costs one tiny copy per encoder call. While compiling
    it is the plain all-reduce: `synchronize_tensors` cannot be traced.
    """
    from vllm.distributed import tensor_model_parallel_all_reduce

    from vllm_torchtpu.distributed.collectives import isolated_all_reduce

    if torch.compiler.is_compiling():
        return tensor_model_parallel_all_reduce(input_)
    return isolated_all_reduce(input_)


def _synchronized_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """`tensor_model_parallel_all_gather` in a program of its own.

    While compiling it is the plain all-gather: `synchronize_tensors` cannot be
    traced.
    """
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.distributed.collectives import isolated_all_gather

    if torch.compiler.is_compiling():
        return tensor_model_parallel_all_gather(input_, dim=dim)
    return isolated_all_gather(input_, dim=dim)


# TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4004): remove once
# Gemma 4 encodes through `MMEncoderManager` (which needs encoder capture axes
# support) instead of the eager `_dp_execute_and_gather`, or once torch_tpu
# runs eager collectives in a program of their own while
# TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS stays off for compiled TP
# graphs.
def maybe_patch_gemma4_mm_dp_encoder(
    model_config: "ModelConfig | None" = None,
) -> bool | None:
    """Synchronize the collectives of Gemma 4's data-parallel vision encoder.

    A narrow, eager-only stand-in for
    TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS, which sitecustomize.py
    turns off process-wide so compiled TP graphs keep their collectives.

    Returns `False` for a missing or non-Gemma 4 config, so the hook stays
    eligible if a Gemma 4 model loads later.
    """
    if model_config is None or model_config.architecture != _GEMMA4_MM_ARCHITECTURE:
        return False

    import vllm.model_executor.models.gemma4_mm as gemma4_mm

    gemma4_mm.tensor_model_parallel_all_reduce = _synchronized_all_reduce
    gemma4_mm.tensor_model_parallel_all_gather = _synchronized_all_gather
    logger.info(
        "Applied TPU patch: synchronized collectives for Gemma 4's "
        "data-parallel vision encoder."
    )
    return None
