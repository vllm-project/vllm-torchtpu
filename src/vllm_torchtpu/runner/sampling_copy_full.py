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
"""Full-length sampling-parameter copies in InputBatch
(VLLM_TPU_SAMPLING_COPY_FULL, default off; compile-ignored).

``InputBatch._make_sampling_metadata`` copies temperature, top_p and top_k
(and penalties when used) host -> device with
``copy_slice(cpu, dev, num_reqs)`` = ``dev[:num_reqs].copy_(cpu[:num_reqs])``
on every request add / remove. Under torch_tpu a write into a view compiles an
eager program keyed on the view's length (``copy__as_strided_inverse``), so a
new running-batch size compiles one at serving time. For 1-D buffers of equal
shape this copies the whole fixed-length buffer (a full overwrite: no view,
one layout), then returns the same ``dev[:num_reqs]`` view as before. Rows
below num_reqs are bitwise the same; rows past it are stale either way. Other
copies (the 2-D allowed-token mask) keep the stock slice copy.
"""

import functools

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import l6_fskip as _l6_fskip

logger = init_logger(__name__)

_MARK = "_q38_sampling_copy_full"


def make_copy_slice(original, full: bool):
    @functools.wraps(original)
    def copy_slice(
        from_tensor: torch.Tensor, to_tensor: torch.Tensor, length: int
    ) -> torch.Tensor:
        same_1d = (
            from_tensor.ndim == 1
            and to_tensor.ndim == 1
            and from_tensor.shape == to_tensor.shape
            and from_tensor.dtype == to_tensor.dtype
        )
        if full and same_1d:
            _l6_fskip.S.n += 1  # q38 L6 fskip (runner/l6_fskip.py)
            to_tensor.copy_(from_tensor, non_blocking=True)
            return to_tensor[:length]
        _l6_fskip.S.n += 1  # q38 L6 fskip: the original copy_slice may be vLLM's own (unmarked) helper
        return original(from_tensor, to_tensor, length)

    setattr(copy_slice, _MARK, True)
    return copy_slice


def _patch_module(mod, full: bool) -> bool:
    orig = getattr(mod, "copy_slice", None)
    if orig is None:
        return False
    if getattr(orig, _MARK, False):
        return True
    mod.copy_slice = make_copy_slice(orig, full)
    return True


def install() -> bool:
    """Patch InputBatch ``copy_slice`` (vendored and upstream, idempotent)."""
    full = envs.VLLM_TPU_SAMPLING_COPY_FULL
    if not full:
        return False
    patched = False
    try:
        from vllm_torchtpu.runner.vllm_v1.worker import (
            gpu_input_batch as vendored_gpu_input_batch,
        )

        patched |= _patch_module(vendored_gpu_input_batch, full)
    except ImportError:
        pass
    try:
        from vllm.v1.worker import gpu_input_batch as upstream_gpu_input_batch

        patched |= _patch_module(upstream_gpu_input_batch, full)
    except ImportError:
        pass
    if patched:
        logger.info(
            "InputBatch copy_slice patched (VLLM_TPU_SAMPLING_COPY_FULL=%s)",
            full,
        )
    return patched
