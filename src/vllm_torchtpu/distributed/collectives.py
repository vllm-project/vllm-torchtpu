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
"""Collectives over vLLM groups that their GroupCoordinator does not provide.

Also the eager collective helpers for callers whose ranks do different work
before them (`isolated_collective`, `isolated_all_gather`, `isolated_all_reduce`).
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch
import vllm.distributed as vllm_distributed

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


def all_to_all(x: torch.Tensor, group: "GroupCoordinator") -> torch.Tensor:
    """Block `d` of `x`'s leading axis goes to rank `d`; block `r` of the result
    came from rank `r`."""
    from torch.distributed import _functional_collectives as funcol

    out = funcol.all_to_all_single(x.contiguous(), None, None, group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


def quantized_all_gather(x: torch.Tensor, group: "GroupCoordinator") -> torch.Tensor:
    """All-gather `x` along its leading axis as per-row FP8 with float32 scales.

    Args:
        x: Activations this rank holds, rows on the leading axis.
        group: Group whose `all_gather` joins the ranks' rows.

    Returns:
        The gathered rows, restored to `x.dtype`.
    """
    # Lazy import: importing layers.core.quantization runs layers/__init__.py,
    # which loads cp_mla_attention -> distributed.collectives (import cycle).
    from vllm_torchtpu.layers.core.quantization import (  # noqa: PLC0415
        dequantize_tensor,
        quantize_tensor,
    )

    # Promote float16 to float32 before quantizing so small per-row scales do
    # not overflow 1.0 / scale to inf (turning zeros into NaN) or underflow.
    work_x = x.to(torch.float32) if x.dtype == torch.float16 else x
    quantized, scale = quantize_tensor(work_x, quant_dtype=torch.float8_e4m3fn, axis=-1)
    # The FP8 payload travels as int8, which every collective group carries.
    rows = group.all_gather(quantized.view(torch.int8), dim=0)
    scales = group.all_gather(scale, dim=0)
    return dequantize_tensor(
        rows.view(torch.float8_e4m3fn), scales, axis=-1, out_dtype=x.dtype
    )


def _as_words(x: torch.Tensor) -> torch.Tensor:
    """`x`'s elements as int32, one apiece, bit for bit."""
    if x.element_size() == 4:
        return x.view(torch.int32)
    narrow = {2: torch.int16, 1: torch.int8}.get(x.element_size())
    if narrow is None:
        raise TypeError(f"all_gather_packed cannot carry {x.dtype}")
    return x.view(narrow).to(torch.int32)


def _from_words(words: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of `_as_words` for elements of `dtype`."""
    if dtype.itemsize == 4:
        return words.view(dtype)
    return words.to({2: torch.int16, 1: torch.int8}[dtype.itemsize]).view(dtype)


def all_gather_packed(
    tensors: Sequence[torch.Tensor], group: "GroupCoordinator"
) -> list[torch.Tensor]:
    """All-gather tensors that share a leading axis in one collective.

    Every element crosses as one int32 word, so each tensor comes back with its
    own dtype and bits. A rank's words travel as one flat buffer: one
    collective's latency instead of one per tensor, and no lane padding of a
    narrow [rows, k] array in a tiled layout.

    Args:
        tensors: Tensors of 1-, 2- or 4-byte dtypes with the same leading size.
        group: Group whose `all_gather` joins the ranks' rows.

    Returns:
        Each tensor gathered along its leading axis, in the order given.
    """
    rows = tensors[0].shape[0]
    words = [_as_words(t.reshape(rows, -1)) for t in tensors]
    widths = [int(w.shape[1]) for w in words]
    packed = torch.cat(words, dim=1).reshape(-1)
    gathered = group.all_gather(packed, dim=0).view(-1, sum(widths))
    return [
        _from_words(part, t.dtype).reshape(-1, *t.shape[1:])
        for t, part in zip(tensors, gathered.split(widths, dim=1), strict=True)
    ]


def isolated_collective(
    input_: torch.Tensor,
    collective: Callable[[torch.Tensor], torch.Tensor],
    *,
    copy_input: bool = True,
) -> torch.Tensor:
    """Materialize an eager collective's input and output in their own program.

    Skips sync while compiling. See `docs/developers_guide/eager_collectives.md`.
    """
    if torch.compiler.is_compiling():
        return collective(input_)
    from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

    materialized = fresh_buffer(input_) if copy_input else input_
    synchronize_tensors(materialized, wait=True)
    output = collective(materialized)
    synchronize_tensors(output, wait=True)
    return output


def isolated_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """`tensor_model_parallel_all_gather` in a device program of its own."""
    return isolated_collective(
        input_,
        lambda x: vllm_distributed.tensor_model_parallel_all_gather(x, dim=dim),
    )


def isolated_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """`tensor_model_parallel_all_reduce` in a device program of its own."""
    return isolated_collective(
        input_,
        vllm_distributed.tensor_model_parallel_all_reduce,
    )
