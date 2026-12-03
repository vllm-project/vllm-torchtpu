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

Also the TPU all-gather for eager callers whose ranks do different work before
it, and the patch that installs it for vLLM's data-parallel vision models.
"""

from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)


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


def synchronized_all_gather(
    x: torch.Tensor, group: "GroupCoordinator", dim: int = -1
) -> torch.Tensor:
    """`group.all_gather` in a device program of its own.

    Under torch_tpu's DEFER_AND_FUSE eager mode, with
    TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS off as sitecustomize.py
    sets it, an eager collective is fused with the deferred ops that produced
    its input. When those ops differ across ranks, each rank's collective lands
    in a different device program and the ranks do not pair: one returns wrong
    data and another hangs.
    Materializing the input before the collective and the output right after
    it keeps the collective in an identical program on every rank, also on a
    rank that discards the output. Eager only: `synchronize_tensors` cannot be
    traced.
    """
    from vllm_torchtpu.utils import synchronize_tensors

    synchronize_tensors(x, wait=True)
    gathered = group.all_gather(x, dim=dim)
    synchronize_tensors(gathered, wait=True)
    return gathered


def isolated_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """`tensor_model_parallel_all_gather` through `synchronized_all_gather`,
    from a copy of `input_` in a buffer of its own shape.

    While compiling it is the plain all-gather: the compiler sequences the whole
    traced program, and `synchronize_tensors` is fatal under `fullgraph=True`.
    InternVL and Step3-VL reach vLLM's `run_dp_sharded_vision_model` from the
    `encoder_cudagraph_forward` that `MMEncoderManager` compiles.
    """
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

    from vllm_torchtpu.utils import fresh_buffer

    if torch.compiler.is_compiling():
        return tensor_model_parallel_all_gather(input_, dim=dim)
    return synchronized_all_gather(fresh_buffer(input_), get_tp_group(), dim=dim)


def _patch_vllm_dp_vision_all_gather() -> None:
    """Gather data-parallel vision encoder outputs in a program of their own.

    vLLM's run_dp_sharded_mrope_vision_model all-gathers each rank's encoder
    output right after rank-local work: ranks with images run the vision
    tower, ranks without only pad. Eagerly on TPU that collective would be
    fused into a different program on each rank and hang the engine (see
    `isolated_all_gather`). run_dp_sharded_vision_model gathers through the
    same module attribute, so it gets the isolated all-gather too.
    """
    import vllm.model_executor.models.vision as vision

    if vision.tensor_model_parallel_all_gather is not isolated_all_gather:
        vision.tensor_model_parallel_all_gather = isolated_all_gather
        logger.info(
            "Applied TPU patch: isolated all-gather for data-parallel vision encoders"
        )
