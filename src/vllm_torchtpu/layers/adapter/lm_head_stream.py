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
"""bf16 LM head calls of few rows on the streaming Pallas kernel
(``kernels/lm_head_stream.py``, ``TPU_LM_HEAD_STREAM``), for models that opt
in with a true ``stream_lm_head`` class attribute.

The weight and its values are unchanged: only the matmul that reads it is
replaced, for calls of at most ``kernel.MAX_ROWS`` rows whose weight tile fits
VMEM (rows are static per compiled bucket, so each bucket takes one path).

`arm_all_to_all` (TPU_LM_HEAD_STREAM_A2A) adds the kernel with the split
verify head's row-block all-to-all fused in (`logit_rows_all_to_all`); a call
of it held to another call's weight tile may exceed ``kernel.MAX_ROWS`` while
its buffers fit VMEM."""

import dataclasses
import faulthandler
import math

import jax
import numpy as np
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.kernels import lm_head_stream as kernel
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _make_logits_op(bv: int):
    """The streaming kernel at weight tile ``bv`` as a torch op: a jax_op
    takes array arguments only, so each tile size is its own op."""

    def logits(x: jax.Array, w: jax.Array) -> jax.Array:
        return kernel.lm_head_logits(x, w, bv)

    op = pallas.jax_op(f"pallas::lm_head_stream_{bv}", logits)
    op.register_fake(
        lambda x, w: torch.empty(
            (x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device
        )
    )
    return op


# Registered at import: Dynamo cannot trace a registration inside a forward.
_LOGITS_OPS = {bv: _make_logits_op(bv) for bv in kernel.BLOCKS_V}


def _make_a2a_op(mesh, bv: int):
    """`kernel.lm_head_logits_all_to_all` at weight tile ``bv`` as a torch op
    over ``mesh`` (x, the weight shard and the mesh index sharded over it)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce

    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 3
    sharded = jax.shard_map(
        lambda x, w, rank: kernel.lm_head_logits_all_to_all(
            x, w, rank.reshape(1), bv, n=n, collective_id=tp_all_reduce.COLLECTIVE_ID
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, w: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, w, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, p)) for a, p in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::lm_head_stream_a2a_{bv}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda x, w, rank: x.new_empty(
            (n, x.shape[0] // n, kernel.a2a_padded_vocab(w.shape[0], bv))
        )
    )
    return op


def logit_rows_all_to_all(
    head: torch.nn.Module,
    x: torch.Tensor,
    pad_lanes: bool = False,
    tile_rows: int | None = None,
) -> torch.Tensor | None:
    """``[n, rows / n, shard]``: block ``s`` is TP rank ``s``'s LM head shard
    logits of this rank's row block of ``x [rows, hidden]``, as the head and
    then an all-to-all of its ``[n, rows / n, shard]`` output give them, from
    the fused kernel (`arm_all_to_all`); `pad_lanes`: the shard padded to a
    multiple of 128 columns with 0. `tile_rows`: at the weight tile a
    ``tile_rows``-row head call takes (a logit's rounding depends on the
    tile). None when it is not armed or the call does not fit it (a static
    shape test: the caller takes that path)."""
    bv = all_to_all_tile(head, x.shape[0], x, tile_rows)
    if bv is None:
        return None
    a2a = head.quant_method.a2a
    out = a2a.ops[bv](x.contiguous(), head.weight, a2a.rank)
    vocab = head.weight.shape[0]
    return out[..., : -(-vocab // 128) * 128 if pad_lanes else vocab]


def all_to_all_tile(
    head: torch.nn.Module,
    rows: int,
    x: torch.Tensor,
    tile_rows: int | None = None,
) -> int | None:
    """The weight tile `logit_rows_all_to_all` runs ``rows`` rows of ``x``'s
    dtype at, or None when it does not take them."""
    method = head.__dict__.get("quant_method")
    if not isinstance(method, StreamLMHeadMethod):
        return None
    if method.a2a is None or rows % method.a2a.n:
        return None
    out_rows = kernel.a2a_out_rows(rows)
    if tile_rows is None:
        return method.block(rows, x, head.weight, out_rows)
    bv = method.block(tile_rows, x, head.weight)
    if bv is None or not method.fits(rows, x, head.weight, bv, out_rows):
        return None
    return bv


@dataclasses.dataclass(frozen=True)
class _AllToAll:
    """The fused LM head + all-to-all ops (`_make_a2a_op`), one per weight
    tile, over the Pallas all-reduce's mesh."""

    ops: dict
    rank: torch.Tensor  # this rank's mesh index, int32 [1, 1]
    n: int


class StreamLMHeadMethod(UnquantizedEmbeddingMethod):
    """`UnquantizedEmbeddingMethod` whose few-row applies stream the weight."""

    def __init__(self, vmem_budget: int):
        super().__init__()
        self.vmem_budget = vmem_budget
        self.a2a: _AllToAll | None = None

    def block(
        self,
        rows: int,
        x: torch.Tensor,
        weight: torch.Tensor,
        out_rows: int | None = None,
    ) -> int | None:
        """The weight tile of a ``rows``-row call, or None when the call keeps
        the XLA matmul (too many rows, not bf16, or no tile fits VMEM)."""
        if not (
            0 < rows <= kernel.MAX_ROWS
            and x.dtype == weight.dtype == torch.bfloat16
        ):
            return None
        return kernel.block_v(rows, weight.shape[1], self.vmem_budget, out_rows)

    def fits(
        self,
        rows: int,
        x: torch.Tensor,
        weight: torch.Tensor,
        bv: int,
        out_rows: int,
    ) -> bool:
        """Whether a ``rows``-row call runs at weight tile ``bv``: its
        buffers fit VMEM. No `kernel.MAX_ROWS` cap: that is where the plain
        head's XLA matmul wins, while a call held to another call's tile
        (`logit_rows_all_to_all`'s ``tile_rows``) keeps the kernel for the
        all-to-all fused into it."""
        return (
            rows > 0
            and x.dtype == weight.dtype == torch.bfloat16
            and kernel.tile_fits(rows, weight.shape[1], bv, self.vmem_budget, out_rows)
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = math.prod(x.shape[:-1])
        bv = self.block(rows, x, layer.weight)
        if bv is None:
            return super().apply(layer, x, bias)
        out = _LOGITS_OPS[bv](x.reshape(rows, x.shape[-1]), layer.weight)
        out = out.reshape(*x.shape[:-1], layer.weight.shape[0])
        return out if bias is None else out + bias


def _language_model(model: torch.nn.Module) -> torch.nn.Module:
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    if isinstance(model, SupportsMultiModal):
        return model.get_language_model()
    return model


def _class_flag(obj: object, name: str) -> bool:
    for cls in type(obj).__mro__:
        if name in cls.__dict__:
            return bool(cls.__dict__[name])
    return bool(obj.__dict__.get(name, False))


def arm(model: torch.nn.Module) -> bool:
    """Put the target's LM head (the draft shares the module) on the
    streaming method. Returns whether it was armed."""
    lm = _language_model(model)
    if not _class_flag(lm, "stream_lm_head"):
        return False
    head = lm._modules.get("lm_head")
    method = None if head is None else head.__dict__.get("quant_method")
    if type(method) is not UnquantizedEmbeddingMethod:
        logger.info(
            "TPU_LM_HEAD_STREAM: not armed, the LM head uses %s",
            type(method).__name__,
        )
        return False
    budget = kernel.vmem_budget()
    head.quant_method = StreamLMHeadMethod(budget)
    logger.info(
        "TPU_LM_HEAD_STREAM=1: LM head shard %s streamed by the Pallas kernel "
        "for calls of at most %d rows (VMEM budget %d MiB)",
        tuple(head.weight.shape),
        kernel.MAX_ROWS,
        budget >> 20,
    )
    return True


# The verify head's row counts the self-test runs (c32 and c128 buckets).
_A2A_SELFTEST_ROWS = (8, 16, 32, 64, 128)
# A wrong rank or mesh hangs the kernel's barrier: dump every stack and exit.
_A2A_SELFTEST_TIMEOUT_S = 300


def _a2a_refusal(model: torch.nn.Module, armed) -> str | None:
    lm = _language_model(model)
    head = lm._modules.get("lm_head")
    proc = lm._modules.get("logits_processor")
    if head is None or not isinstance(
        head.__dict__.get("quant_method"), StreamLMHeadMethod
    ):
        return "the LM head is not streamed (TPU_LM_HEAD_STREAM)"
    if armed is None or armed.a2a_op is None:
        return "the Pallas TP all-to-all is not armed (TPU_TP_PALLAS_SMALL_ALL_GATHER)"
    if not any("compute_logits_shard" in c.__dict__ for c in type(model).__mro__):
        return "the model has no compute_logits_shard"
    if head.bias is not None:
        return "the LM head has a bias"
    if proc is None or proc.soft_cap is not None or proc.scale != 1.0:
        return "the logits processor transforms the head's output"
    if proc.logits_as_input:
        return "the logits processor takes logits as input"
    # LogitsProcessor._apply_head calls quant_method.apply only when
    # head_dtype is unset or equals the activation (= weight) dtype.
    head_dtype = proc.__dict__.get("head_dtype")
    if head_dtype not in (None, head.weight.dtype):
        return f"the logits processor sets head_dtype {head_dtype}"
    return None


def _a2a_selftest(model, head, tp, device) -> bool:
    """The fused op against `compute_logits_shard` and an all-to-all of its
    row blocks, bit for bit, on random rows and the real weight shard."""
    from torch.distributed import _functional_collectives as funcol

    n, (vocab, hidden) = tp.world_size, head.weight.shape
    rng = np.random.default_rng(1234 + tp.rank_in_group)
    ok = True
    faulthandler.dump_traceback_later(_A2A_SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows in _A2A_SELFTEST_ROWS:
            x = torch.from_numpy(rng.standard_normal((rows, hidden), np.float32))
            x = x.to(torch.bfloat16).to(device)
            got = logit_rows_all_to_all(head, x, pad_lanes=True)
            if got is None:  # this row count keeps the unfused path
                continue
            shard = model.compute_logits_shard(x)
            ref = funcol.all_to_all_single(
                shard.reshape(n, rows // n, vocab).contiguous(),
                None,
                None,
                tp.device_group,
            )
            if isinstance(ref, funcol.AsyncCollectiveTensor):
                ref = funcol.wait_tensor(ref)
            got = got.cpu().view(torch.int16).numpy()
            ref = ref.cpu().view(torch.int16).numpy()
            ok = (
                ok
                and np.array_equal(got[..., :vocab], ref)
                and not got[..., vocab:].any()
            )
    finally:
        faulthandler.cancel_dump_traceback_later()
    return bool(ok)


def arm_all_to_all(model: torch.nn.Module, device: torch.device) -> bool:
    """TPU_LM_HEAD_STREAM_A2A: give the streamed LM head the fused head +
    all-to-all ops over the Pallas all-reduce's mesh (run after
    `pallas_all_reduce.arm`). Collective over the TP group: every rank arms
    or none does (a refusal is logged); raises when the self-test fails."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce

    tp = get_tp_group()
    if tp.world_size == 1:
        return False
    armed = pallas_all_reduce.armed_for(tp.ranks)
    refusals = [None] * tp.world_size
    torch.distributed.all_gather_object(
        refusals, _a2a_refusal(model, armed), group=tp.cpu_group
    )
    if any(refusals):
        logger.info("TPU_LM_HEAD_STREAM_A2A: not armed: %s", refusals)
        return False
    lm = _language_model(model)
    head = lm.lm_head
    head.quant_method.a2a = _AllToAll(
        {bv: _make_a2a_op(armed.mesh, bv) for bv in kernel.BLOCKS_V},
        armed.rank,
        int(armed.mesh.size),
    )
    ok = [None] * tp.world_size
    torch.distributed.all_gather_object(
        ok, _a2a_selftest(model, head, tp, device), group=tp.cpu_group
    )
    if not all(ok):
        raise RuntimeError(f"lm_head_stream_a2a: self-test failed: {ok}")
    logger.info(
        "TPU_LM_HEAD_STREAM_A2A=1: the verify head's LM head and row-block "
        "all-to-all run as one kernel; self-test at %s rows passed",
        _A2A_SELFTEST_ROWS,
    )
    return True
