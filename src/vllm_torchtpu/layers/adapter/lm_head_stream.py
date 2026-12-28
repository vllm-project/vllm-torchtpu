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
replaced, for calls whose rows fit the kernel (`kernel.fits`; rows are static
per compiled bucket, so each bucket takes one path).

`arm_all_to_all` (TPU_LM_HEAD_STREAM_A2A) adds the kernel with the split
verify head's row-block all-to-all fused in (`verify_rows_all_to_all`), and
its all-gather form for the gathered logits (`selected_logits_all_gather`)."""

import dataclasses
import faulthandler
import math
from typing import Any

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


def _logits(x: jax.Array, w: jax.Array) -> jax.Array:
    return kernel.lm_head_logits(x, w)


# Registered at import: Dynamo cannot trace a registration inside a forward.
_LOGITS_OP = pallas.jax_op("pallas::lm_head_stream", _logits)
_LOGITS_OP.register_fake(
    lambda x, w: torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
)


def _make_a2a_op(mesh, gather: bool):
    """`kernel.lm_head_logits_all_to_all` (``gather``: its all-gather form)
    as a torch op over ``mesh`` (the rows, the weight shard and the mesh index
    sharded over it)."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 3
    sharded = jax.shard_map(
        lambda x, w, rank: kernel.lm_head_logits_all_to_all(
            x, w, rank.reshape(1), n, gather=gather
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
        f"pallas::lm_head_stream_{'ag' if gather else 'a2a'}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    blocks = 1 if gather else n
    op.register_fake(
        lambda x, w, rank: x.new_empty(
            (n, x.shape[0] // blocks, kernel.padded_vocab(w.shape[0]))
        )
    )
    return op


@dataclasses.dataclass(frozen=True)
class _AllToAll:
    """The fused LM head + all-to-all and + all-gather ops over the Pallas
    all-reduce's mesh (None: that form is not armed)."""

    op: Any
    gather_op: Any
    rank: torch.Tensor  # this rank's mesh index (= its TP rank), int32 [1, 1]
    n: int


def selected_logits_all_gather(
    head: torch.nn.Module, x: torch.Tensor
) -> torch.Tensor | None:
    """``[n, rows, padded shard]``: block ``s`` is TP rank ``s``'s LM head
    shard logits of every row of ``x [rows, hidden]`` (columns past the
    shard are 0), from the fused kernel's all-gather form (`arm_all_to_all`):
    what the streamed head and an all-gather of its output give (last-bit
    differences above `kernel.MAX_ROWS` rows, as in
    `verify_rows_all_to_all`). None when it is not
    armed or the call does not fit it (a static shape test: the caller keeps
    the unfused head and gather)."""
    method = getattr(head, "quant_method", None)
    a2a = getattr(method, "a2a", None)
    if (
        a2a is None
        or a2a.gather_op is None
        or not method.fuses(x.shape[0], x, head.weight)
    ):
        return None
    return a2a.gather_op(x.contiguous(), head.weight, a2a.rank)


def _language_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.get_language_model() if hasattr(model, "get_language_model") else model


def _class_flag(obj: object, name: str) -> bool:
    for cls in type(obj).__mro__:
        if name in cls.__dict__:
            return bool(cls.__dict__[name])
    return bool(getattr(obj, name, False))


class StreamLMHeadMethod(UnquantizedEmbeddingMethod):
    """`UnquantizedEmbeddingMethod` whose few-row applies stream the weight."""

    def __init__(self, vmem_budget: int):
        super().__init__()
        self.vmem_budget = vmem_budget
        self.a2a: _AllToAll | None = None

    def streams(self, rows: int, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Whether a ``rows``-row call takes the ring kernel (else the XLA
        matmul: too many rows, not bf16, or its buffers do not fit VMEM)."""
        return x.dtype == weight.dtype == torch.bfloat16 and kernel.fits(
            rows, weight.shape[1], weight.shape[0], self.vmem_budget
        )

    def fuses(self, rows: int, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Whether a ``rows``-row call takes the fused all-to-all / all-gather
        kernel."""
        return x.dtype == weight.dtype == torch.bfloat16 and kernel.fits_all_to_all(
            rows, weight.shape[1], weight.shape[0], self.vmem_budget
        )

    def block(
        self,
        rows: int,
        x: torch.Tensor,
        weight: torch.Tensor,
        out_rows: int | None = None,
    ) -> int | None:
        """Weight tile for `lm_head_logits_slots` (DSpark Markov layout), or
        None when the call does not fit."""
        if not (
            0 < rows <= kernel.SLOTS_MAX_ROWS
            and x.dtype == weight.dtype == torch.bfloat16
        ):
            return None
        return kernel.block_v(rows, weight.shape[1], self.vmem_budget, out_rows)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = math.prod(x.shape[:-1])
        if not self.streams(rows, x, layer.weight):
            return super().apply(layer, x, bias)
        out = _LOGITS_OP(x.reshape(rows, x.shape[-1]), layer.weight)
        out = out.reshape(*x.shape[:-1], layer.weight.shape[0])
        return out if bias is None else out + bias


def arm(model: torch.nn.Module) -> bool:
    """Put the target's LM head (a draft that shares the module with it
    included) on the streaming method. Returns whether it was armed."""
    lm = _language_model(model)
    if not _class_flag(lm, "stream_lm_head"):
        return False
    head = getattr(lm, "lm_head", None)
    method = getattr(head, "quant_method", None)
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


def verify_rows_all_to_all(
    head: torch.nn.Module, x: torch.Tensor
) -> torch.Tensor | None:
    """``[n, rows / n, padded shard]``: block ``s`` is TP rank ``s``'s LM
    head shard logits of this rank's row block of ``x [rows, hidden]``
    (block ``d`` goes to TP rank ``d``; columns past the shard are 0), from
    the fused kernel (`arm_all_to_all`): what the streamed head and an
    all-to-all of its ``[n, rows / n, shard]`` output give (above
    `kernel.MAX_ROWS` rows the unfused head is XLA's matmul: last-bit
    differences).
    None when it is not armed or the call does not fit it (a static shape
    test: the caller keeps the unfused head and all-to-all)."""
    method = getattr(head, "quant_method", None)
    a2a = getattr(method, "a2a", None)
    rows = x.shape[0]
    if (
        a2a is None
        or a2a.op is None
        or rows % a2a.n
        or not method.fuses(rows, x, head.weight)
    ):
        return None
    return a2a.op(x.contiguous(), head.weight, a2a.rank)


def logit_rows_all_to_all(
    head: torch.nn.Module, x: torch.Tensor, pad_lanes: bool = False
) -> torch.Tensor | None:
    """`verify_rows_all_to_all` sliced to ``vocab`` (or 128-lane padded when
    ``pad_lanes`` is True), for callers expecting exact shard/lane widths."""
    out = verify_rows_all_to_all(head, x)
    if out is None:
        return None
    vocab = head.weight.shape[0]
    return out[..., : -(-vocab // 128) * 128 if pad_lanes else vocab]


def _a2a_refusal(model: torch.nn.Module, armed) -> str | None:
    lm = _language_model(model)
    head = getattr(lm, "lm_head", None)
    proc = getattr(lm, "logits_processor", None)
    if not isinstance(getattr(head, "quant_method", None), StreamLMHeadMethod):
        return "the LM head is not streamed (TPU_LM_HEAD_STREAM)"
    if armed is None:
        return "the Pallas TP all-reduce is not armed for the TP group"
    if not armed.rank_ordered:
        return "the Pallas mesh order is not the TP rank order"
    if not hasattr(model, "compute_logits_shard"):
        return "the model has no compute_logits_shard"
    if head.bias is not None:
        return "the LM head has a bias"
    if proc is None or proc.soft_cap is not None or proc.scale != 1.0:
        return "the logits processor transforms the head's output"
    if getattr(proc, "logits_as_input", False):
        return "the logits processor takes logits as input"
    # LogitsProcessor._apply_head calls quant_method.apply only when
    # head_dtype is unset or equals the activation (= weight) dtype.
    if getattr(proc, "head_dtype", None) not in (None, head.weight.dtype):
        return f"the logits processor sets head_dtype {proc.head_dtype}"
    return None


# Rows a rank sends per peer in the self-test: the served split verify head's
# blocks (target + bonus rows per rank at buckets 32 / 48 / 64 / 96).
_A2A_SELFTEST_BLOCKS = (5, 7, 9, 14)
# Rows the all-gather form's self-test runs (the unsplit verify head at the
# 16-token bucket; a bonus-row count).
_AG_SELFTEST_ROWS = (16, 8)
# A wrong rank or mesh hangs the kernel's barrier: dump every stack and exit.
_A2A_SELFTEST_TIMEOUT_S = 300


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(
        np.array_equal(
            a.cpu().view(torch.int16).numpy(), b.cpu().view(torch.int16).numpy()
        )
    )


def _a2a_selftest(model, head, tp, device) -> tuple[bool, dict[bool, int]]:
    """Both fused ops against `compute_logits_shard` of the same rows inside
    a larger call (so a row's logits must not depend on the call's other
    rows, as the unfused head computes every row at once) and an all-to-all
    of the row blocks or an all-gather, bit for bit, on random rows and the
    real weight. Returns (all equal, cases compared per form, keyed by
    ``gather``): a case whose reference call would not stream (XLA's matmul,
    other bits) is not compared."""
    from torch.distributed import _functional_collectives as funcol

    n, (vocab, hidden) = tp.world_size, head.weight.shape
    rng = np.random.default_rng(1234 + tp.rank_in_group)
    cases = [(n * rpr, rpr, False) for rpr in _A2A_SELFTEST_BLOCKS]
    cases += [(rows, rows, True) for rows in _AG_SELFTEST_ROWS]
    ok, checked = True, {False: 0, True: 0}
    faulthandler.dump_traceback_later(_A2A_SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows, rpr, gather in cases:
            both = torch.from_numpy(rng.standard_normal((2 * rows, hidden), np.float32))
            both = both.to(torch.bfloat16).to(device)
            if not head.quant_method.streams(2 * rows, both, head.weight):
                continue
            x = both[rows:]
            fused = selected_logits_all_gather if gather else verify_rows_all_to_all
            got = fused(head, x)
            if got is None:  # this row count keeps the unfused path
                continue
            shard = model.compute_logits_shard(both)[rows:].contiguous()
            if gather:
                ref = funcol.all_gather_tensor(shard, 0, tp.device_group)
            else:
                ref = funcol.all_to_all_single(
                    shard.view(n, rpr, vocab), None, None, tp.device_group
                )
            if isinstance(ref, funcol.AsyncCollectiveTensor):
                ref = funcol.wait_tensor(ref)
            ok = (
                ok
                and _bitwise_equal(got[..., :vocab], ref.view(n, rpr, vocab))
                and not got[..., vocab:].any().item()
            )
            checked[gather] += 1
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok, checked


def arm_all_to_all(model: torch.nn.Module, device: torch.device) -> bool:
    """TPU_LM_HEAD_STREAM_A2A: give the streamed LM head the fused head +
    all-to-all and head + all-gather ops over the Pallas all-reduce's mesh
    (run after `pallas_all_reduce.arm`). Collective over the TP group: every
    rank arms or none does (a refusal is logged); raises when the self-test
    fails."""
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
    head = _language_model(model).lm_head
    method = head.quant_method
    method.a2a = _AllToAll(
        _make_a2a_op(armed.mesh, gather=False),
        _make_a2a_op(armed.mesh, gather=True),
        armed.rank,
        int(armed.mesh.size),
    )
    results = [None] * tp.world_size
    torch.distributed.all_gather_object(
        results, _a2a_selftest(model, head, tp, device), group=tp.cpu_group
    )
    if not all(ok for ok, _ in results):
        raise RuntimeError(f"TPU_LM_HEAD_STREAM_A2A: self-test failed: {results}")
    # A form no case checked on some rank stays unarmed (its calls keep the
    # unfused path).
    tested = {g: all(checked[g] for _, checked in results) for g in (False, True)}
    if not any(tested.values()):
        method.a2a = None
        logger.info(
            "TPU_LM_HEAD_STREAM_A2A: not armed: no self-test case streams at "
            "this shard (%s)",
            results,
        )
        return False
    method.a2a = dataclasses.replace(
        method.a2a,
        op=method.a2a.op if tested[False] else None,
        gather_op=method.a2a.gather_op if tested[True] else None,
    )
    logger.info(
        "TPU_LM_HEAD_STREAM_A2A=1: inside the streamed LM head over %d ranks: "
        "the split verify head's all-to-all %s, the selected logits' "
        "all-gather %s",
        int(armed.mesh.size),
        "armed" if tested[False] else "not armed (untested)",
        "armed" if tested[True] else "not armed (untested)",
    )
    return True
