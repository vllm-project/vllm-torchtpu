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
"""Arms the TP group's decode-sized all-reduces on staged_tp32's kernel.

`TPUModelRunner.load_model` arms it once per process
(TPU_STAGED_TP32_COLLECTIVES); every rank makes the same decision. The op runs
on the EP mesh, so it needs the EP group to be the TP group and the whole
world, and that mesh to be the 32 TensorCores of a 2x2x4 slice. One torch op
serves every token bucket: inside the exported JAX function the row count is
static, and a partial of up to `MAX_ROWS` rows takes the staged kernel, any
other the XLA all-reduce (`lax.psum`) the group would have run. A second op
(`staged_all_reduce_tail`) runs a decode layer's post-attention tail as the
all-reduce's epilogue (kernels/post_attention_tail.py).
"""

import faulthandler
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::staged_tp32_all_reduce"
TAIL_OP_NAME = "pallas::staged_tp32_all_reduce_tail"
# bf16 [128, 8192] all-reduces in a Qwen3.8-2.4T decode step on a 2x2x4
# slice, us per call: XLA 53.6, staged 37.9.
MAX_ROWS = 128
# A wrong mesh or table hangs the kernel's barrier: dump every stack and exit.
SELFTEST_TIMEOUT_S = 300
_SELFTEST_ROWS = (16, 64, 128)


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    rank: torch.Tensor  # this rank's mesh index, int32 [1]
    mesh: Any
    table: np.ndarray  # staged_tp32.layout of the mesh


_ARMED: _Armed | None = None
# Arming runs at most once per engine.
_DONE = False
# Built ops by mesh device ids: ops registered under one name share a dispatch
# entry, so a later engine on the same mesh reuses its op.
_OPS: dict[tuple[int, ...], Any] = {}
# Built tail ops by (mesh device ids, norm epsilon), as `_OPS`.
_TAIL_OPS: dict[tuple[tuple[int, ...], float], Any] = {}
# The armed engine's tail ops by norm epsilon (`arm_tail`).
_ARMED_TAILS: dict[float, Any] = {}


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    tp = parallel_state.get_tp_group()
    ep = get_ep_group()
    if ep is None:
        return "expert parallelism is off (the op runs on the EP mesh)"
    if list(ep.ranks) != list(tp.ranks):
        return (
            f"the EP ranks {list(ep.ranks)} differ from the TP ranks {list(tp.ranks)}"
        )
    if int(tp.world_size) != int(dist.get_world_size()):
        return "the TP group does not span the whole torch.distributed world"
    return None


def _build_op(mesh: Any, axis: str, table: np.ndarray) -> Any:
    ids = tuple(int(d.id) for d in mesh.devices.flat)
    if ids in _OPS:
        return _OPS[ids]
    if _OPS:
        raise RuntimeError(
            f"{OP_NAME} is registered for devices {next(iter(_OPS))}, not {ids}"
        )
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels.collectives import staged_tp32

    def local(x: jax.Array, rank: jax.Array) -> jax.Array:
        if x.shape[0] <= MAX_ROWS and staged_tp32.all_reduce_fits(x.shape, x.dtype):
            return staged_tp32.all_reduce(x, jnp.asarray(table)[rank[0]])
        return lax.psum(x, axis)

    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x, rank: torch.empty_like(x))
    _OPS[ids] = op
    return op


def _selftest(op: Any, rank: torch.Tensor, n: int, index: int, hidden: int) -> bool:
    """All-reduces of integer partials whose sums are exact in bf16 and differ
    by rank, row and column block; whether this rank got every exact sum. Its
    hang watchdog replaces any faulthandler timer the process had set."""
    ok = True
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for m in _SELFTEST_ROWS:
            rows = np.arange(m)[:, None]
            cols = np.arange(hidden)[None, :] // 128
            parts = np.stack(
                [((d + 1) * 3 + rows * 5 + cols * 7) % 11 - 5 for d in range(n)]
            ).astype(np.float32)
            mine = torch.from_numpy(parts[index]).to(torch.bfloat16).to(rank.device)
            out = op(mine, rank).to(torch.float32).cpu().numpy()
            ok = ok and bool(np.array_equal(out, parts.sum(0)))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok


def prebuild_staged_all_reduce(device: torch.device, hidden_size: int) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside
    Dynamo, after the model loads: it runs collectives and the kernel."""
    global _ARMED, _DONE
    if _DONE:
        return _ARMED is not None
    _DONE = True
    if not envs.TPU_STAGED_TP32_COLLECTIVES:
        return False
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
        mesh_device_attributes,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import (
        _agreed_reason,
        _gather_reasons,
    )
    from vllm_torchtpu.kernels.collectives import staged_tp32

    reason = _agreed_reason(_unsupported_world_reason())
    mesh = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        assert mesh is not None  # the EP group exists
        # Every rank builds the same mesh, so they decide alike.
        reason = staged_tp32.unsupported_reason(mesh_device_attributes(mesh))
    if reason is None and not staged_tp32.all_reduce_fits(
        (MAX_ROWS, hidden_size), np.dtype("bfloat16")
    ):
        reason = f"hidden size {hidden_size} does not split into 32 column blocks"
    if reason is not None:
        logger.info_once("TP all-reduces stay on XLA's all-reduce: %s.", reason)
        return False
    assert mesh is not None
    table, _ = staged_tp32.layout(
        staged_tp32.device_coords(mesh_device_attributes(mesh))
    )
    index = ep_mesh_index()
    assert index is not None
    op = _build_op(mesh, EP_AXIS_NAME, table)
    rank = torch.tensor([index], dtype=torch.int32, device=device)
    ok = _selftest(op, rank, int(mesh.size), index, hidden_size)
    seen = _gather_reasons(None if ok else f"mesh index {index} got a wrong sum")
    if any(seen):
        raise RuntimeError(f"staged_all_reduce: the self-test failed: {seen}")
    tp = parallel_state.get_tp_group()
    _ARMED = _Armed(
        op=op,
        ranks=tuple(int(r) for r in tp.ranks),
        rank=rank,
        mesh=mesh,
        table=table,
    )
    logger.info_once(
        "TP all-reduces of up to %d bf16 rows run on staged_tp32 (stages %s); "
        "mesh index %d.",
        MAX_ROWS,
        staged_tp32.DEFAULT_STAGES,
        index,
    )
    return True


def reset() -> None:
    """Forget the armed op, so the next engine arms again (and refuses a mesh
    other than the one the op was registered for, `_build_op`)."""
    global _ARMED, _DONE
    _ARMED, _DONE = None, False
    _ARMED_TAILS.clear()


def staged_all_reduce(ranks: Any, x: torch.Tensor) -> torch.Tensor | None:
    """`x` all-reduced over the group of `ranks` by the armed op, or None
    when it is not armed for that group or `x` is not a bf16 [tokens, hidden]
    partial. Decided from dtype, hidden size and group only, so every bucket
    of a trace takes the same op; the op picks the kernel per bucket."""
    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] % (32 * 128):
        return None
    return armed.op(x, armed.rank)


def _build_tail_op(mesh: Any, axis: str, table: np.ndarray, eps: float) -> Any:
    ids = tuple(int(d.id) for d in mesh.devices.flat)
    key = (ids, float(eps))
    if key in _TAIL_OPS:
        return _TAIL_OPS[key]
    if any(k[0] != ids for k in _TAIL_OPS):
        raise RuntimeError(f"{TAIL_OP_NAME} is registered for other devices than {ids}")
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels import post_attention_tail

    def local(
        x: jax.Array,
        rank: jax.Array,
        residual: jax.Array,
        norm_weight: jax.Array,
        gate_weight: jax.Array,
        shared_gate_weight: jax.Array,
        padding: jax.Array,
    ) -> tuple[jax.Array, ...]:
        rows, hidden = x.shape
        if not post_attention_tail.fits(rows, hidden, gate_weight.shape[1]):
            # `tail_max_tokens` admits only buckets the kernel takes.
            raise ValueError(f"staged_all_reduce_tail: no kernel for {rows} rows")
        # Padding is the rows' suffix, the same on every rank (replicated).
        valid = rows - jnp.sum(padding[:rows].astype(jnp.int32), keepdims=True)
        return tuple(
            post_attention_tail.all_reduce_tail(
                x,
                jnp.asarray(table)[rank[0]],
                residual,
                norm_weight,
                gate_weight,
                shared_gate_weight.reshape(1, hidden),
                eps=eps,
                valid_rows=valid,
            )
        )

    specs = (P(axis),) * 3 + (P(),) * 3 + (P(axis),)
    out_specs = (P(axis),) * 4
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=specs, out_specs=out_specs, check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        x: jax.Array,
        rank: jax.Array,
        residual: jax.Array,
        norm_weight: jax.Array,
        gate_weight: jax.Array,
        shared_gate_weight: jax.Array,
        padding: jax.Array,
    ) -> tuple[jax.Array, ...]:
        return sharded(
            x, rank, residual, norm_weight, gate_weight, shared_gate_weight, padding
        )

    # The exact epsilon: ops registered under one name share a dispatch entry.
    name = f"{TAIL_OP_NAME}_eps{float(eps).hex()}".replace("-", "m").replace(".", "_")
    name = name.replace("+", "p")
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )

    def fake(x, rank, residual, norm_weight, gate_weight, sg_weight, padding):
        rows = x.shape[0]
        return (
            torch.empty_like(x),
            torch.empty_like(x),
            x.new_empty(rows, gate_weight.shape[1]),
            x.new_empty(rows, 128),
        )

    op.register_fake(fake)
    _TAIL_OPS[key] = op
    return op


def tail_max_tokens(hidden: int, experts: int) -> int:
    """The most replicated tokens (a multiple of the group size, up to
    `MAX_ROWS`) whose bucket `staged_all_reduce_tail` takes, or 0 when the
    staged all-reduce is not armed."""
    from vllm_torchtpu.kernels import post_attention_tail

    armed = _ARMED
    if armed is None:
        return 0
    group = len(armed.ranks)
    fit = [
        t
        for t in range(group, MAX_ROWS + 1, group)
        if post_attention_tail.fits(t, hidden, experts)
    ]
    return max(fit, default=0)


def arm_tail(
    eps: float,
    rows: int,
    gate_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
) -> None:
    """Build the tail op for norm epsilon `eps` and self-test it on `rows`
    replicated tokens (a bucket `tail_max_tokens` admits) with these weights
    (one layer's): integer partials and a zero residual must come out as
    their exact sum, and the norm, logits and gate within rounding of a host
    reference; with the rows past the first rows // 2 - 3 marked padding,
    the valid rows' sums still exact and every other row's either exact or
    zero (its lane skipped). Call on every rank, outside Dynamo, on an armed
    group; a failure raises."""
    armed = _ARMED
    if armed is None:
        raise RuntimeError("staged_all_reduce_tail: the staged all-reduce is not armed")
    if eps in _ARMED_TAILS:
        return
    from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
    from vllm_torchtpu.distributed.hier_reduce_scatter import _gather_reasons

    op = _build_tail_op(armed.mesh, EP_AXIS_NAME, armed.table, eps)
    n, index = len(armed.ranks), int(armed.rank.item())
    hidden = gate_weight.shape[0]
    cols = np.arange(hidden)[None, :] // 128
    parts = np.stack(
        [
            ((d + 1) * 3 + np.arange(rows)[:, None] * 5 + cols * 7) % 11 - 5
            for d in range(n)
        ]
    ).astype(np.float32)
    device = armed.rank.device
    mine = torch.from_numpy(parts[index]).to(torch.bfloat16).to(device)
    zeros = torch.zeros_like(mine)
    norm_weight = torch.zeros(hidden, dtype=torch.bfloat16, device=device)
    valid = max(1, rows // 2 - 3)
    padding = torch.arange(rows, device=device) >= valid
    wrong = None
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        got, got_padded = (
            [
                o.to(torch.float32).cpu().numpy()
                for o in op(
                    mine,
                    armed.rank,
                    zeros,
                    norm_weight,
                    gate_weight,
                    shared_gate_weight,
                    pad,
                )
            ]
            for pad in (torch.zeros_like(padding), padding)
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    total = parts.sum(0)
    tail_rows = got_padded[0][valid:]
    summed_or_zero = (tail_rows == total[valid:]).all(1) | (tail_rows == 0).all(1)
    normed = total / np.sqrt((total * total).mean(axis=1, keepdims=True) + eps)
    gate_w = gate_weight.to(torch.float32).cpu().numpy()
    sg_w = shared_gate_weight.to(torch.float32).cpu().numpy().reshape(hidden, 1)
    want = [normed @ gate_w, 1.0 / (1.0 + np.exp(-(normed @ sg_w)))]

    def far(a, b):  # beyond bf16 rounding of the inputs and outputs
        return not np.linalg.norm(a - b) <= 1e-2 * np.linalg.norm(b) + 1e-6

    if not np.array_equal(got[0], total):
        wrong = "a wrong sum"
    elif not (
        np.array_equal(got_padded[0][:valid], total[:valid]) and summed_or_zero.all()
    ):
        wrong = "a wrong sum of the valid rows"
    elif not all(np.isfinite(g).all() for g in got):
        wrong = "a non-finite output"
    elif far(got[1], normed) or far(got[2], want[0]) or far(got[3][:, :1], want[1]):
        wrong = "a wrong norm, router logits or shared gate"
    seen = _gather_reasons(wrong and f"mesh index {index} got {wrong}")
    if any(seen):
        raise RuntimeError(f"staged_all_reduce_tail: the self-test failed: {seen}")
    _ARMED_TAILS[eps] = op


def staged_all_reduce_tail(
    ranks: Any,
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    gate_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    padding: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """`x` all-reduced over the group of `ranks` with a decode layer's
    post-attention tail as the epilogue (`post_attention_tail.
    all_reduce_tail`): (residual + sum, its RMS norm, router logits, shared
    gate on every lane of [tokens, 128]). shared_gate_weight is the gate's
    [hidden, 1] or [1, hidden] weight (the same row either way: a linear to
    one output). padding: the tokens' bool mask, a suffix of padding rows,
    the same on every rank; only the exchange lanes holding valid rows run,
    the others' rows add a zero sum. The caller admits the bucket
    (`tail_max_tokens`) on a group armed for `eps` (`arm_tail`)."""
    armed = _ARMED
    op = _ARMED_TAILS.get(eps)
    if armed is None or op is None or tuple(int(r) for r in ranks) != armed.ranks:
        raise RuntimeError(
            f"staged_all_reduce_tail: not armed for this group, eps {eps}"
        )
    return op(
        x,
        armed.rank,
        residual,
        norm_weight,
        gate_weight,
        shared_gate_weight,
        padding,
    )
