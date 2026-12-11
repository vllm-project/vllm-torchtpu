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
"""Arms the TP all-reduce of small tensors on kernels/collectives/small_all_reduce.

With TPU_SMALL_ALL_REDUCE_MAX_BYTES > 0, `TPUModelRunner.load_model` arms one
op per process (`prebuild_small_all_reduce`, outside Dynamo: it runs
collectives), and `TpuDeviceCommunicator.all_reduce` hands it every 2-D bf16
all-reduce over the armed group whose hidden size the kernel splits. The op is
one exported JAX program for every row count: at most max_bytes per device
runs the Pallas kernel, anything larger a psum, and that choice is made on the
static shape inside the program, so a trace with a symbolic token count still
picks per bucket. Every rank must arm alike (a rank that does not would leave
its peers in the kernel's barrier), so the ranks agree on a refusal reason and
run a self-test on exact sums before the op is used.

The op runs on the EP mesh (`build_ep_mesh`) when expert parallelism is on, so
the TP group must then be the EP group, as kernels/experimental/moe_tp_decode
needs; with EP off it runs on a mesh over the TP group (`build_group_mesh`).
Either way the TP group must span the whole world.

With TPU_SMALL_ALL_REDUCE_NORM_LINEAR, arming also builds the ops of
kernels/collectives/all_reduce_fp8_stream (the all-reduce, residual add,
RMSNorm and an FP8 weight-streaming linear in one call, optionally after the
row-parallel FP8 linear whose output is all-reduced) for each RMSNorm epsilon
a model asked for while it was built (`request_norm_linear`); a decoder layer
calls them through `all_reduce_norm_linear`. A gated MLP call can return its
output as the all-reduce's first round (`parts`), reduced by the next call,
or (`tail`) finish that all-reduce and run the next layer's first call itself.
"""

import faulthandler
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::small_all_reduce"
NORM_LINEAR_OP_NAME = "pallas::small_all_reduce_norm_linear"
# A wrong rank or mesh hangs the self-test in the barrier: dump every stack and
# exit instead.
SELFTEST_TIMEOUT_S = 300


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    n: int
    rank: torch.Tensor  # int32 [1]: this process's mesh index
    # (epsilon, gated MLP, front linear, parts, tail linear) -> op, for
    # TPU_SMALL_ALL_REDUCE_NORM_LINEAR.
    norm_linear: dict[tuple[float, bool, bool, bool, bool], Any] | None = None


_ARMED: _Armed | None = None
_REFUSED: str | None = None
_NORM_LINEAR_EPS: set[float] = set()


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.dcp import get_dcp_world_size
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group
    from vllm_torchtpu.distributed.pcp import get_pcp_world_size

    tp = parallel_state.get_tp_group()
    if tp.world_size == 1:
        return "the TP group has one device"
    ep = get_ep_group()
    tp_ranks = tuple(int(r) for r in tp.ranks)
    if ep is None and (get_pcp_world_size() > 1 or get_dcp_world_size() > 1):
        # The TP-group mesh is in device-id order; a rank-ordered CP mesh in
        # the same program would conflict with it (ep_mesh._ep_mesh_order).
        return "expert parallelism is off and context parallelism is on"
    if ep is not None and tp_ranks != tuple(int(r) for r in ep.ranks):
        return f"the TP ranks {tp_ranks} are not the EP ranks {tuple(ep.ranks)}"
    if len(tp_ranks) != int(dist.get_world_size()):
        return "the TP group does not span the whole torch.distributed world"
    return None


def _gather(obj: Any) -> list[Any]:
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [obj]
    from vllm.distributed.parallel_state import get_world_group

    seen: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(seen, obj, group=get_world_group().cpu_group)
    return seen


def _agreed_reason(reason: str | None) -> str | None:
    """Refuse on every rank if one refuses."""
    seen = _gather(reason)
    refused = {r: why for r, why in enumerate(seen) if why is not None}
    if not refused:
        return None
    if len(refused) == len(seen) and len(set(refused.values())) == 1:
        return seen[0]
    return f"ranks disagree: {refused}"


def _build_op(mesh: Any, axis_name: str, max_bytes: int) -> Any:
    import functools

    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    n = int(mesh.shape[axis_name])
    body = functools.partial(
        kernel.all_reduce, axis_name=axis_name, n=n, max_bytes=max_bytes
    )
    spec = P(axis_name)
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    # PartitionSpecs, as other jax_op call sites pass them (torch_tpu's
    # annotation is narrower).
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, rank: torch.empty_like(x))
    return op


def _mesh_chips(mesh: Any, axis_name: str) -> tuple[int, ...] | None:
    """The chip of each rank of a 1-D mesh, if the devices report it.

    get_pallas_mesh's devices carry only ids, so the coordinates come from
    torch_tpu's attributes of every device of the job; None when one of the
    mesh's ids is not among them."""
    from torch_tpu._internal.distributed import tpu_distributed

    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    devices = list(mesh.devices.flat)
    if len(devices) != int(mesh.shape[axis_name]):
        return None
    by_id = {int(d.id): d for d in tpu_distributed.global_device_attributes()}
    attrs = [by_id.get(int(d.id)) for d in devices]
    if None in attrs:
        return None
    return kernel.device_chips(attrs)


def _build_norm_linear_op(
    mesh: Any,
    axis_name: str,
    eps: float,
    gated: bool,
    front: bool,
    parts: bool,
    tail: bool,
    index: int,
    chips: tuple[int, ...] | None,
) -> Any:
    import functools

    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.collectives import all_reduce_fp8_stream as kernel

    n = int(mesh.shape[axis_name])
    spec = P(axis_name)
    num_inputs = (8 if gated else 6) + (2 if front else 0) + (3 if tail else 0)
    call = functools.partial(
        kernel.all_reduce_norm_linear,
        n=n,
        eps=eps,
        out_parts=parts and gated,
        x_parts=parts and not gated,
        chips=chips,
    )

    def body(*args):
        if tail:
            return call(*args[:-3], tail=args[-3:])
        return call(*args)

    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * num_inputs,
        out_specs=(spec, spec),
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    def linear(
        x: jax.Array,
        residual: jax.Array,
        norm_w: jax.Array,
        rank: jax.Array,
        w1: jax.Array,
        s1: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(x, residual, norm_w, rank, w1, s1)

    def gated_mlp(
        x: jax.Array,
        residual: jax.Array,
        norm_w: jax.Array,
        rank: jax.Array,
        w1: jax.Array,
        s1: jax.Array,
        w2: jax.Array,
        s2: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(x, residual, norm_w, rank, w1, s1, w2, s2)

    # The front weight comes first, where the unfused layer reads it (before
    # the norm and MLP weights): every trace of a model must lift its
    # parameters in one order (shape_variants).
    def front_gated_mlp(
        x: jax.Array,
        wx: jax.Array,
        sx: jax.Array,
        residual: jax.Array,
        norm_w: jax.Array,
        rank: jax.Array,
        w1: jax.Array,
        s1: jax.Array,
        w2: jax.Array,
        s2: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(x, residual, norm_w, rank, w1, s1, w2, s2, wx, sx)

    # The tail's weights come last, where the next layer reads them.
    def front_gated_mlp_tail(
        x: jax.Array,
        wx: jax.Array,
        sx: jax.Array,
        residual: jax.Array,
        norm_w: jax.Array,
        rank: jax.Array,
        w1: jax.Array,
        s1: jax.Array,
        w2: jax.Array,
        s2: jax.Array,
        norm_w3: jax.Array,
        w3: jax.Array,
        s3: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(
            x, residual, norm_w, rank, w1, s1, w2, s2, wx, sx, norm_w3, w3, s3
        )

    def gated_mlp_tail(
        x: jax.Array,
        residual: jax.Array,
        norm_w: jax.Array,
        rank: jax.Array,
        w1: jax.Array,
        s1: jax.Array,
        w2: jax.Array,
        s2: jax.Array,
        norm_w3: jax.Array,
        w3: jax.Array,
        s3: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(x, residual, norm_w, rank, w1, s1, w2, s2, norm_w3, w3, s3)

    assert gated or not (front or tail), "front and tail linears need a gated MLP"
    assert parts or not tail, "a tail linear finishes a parts all-reduce"
    if front:
        kind, fn = "front_gated_mlp", front_gated_mlp_tail if tail else front_gated_mlp
    elif tail:
        kind, fn = "gated_mlp", gated_mlp_tail
    else:
        kind, fn = ("gated_mlp", gated_mlp) if gated else ("linear", linear)
    if parts:
        kind += "_parts"
    if tail:
        kind += "_tail"
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"{NORM_LINEAR_OP_NAME}_{kind}_{index}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * num_inputs,
        output_partition_specs=(spec, spec),
    )

    def fake(x, *args):
        if front:
            args = args[2:]
        residual, _, _, w1, _, *rest = args
        out_features = (rest[3] if tail else rest[0] if rest else w1).shape[1]
        return x.new_empty((x.shape[0], out_features)), torch.empty_like(residual)

    op.register_fake(fake)
    return op


def request_norm_linear(eps: float) -> None:
    """Asks `prebuild_small_all_reduce` to build the all-reduce + residual add
    + RMSNorm + FP8 linear ops for this RMSNorm epsilon, when
    TPU_SMALL_ALL_REDUCE_NORM_LINEAR is set. Call while the model is built:
    the ops are built with the all-reduce's, outside Dynamo."""
    if envs.TPU_SMALL_ALL_REDUCE_NORM_LINEAR:
        _NORM_LINEAR_EPS.add(float(eps))


@torch.compiler.assume_constant_result
def norm_linear_supported(
    ranks: tuple[int, ...],
    eps: float,
    hidden: int,
    n1: int,
    n2: int | None = None,
    kx: int | None = None,
    parts: bool = False,
    n3: int | None = None,
) -> bool:
    """Whether `all_reduce_norm_linear` takes every decode bucket (up to
    fp8_stream.MAX_ROWS rows) of an all-reduce over `ranks` of width
    `hidden`, into an [hidden, n1] FP8 linear or, given n2, a gated MLP,
    after (given kx) a front [kx, hidden] FP8 linear, with (given parts) the
    gated MLP's output returned as, or the linear's input taken as, the next
    all-reduce's first round, or (given n3 too) reduced in the call and fed
    to a tail [hidden, n3] FP8 linear: the largest bucket must be one the
    plain op would also run on the kernel (at most
    TPU_SMALL_ALL_REDUCE_MAX_BYTES). Evaluated eagerly under Dynamo: the
    kernel's checks read the TPU info."""
    from vllm_torchtpu.kernels.collectives import all_reduce_fp8_stream as kernel
    from vllm_torchtpu.kernels.quantized_matmul import fp8_stream

    armed = _ARMED
    return (
        armed is not None
        and armed.norm_linear is not None
        and (float(eps), n2 is not None, kx is not None, parts, n3 is not None)
        in armed.norm_linear
        and ranks == armed.ranks
        and fp8_stream.MAX_ROWS * hidden * 2 <= envs.TPU_SMALL_ALL_REDUCE_MAX_BYTES
        and all(
            kernel.supports(
                armed.n, m, hidden, n1, n2, kx, parts and n2 is not None, n3
            )
            for m in (1, fp8_stream.MAX_ROWS)
        )
    )


def all_reduce_norm_linear(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor | None = None,
    s2: torch.Tensor | None = None,
    wx: torch.Tensor | None = None,
    sx: torch.Tensor | None = None,
    parts: bool = False,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(linear(rms_norm(residual + all_reduce(t))), residual + all_reduce(t))
    in one call, where t is x or, given the K-major front weight `wx`, the
    per-channel FP8 matmul of x by `wx` (the row-parallel linear before the
    all-reduce), and linear is the per-channel FP8 matmul by the K-major `w1`
    or, given `w2`, down(SiluAndMul(gate_up)). Given parts, a gated MLP's
    output is the next all-reduce's first round (kernel `out_parts`), which
    only a linear call given parts takes as x, or, given tail = (the next
    RMSNorm's weight, its K-major FP8 linear weight and scale), the call
    reduces itself and returns (linear3(rms_norm(r + u)), r + u), with r the
    residual it returns otherwise and u the all-reduced MLP output (kernel
    `tail`). Only for an all-reduce `norm_linear_supported` accepted, at most
    fp8_stream.MAX_ROWS rows."""
    armed = _ARMED
    assert armed is not None and armed.norm_linear is not None
    key = (float(eps), w2 is not None, wx is not None, parts, tail is not None)
    op = armed.norm_linear[key]
    front = () if wx is None else (wx, sx)
    weights = (w1, s1) if w2 is None else (w1, s1, w2, s2)
    return op(
        x.contiguous(),
        *front,
        residual.contiguous(),
        norm_weight,
        armed.rank,
        *weights,
        *(tail or ()),
    )


def selftest_inputs(n: int, m: int, h: int):
    """[n, m, h] f32 small integers whose partial and full sums are exact in
    bf16 and differ between rows, column chunks and ranks."""
    import numpy as np

    d = np.arange(n)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :] // 128
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)


def selftest_rows(max_bytes: int, h: int) -> list[int]:
    """Row counts that exercise the kernel (whole and padded row tiles) and,
    above max_bytes, the psum path."""
    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    tr = kernel.tile_rows()
    top = max(max_bytes // (h * 2), 1)
    rows = sorted({tr, max(tr // 2, 1), top, top + 1})
    return [m for m in rows if m >= 1]


def _selftest(
    armed: _Armed, mesh_index: int, device: torch.device, hidden_sizes: tuple[int, ...]
) -> list:
    """Run the op on exact sums for each self-test row count; returns this
    rank's failing (rows, hidden). Collective: every rank makes the same calls."""
    import numpy as np

    failures = []
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for h in hidden_sizes:
            for m in selftest_rows(envs.TPU_SMALL_ALL_REDUCE_MAX_BYTES, h):
                x = selftest_inputs(armed.n, m, h)
                mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
                out = armed.op(mine, armed.rank).to(torch.float32).cpu().numpy()
                if not np.array_equal(out, x.sum(0)):
                    failures.append((m, h))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return failures


def prebuild_small_all_reduce(
    device: torch.device, hidden_sizes: tuple[int, ...]
) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside
    Dynamo: it runs collectives. The self-test covers each of hidden_sizes
    (the model's all-reduced widths) that the kernel splits."""
    global _ARMED, _REFUSED
    max_bytes = envs.TPU_SMALL_ALL_REDUCE_MAX_BYTES
    if _ARMED is not None or _REFUSED is not None or max_bytes <= 0:
        return _ARMED is not None

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        build_group_mesh,
        ep_mesh_index,
        get_ep_group,
    )

    reason = _agreed_reason(_unsupported_world_reason())
    if reason is not None:
        _REFUSED = reason
        logger.warning(
            "TPU_SMALL_ALL_REDUCE_MAX_BYTES=%d is set, but the TP all-reduce "
            "keeps the group's collective: %s.",
            max_bytes,
            reason,
        )
        return False

    from vllm.distributed import parallel_state

    tp = parallel_state.get_tp_group()
    if get_ep_group() is None:
        mesh, mesh_index = build_group_mesh(tp, EP_AXIS_NAME)
    else:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        mesh_index = ep_mesh_index()
    assert mesh is not None and mesh_index is not None
    chips = _mesh_chips(mesh, EP_AXIS_NAME) if _NORM_LINEAR_EPS else None
    armed = _Armed(
        op=_build_op(mesh, EP_AXIS_NAME, max_bytes),
        ranks=tuple(int(r) for r in tp.ranks),
        n=int(mesh.shape[EP_AXIS_NAME]),
        rank=torch.tensor([mesh_index], dtype=torch.int32, device=device),
        norm_linear={
            (eps, gated, front, parts, tail): _build_norm_linear_op(
                mesh, EP_AXIS_NAME, eps, gated, front, parts, tail, i, chips
            )
            for i, eps in enumerate(sorted(_NORM_LINEAR_EPS))
            for gated, front in ((False, False), (True, False), (True, True))
            for parts in (False, True)
            for tail in ((False, True) if gated and parts else (False,))
        },
    )
    n = armed.n
    tested = tuple(sorted({int(h) for h in hidden_sizes if int(h) % (n * 128) == 0}))
    try:
        mine: Any = _selftest(armed, mesh_index, device, tested)
    except Exception as exc:  # noqa: BLE001 - refuse rather than crash the load
        # A compile error is the same on every rank, so no rank is left
        # waiting in the kernel.
        mine = f"{type(exc).__name__}: {str(exc)[:300]}"
    failures = _gather(mine)
    bad = {r: f for r, f in enumerate(failures) if f}
    if bad:
        _REFUSED = f"self-test failed: {bad}"
        logger.error(
            "TPU_SMALL_ALL_REDUCE_MAX_BYTES: the kernel's self-test failed on "
            "(rank: [(rows, hidden)]) %s; the TP all-reduce keeps the group's "
            "collective.",
            bad,
        )
        return False
    _ARMED = armed
    logger.info(
        "TP all-reduce of at most %d bytes per device runs on the small "
        "all-reduce kernel (%d ranks, mesh index %d, self-test passed for "
        "hidden sizes %s).",
        max_bytes,
        armed.n,
        mesh_index,
        tested,
    )
    if armed.norm_linear:
        from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

        logger.info(
            "TPU_SMALL_ALL_REDUCE_NORM_LINEAR: all-reduce + residual add + RMSNorm "
            "+ FP8 linear ops built for RMSNorm epsilons %s; the ranks' chips "
            "are %s, so their all-reduces gather %s.",
            sorted(_NORM_LINEAR_EPS),
            chips,
            "directly"
            if chips is None or kernel.chip_routes(chips) is None
            else "by chip",
        )
    return True


@torch.compiler.assume_constant_result
def _log_dispatch(hidden: int) -> None:
    """Trace-time log; takes no symbolic values."""
    logger.info_once(
        "TP all-reduce of hidden size %d dispatched to the small all-reduce op.",
        hidden,
    )


def _eligible(armed: _Armed, x: torch.Tensor) -> bool:
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    h = x.shape[-1]
    # The hidden size is static (only the token count is traced symbolic).
    if not isinstance(h, int):
        return False
    return h % (armed.n * 128) == 0


def maybe_small_all_reduce(
    ranks: Any,
    x: torch.Tensor,
    group_all_reduce: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor | None:
    """The all-reduce of x over `ranks` on the armed op, or None when it is
    not armed for that group or x is not a 2-D bf16 tensor with a hidden size
    the kernel splits (the op itself takes psum above max_bytes).

    Where a trace sees one bucket, a call above the cap returns
    `group_all_reduce` of x instead (keeping XLA's SparseCore offload and
    scheduling of it), with x passed through a select on the op's rank buffer:
    the traces of the two paths must lift the same graph inputs for
    shape_variants to hand buckets between them, and XLA folds the select away.
    """
    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if not _eligible(armed, x):
        return None
    if (
        shape_variants.can_branch_on_token_count()
        and x.shape[0] * x.shape[1] * x.element_size()
        > envs.TPU_SMALL_ALL_REDUCE_MAX_BYTES
    ):
        return group_all_reduce(torch.where(armed.rank >= 0, x, x))
    _log_dispatch(int(x.shape[-1]))
    return armed.op(x.contiguous(), armed.rank)
