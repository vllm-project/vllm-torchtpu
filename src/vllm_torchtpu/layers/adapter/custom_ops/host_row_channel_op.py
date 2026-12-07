# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Self-managed Host row prefetch channel and three-state prefetch tickets."""

from __future__ import annotations

import ctypes as ct
import itertools
import mmap
import time
import weakref
from dataclasses import dataclass
from functools import cache
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.kernels.host_row_channel import (
    DEFAULT_MAX_POLLS,
    PAGE_BYTES,
    PAGE_WORDS,
    ROW_BYTES,
    ROW_WORDS,
    STOPPED,
    align_page_words,
    await_h2d,
    extract_order_signal,
    issue_request,
    order_after,
    poll_and_start_h2d,
)

from ._host_row_native import (
    advise_hugepages,
    extract_pinned_host_ptr,
    load_host_row_library,
)

__all__ = [
    "HostRowChannel",
    "IssuedRowTicket",
    "TransferringRowTicket",
    "advise_hugepages",
    "load_host_row_library",
]

_SLOT_COUNTER = itertools.count(1)
_HOST_ARG_INDICES: dict[Any, tuple[int, ...]] = {}
_PINNED_MARKER_INSTALLED = False
_TPU_OPS_INITIALIZED = False


def _install_pinned_host_marker() -> None:
    global _PINNED_MARKER_INSTALLED
    if _PINNED_MARKER_INSTALLED:
        return
    from torch_tpu._internal.compile import _backend

    previous = _backend._mark_pinned_host_inputs

    def mark_channel_inputs(graph_module, example_inputs):
        previous(graph_module, example_inputs)
        placeholders = [n for n in graph_module.graph.nodes if n.op == "placeholder"]
        for node in graph_module.graph.nodes:
            for arg_idx in _HOST_ARG_INDICES.get(node.target, ()):
                arg = node.args[arg_idx]
                if arg not in placeholders:
                    raise ValueError(
                        "[HostRowChannel] Pinned Host buffers must enter the compiled "
                        "graph as top-level placeholders or registered module buffers"
                    )
                example_inputs[placeholders.index(arg)]._is_pinned_host = True

    _backend._mark_pinned_host_inputs = mark_channel_inputs
    _PINNED_MARKER_INSTALLED = True


def _allocate_pinned_tpu(words: int) -> torch.Tensor:
    from torch._functorch._activation_offloading import offload_ops  # noqa: F401
    from torch_tpu._internal import sync

    dev_zeros = torch.zeros(words, dtype=torch.int32, device="tpu")
    sync.synchronize([dev_zeros], wait=True)
    buf = torch.ops.ao.offload(dev_zeros)
    sync.synchronize([buf], wait=True)
    return buf


def _allocate_page_aligned_cpu(words: int) -> tuple[mmap.mmap, torch.Tensor]:
    aligned = align_page_words(words)
    mm = mmap.mmap(-1, aligned * 4, access=mmap.ACCESS_WRITE)
    tensor = torch.frombuffer(mm, dtype=torch.int32, count=aligned)
    tensor.zero_()
    assert tensor.data_ptr() % PAGE_BYTES == 0
    return mm, tensor


def _make_host_callable(
    mesh: jax.sharding.Mesh,
    name: str,
    fn: Any,
    num_inputs: int,
    num_outputs: int,
    host_indices: tuple[int, ...],
    donated: tuple[int, ...] = (),
) -> Any:
    from torch_tpu._internal.pallas.pallas import JaxCallable

    shard = P(EP_AXIS_NAME)
    in_specs = (shard,) * num_inputs
    out_specs = (shard,) * num_outputs
    placements = tuple(
        NamedSharding(
            mesh.abstract_mesh,
            spec,
            memory_kind="pinned_host" if i in host_indices else "device",
        )
        for i, spec in enumerate(in_specs)
    )

    class _HostCallable(JaxCallable):
        def _get_jax_placeholders(self, norm_args, norm_kwargs=None):
            values, keywords = super()._get_jax_placeholders(norm_args, norm_kwargs)
            return [
                jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=s)
                for v, s in zip(values, placements, strict=True)
            ], keywords

    mapped = jax.shard_map(
        fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=shard if num_outputs == 1 else out_specs,
        check_vma=False,
    )
    return _HostCallable(
        name=name,
        trace_key=name,
        jit_fn=jax.jit(mapped, in_shardings=placements, donate_argnums=donated),
        mesh=mesh,
        input_partition_specs=cast(tuple[tuple[str, ...], ...], in_specs),
        output_partition_specs=cast(tuple[tuple[str, ...], ...], out_specs),
        donate_argnums=list(donated),
    )


def _issue_jax(row_ids, control, host_ids, host_req, before):
    flat = row_ids.reshape(-1)
    payload = jnp.concatenate((jnp.array([flat.size], jnp.int32), flat))
    aligned = align_page_words(payload.size)
    if aligned > host_ids.size:
        raise ValueError(
            f"HostRowChannel request of {flat.size} rows exceeds capacity "
            f"(aligned words {aligned} > {host_ids.size})"
        )
    payload = jnp.pad(payload, (0, aligned - payload.size))
    next_seq = jnp.where(
        control[0] == jnp.iinfo(jnp.int32).max,
        jnp.int32(1),
        control[0] + jnp.int32(1),
    )
    receipt = issue_request(
        payload, jnp.broadcast_to(next_seq, (PAGE_WORDS,)), host_ids, host_req
    )
    return receipt, order_after(before, receipt[0], control[1])


def _verify_bind_jax(zero_page, target_host):
    def _read_and_zero(z_ref, t_in, verify_out, sem):
        head = t_in.at[pl.ds(0, PAGE_WORDS)]
        pltpu.make_async_copy(head, verify_out, sem).start()
        pltpu.make_async_copy(head, verify_out, sem).wait()
        pltpu.make_async_copy(z_ref, head, sem).start()
        pltpu.make_async_copy(z_ref, head, sem).wait()

    return pl.pallas_call(
        _read_and_zero,
        out_shape=pltpu.HBM((PAGE_WORDS,), jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pl.HOST),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(pltpu.SemaphoreType.DMA,),
        name="host_row_bind_verify_clear",
    )(zero_page, target_host)


def _initialize_tpu_ops() -> None:
    global _TPU_OPS_INITIALIZED
    if _TPU_OPS_INITIALIZED:
        return
    import numpy as np
    import torch.distributed as dist
    from torch._functorch._activation_offloading import offload_ops  # noqa: F401
    from torch_tpu._internal.pallas.mesh import get_pallas_mesh

    mesh = (
        get_pallas_mesh(axis_names=(EP_AXIS_NAME,))
        if dist.is_initialized()
        else jax.sharding.Mesh(np.asarray(jax.local_devices()[:1]), (EP_AXIS_NAME,))
    )

    issue_call = _make_host_callable(
        mesh, "host_row_channel_issue_op", _issue_jax, 5, 2, (2, 3)
    )
    verify_call = _make_host_callable(
        mesh, "host_row_channel_verify_bind_op", _verify_bind_jax, 2, 1, (1,)
    )

    @cache
    def _start_h2d_call(words: int) -> Any:
        def _body(receipt, control, host_resp, host_rows, after):
            anchored = receipt.at[1].set(extract_order_signal(after, control[1]))
            status, sem, dest = poll_and_start_h2d(
                anchored, host_resp, host_rows, words=words
            )
            return status, sem, dest, order_after(after, status[0], control[1])

        return _make_host_callable(
            mesh, f"host_row_channel_start_h2d_{words}", _body, 5, 4, (2, 3)
        )

    @cache
    def _await_h2d_call(num_rows: int) -> Any:
        words = align_page_words(max(1, num_rows) * ROW_WORDS)

        def _body(status, host_rows, semaphore, destination, after):
            semaphore, destination, after = lax.optimization_barrier(
                (semaphore, destination, after)
            )
            raw = await_h2d(status, host_rows, semaphore, destination, words=words)
            return raw[: num_rows * ROW_WORDS].reshape(num_rows, ROW_WORDS), after

        return _make_host_callable(
            mesh,
            f"host_row_channel_await_h2d_{num_rows}",
            _body,
            5,
            2,
            (1,),
            donated=(3,),
        )

    @torch.library.custom_op("host_row_channel::issue", mutates_args=())
    def issue_op(
        row_ids: torch.Tensor,
        control: torch.Tensor,
        host_ids: torch.Tensor,
        host_req: torch.Tensor,
        before: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            issue_call(row_ids, control, host_ids, host_req, before),
        )

    @issue_op.register_fake
    def _(row_ids, control, host_ids, host_req, before):
        return control.new_empty((PAGE_WORDS,)), torch.empty_like(before)

    @torch.library.custom_op("host_row_channel::start_h2d", mutates_args=())
    def start_h2d_op(
        row_ids: torch.Tensor,
        receipt: torch.Tensor,
        control: torch.Tensor,
        host_resp: torch.Tensor,
        host_rows: torch.Tensor,
        after: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        words = align_page_words(max(1, int(row_ids.shape[0])) * ROW_WORDS)
        return cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            _start_h2d_call(words)(receipt, control, host_resp, host_rows, after),
        )

    @start_h2d_op.register_fake
    def _(row_ids, receipt, control, host_resp, host_rows, after):
        return (
            receipt.new_empty((PAGE_WORDS,)),
            receipt.new_empty((1,)),
            receipt.new_empty(host_rows.shape),
            torch.empty_like(after),
        )

    @torch.library.custom_op("host_row_channel::await_h2d", mutates_args=())
    def await_h2d_op(
        row_ids: torch.Tensor,
        status: torch.Tensor,
        host_rows: torch.Tensor,
        semaphore: torch.Tensor,
        destination: torch.Tensor,
        after: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            _await_h2d_call(int(row_ids.shape[0]))(
                status, host_rows, semaphore, destination, after
            ),
        )

    @await_h2d_op.register_fake
    def _(row_ids, status, host_rows, semaphore, destination, after):
        return (
            destination.new_empty((row_ids.shape[0], ROW_WORDS)),
            torch.empty_like(after),
        )

    @torch.library.custom_op("host_row_channel::verify_bind", mutates_args=())
    def verify_bind_op(
        zero_page: torch.Tensor, target_host: torch.Tensor
    ) -> torch.Tensor:
        return cast(torch.Tensor, verify_call(zero_page, target_host))

    @verify_bind_op.register_fake
    def _(zero_page, target_host):
        return zero_page.new_empty((PAGE_WORDS,))

    _HOST_ARG_INDICES[torch.ops.host_row_channel.issue.default] = (2, 3)
    _HOST_ARG_INDICES[torch.ops.host_row_channel.start_h2d.default] = (3, 4)
    _HOST_ARG_INDICES[torch.ops.host_row_channel.await_h2d.default] = (2,)
    _HOST_ARG_INDICES[torch.ops.host_row_channel.verify_bind.default] = (1,)
    _install_pinned_host_marker()
    _TPU_OPS_INITIALIZED = True


def _host_world_barrier() -> None:
    import torch.distributed as dist

    if not dist.is_initialized():
        return
    try:
        from vllm.distributed import get_world_group

        get_world_group().barrier()
    except Exception:
        dist.barrier()


@cache
def _get_tpu_verify_runner() -> tuple[Any, torch.Tensor]:
    from torch_tpu._internal import sync
    from torch_tpu._internal.compile._backend import TpuBackend

    _initialize_tpu_ops()
    zero_page = torch.zeros(PAGE_WORDS, dtype=torch.int32, device="tpu")
    sync.synchronize([zero_page], wait=True)
    compiled_verify = torch.compile(
        lambda z_page, t_host: torch.ops.host_row_channel.verify_bind(z_page, t_host),
        backend=TpuBackend(),
        fullgraph=True,
        dynamic=False,
    )
    return compiled_verify, zero_page


def _bind_tpu_channel_buffers(
    slot: int,
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[int, int, int, int]:
    from torch_tpu._internal import sync

    lib = load_host_row_library()
    compiled_verify, zero_page = _get_tpu_verify_runner()
    ptrs: list[int] = []
    _host_world_barrier()
    for kind, target_buf in enumerate(buffers):
        ptr = extract_pinned_host_ptr(target_buf)
        canary = 0x5A170000 + (slot << 4) + kind
        lib.WritePinnedHostWord(ptr, canary)
        _host_world_barrier()
        verify = compiled_verify(zero_page, target_buf)
        sync.synchronize([verify], wait=True)
        _host_world_barrier()
        observed = int(verify[0].item())
        if observed != canary:
            raise RuntimeError(
                f"[HostRowChannel] Pinned buffer verify canary mismatch on "
                f"kind={kind} ptr={ptr:#x}: expected {canary:#x}, got {observed:#x}"
            )
        ptrs.append(ptr)
    return ptrs[0], ptrs[1], ptrs[2], ptrs[3]


@dataclass(frozen=True)
class TransferringRowTicket:
    channel: HostRowChannel
    row_ids: torch.Tensor
    status: torch.Tensor
    semaphore: torch.Tensor
    destination: torch.Tensor

    @property
    def num_rows(self) -> int:
        return int(self.row_ids.shape[0])

    def wait(self, *, after: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.channel._await_h2d(self, after=after)


@dataclass(frozen=True)
class IssuedRowTicket:
    channel: HostRowChannel
    row_ids: torch.Tensor
    receipt: torch.Tensor

    @property
    def num_rows(self) -> int:
        return int(self.row_ids.shape[0])

    def start_h2d(
        self, *, after: torch.Tensor
    ) -> tuple[TransferringRowTicket, torch.Tensor]:
        return self.channel._start_h2d(self, after=after)


class HostRowChannel(torch.nn.Module):
    """Persistent 256-byte Host row prefetch channel with self-hosted buffers."""

    _host_ids: torch.Tensor
    _host_req: torch.Tensor
    _host_resp: torch.Tensor
    _host_rows: torch.Tensor
    _control: torch.Tensor

    def __init__(
        self,
        table: torch.Tensor,
        *,
        max_rows: int,
        device: torch.device | str = "tpu",
        rank: int = 0,
        use_hugepages: bool = True,
    ) -> None:
        super().__init__()
        if table.device.type != "cpu" or not table.is_contiguous() or table.ndim != 2:
            raise ValueError(
                "HostRowChannel requires a contiguous 2-D CPU table tensor"
            )
        row_bytes = table.shape[1] * table.element_size()
        if row_bytes != ROW_BYTES or table.shape[0] <= 0 or max_rows <= 0:
            raise ValueError(
                f"HostRowChannel requires positive {ROW_BYTES}-byte table "
                f"(shape={tuple(table.shape)}, row_bytes={row_bytes}, "
                f"max_rows={max_rows})"
            )
        target_device = torch.device(device)
        if target_device.type not in ("tpu", "cpu"):
            raise ValueError(
                f"HostRowChannel supports 'tpu' or 'cpu' device, got {target_device}"
            )

        self.table_rows = int(table.shape[0])
        self.max_rows = int(max_rows)
        self.target_device = target_device
        self._table_keepalive = table
        self._lib = load_host_row_library()
        if use_hugepages:
            advise_hugepages(table)

        page_sizes = (
            align_page_words(self.max_rows + 1),
            PAGE_WORDS,
            PAGE_WORDS,
            align_page_words(self.max_rows * ROW_WORDS),
        )
        self._cpu_mmaps: list[mmap.mmap] = []

        if target_device.type == "tpu":
            from torch_tpu._internal import sync

            _initialize_tpu_ops()
            host_ids, host_req, host_resp, host_rows = (
                _allocate_pinned_tpu(w) for w in page_sizes
            )
            control = torch.zeros(2, dtype=torch.int32, device=target_device)
            sync.synchronize([control], wait=True)
            ptrs = _bind_tpu_channel_buffers(
                next(_SLOT_COUNTER), (host_ids, host_req, host_resp, host_rows)
            )
        else:
            allocated = [_allocate_page_aligned_cpu(w) for w in page_sizes]
            self._cpu_mmaps = [mm for mm, _ in allocated]
            host_ids, host_req, host_resp, host_rows = (t for _, t in allocated)
            control = torch.zeros(2, dtype=torch.int32, device="cpu")
            ptrs = (
                host_ids.data_ptr(),
                host_req.data_ptr(),
                host_resp.data_ptr(),
                host_rows.data_ptr(),
            )

        endpoint = self._lib.RegisterHostRowChannelPtrs(
            ct.c_void_p(table.data_ptr()),
            self.table_rows,
            *ptrs,
            self.max_rows,
            rank,
        )
        if not endpoint:
            raise RuntimeError(
                "[HostRowChannel] Native worker rejected channel buffer registration"
            )

        self.register_buffer("_host_ids", host_ids, persistent=False)
        self.register_buffer("_host_req", host_req, persistent=False)
        self.register_buffer("_host_resp", host_resp, persistent=False)
        self.register_buffer("_host_rows", host_rows, persistent=False)
        self.register_buffer("_control", control, persistent=False)

        self._endpoint: int | None = int(endpoint)
        self._finalizer = weakref.finalize(
            self, self._lib.UnregisterHostRowChannel, ct.c_void_p(self._endpoint)
        )

    @property
    def invalid_request_count(self) -> int:
        if self._endpoint is None:
            return 0
        return int(self._lib.HostRowChannelInvalidCount(ct.c_void_p(self._endpoint)))

    def close(self) -> None:
        if self._endpoint is not None:
            self._finalizer()
            self._endpoint = None

    def _cpu_issue(
        self, flat: torch.Tensor, before: torch.Tensor
    ) -> tuple[IssuedRowTicket, torch.Tensor]:
        num_rows = int(flat.shape[0])
        cur = int(self._control[0].item())
        next_seq = 1 if cur >= 0x7FFFFFFF else cur + 1
        self._host_ids[0] = num_rows
        if num_rows > 0:
            self._host_ids[1 : 1 + num_rows].copy_(flat)
        self._lib.PublishHostRowRequest(
            ct.c_void_p(self._host_req.data_ptr()), next_seq
        )
        self._control[0] = next_seq
        receipt = torch.zeros(PAGE_WORDS, dtype=torch.int32)
        receipt[0] = next_seq
        return (
            IssuedRowTicket(self, flat, receipt),
            before + (receipt[0] * self._control[1]).to(before.dtype),
        )

    def _cpu_start_h2d(
        self, ticket: IssuedRowTicket, after: torch.Tensor
    ) -> tuple[TransferringRowTicket, torch.Tensor]:
        words = align_page_words(max(1, int(ticket.row_ids.shape[0])) * ROW_WORDS)
        expected = int(ticket.receipt[0].item())
        polls, observed, deadline = 0, 0, time.monotonic() + 5.0
        while time.monotonic() < deadline:
            polls += 1
            observed = int(
                self._lib.ReadHostRowResponse(ct.c_void_p(self._host_resp.data_ptr()))
            )
            if observed in (expected, -expected, STOPPED):
                break
            time.sleep(0.00005)
        else:
            polls = DEFAULT_MAX_POLLS
        status = torch.zeros(PAGE_WORDS, dtype=torch.int32)
        status[0], status[1] = observed, polls
        dest = self._host_rows[:words].clone()
        return (
            TransferringRowTicket(
                self, ticket.row_ids, status, torch.zeros(1, dtype=torch.int32), dest
            ),
            after + (status[0] * self._control[1]).to(after.dtype),
        )

    def _cpu_await_h2d(
        self, ticket: TransferringRowTicket, after: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_rows = int(ticket.row_ids.shape[0])
        ok = (
            int(ticket.status[0].item()) > 0
            and int(ticket.status[1].item()) < DEFAULT_MAX_POLLS
        )
        needed = num_rows * ROW_WORDS
        rows = (
            ticket.destination[:needed].reshape(num_rows, ROW_WORDS)
            if ok and needed > 0
            else torch.zeros((num_rows, ROW_WORDS), dtype=torch.int32, device="cpu")
        )
        return rows.clone(), after

    def issue(
        self, row_ids: torch.Tensor, *, before: torch.Tensor
    ) -> tuple[IssuedRowTicket, torch.Tensor]:
        if self._endpoint is None:
            raise RuntimeError("Cannot issue a request on a closed HostRowChannel")
        if row_ids.dtype != torch.int32:
            raise TypeError(
                f"HostRowChannel.issue requires int32 row_ids, got {row_ids.dtype}"
            )
        flat = row_ids.reshape(-1)
        if isinstance(flat.shape[0], int) and flat.shape[0] > self.max_rows:
            raise ValueError(
                f"Requested {flat.shape[0]} rows, exceeding max_rows={self.max_rows}"
            )
        if self.target_device.type == "cpu":
            return self._cpu_issue(flat, before)
        receipt, ordered_before = torch.ops.host_row_channel.issue(
            flat, self._control, self._host_ids, self._host_req, before
        )
        self._control[:1].copy_(receipt[:1])
        return IssuedRowTicket(self, flat, receipt), ordered_before

    def _start_h2d(
        self, ticket: IssuedRowTicket, *, after: torch.Tensor
    ) -> tuple[TransferringRowTicket, torch.Tensor]:
        if ticket.channel is not self:
            raise ValueError("IssuedRowTicket belongs to a different HostRowChannel")
        if self.target_device.type == "cpu":
            return self._cpu_start_h2d(ticket, after)
        status, sem, dest, ordered_after = torch.ops.host_row_channel.start_h2d(
            ticket.row_ids,
            ticket.receipt,
            self._control,
            self._host_resp,
            self._host_rows,
            after,
        )
        return (
            TransferringRowTicket(self, ticket.row_ids, status, sem, dest),
            ordered_after,
        )

    def _await_h2d(
        self, ticket: TransferringRowTicket, *, after: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ticket.channel is not self:
            raise ValueError(
                "TransferringRowTicket belongs to a different HostRowChannel"
            )
        if self.target_device.type == "cpu":
            return self._cpu_await_h2d(ticket, after)
        return torch.ops.host_row_channel.await_h2d(
            ticket.row_ids,
            ticket.status,
            self._host_rows,
            ticket.semaphore,
            ticket.destination,
            after,
        )
