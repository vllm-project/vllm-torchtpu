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
"""Hy4-Flash's TP all-reduce (`distributed/tpu_communicator.ModelAllReduce`).

Every bf16 all-reduce of the model runs a Pallas kernel from
`kernels/collectives/all_reduce.py`, picked by size. On a v6e-8, us per
call (XLA's all-reduce in parentheses):

- up to 768 KiB, the two-shot: `[16, 3072]` 9.6 (13.2), `[64, 1536]` 10.5
  (14.1), `[128, 3072]` 22.5 (16.6, and the ring 25.8);
- above, the bidirectional ring along the chips' links: `[256, 3072]` 26.5
  (28.2), `[1024, 3072]` 67.2 (69.4), `[1024, 1536]` 39.0 (35.0);
- the MoE's `[16, 1536]`, which no two-shot grid splits, the one-shot: 8.9
  (7.1 to 8.5).

Where the two-shot reduces them, the two all-reduces of each layer run in
the kernel that computes their input, so the barrier overlaps the
computation: the gated attention output (`gated_output_all_reduce`) and the
latent MoE's up projection, which adds the shared expert's output
(`matmul_all_reduce`; `[16, 3072]` 10.7 us for both instead of 12.9).

The ring reduces tensors whose buffers would not fit in VMEM in row chunks:
the Engram projection `[1024, 15360]` (30 MiB) in 2, 325.8 (320.1). Shapes
no kernel can split keep vLLM's all-reduce.

For sequence parallelism (`sequence_parallel.py`) the ring's two phases also
run alone over blocks of whole rows: `[1024, 3072]` reduce-scattered in 37.7
and all-gathered in 36.7 (ring all-reduce 69.2); `[512, 3072]` 22.3 and
21.8 (38.4).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.tpu import pallas

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.tpu_communicator import model_all_reduce_impl
from vllm_torchtpu.kernels.collectives import all_reduce as all_reduce_kernel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash.ops.all_reduce import (
    COLLECTIVE_IDS,
    build_op,
    build_rows_op,
)

logger = init_logger(__name__)

# The largest tensor the two-shot reduces; the ring takes larger ones.
TWO_SHOT_MAX_BYTES = 768 * 1024
# The largest tensor the one-shot reduces: it sends the whole tensor to
# every device.
ONE_SHOT_MAX_BYTES = 64 * 1024
# The fewest tokens whose gated MLA output is reduce-scattered in the kernel
# that computes it: at 512 tokens on a v6e-8 it ran no faster than the
# output kernel then the ring (65 against 66 us).
GATED_SCATTER_MIN_TOKENS = 1024


def ring_order(coords: Sequence[Sequence[int] | None]) -> tuple[int, ...]:
    """Mesh indices in an order where each device and the next (the last
    and the first included) are neighbours on the chips' 2-D grid, given
    each mesh index's chip coordinates (None if unknown); mesh order if the
    chips do not form a full grid with an even side of at least 2 by 2."""
    n = len(coords)
    identity = tuple(range(n))
    if any(c is None or len(c) < 2 or any(c[2:]) for c in coords):
        return identity
    where = {(c[0], c[1]): k for k, c in enumerate(coords) if c is not None}
    xs = sorted({x for x, _ in where})
    ys = sorted({y for _, y in where})
    if len(where) != n or len(xs) * len(ys) != n:
        return identity
    if xs != list(range(xs[0], xs[0] + len(xs))) or ys != list(
        range(ys[0], ys[0] + len(ys))
    ):
        return identity
    swap = len(ys) % 2 == 1
    if swap:
        xs, ys = ys, xs
    if len(ys) % 2 or len(xs) < 2:
        return identity
    # Snake through columns 1.. row by row (an even number of rows ends
    # next to column 0), then back up column 0.
    cells = []
    for row, y in enumerate(ys):
        cells += [(x, y) for x in (xs[1:] if row % 2 == 0 else xs[:0:-1])]
    cells += [(xs[0], y) for y in reversed(ys)]
    return tuple(where[(y, x) if swap else (x, y)] for x, y in cells)


def kernel_for(
    rows: int, cols: int, num_devices: int, ring_budget: int | None = None
) -> str | None:
    """The kernel that reduces a bf16 `[rows, cols]` tensor, or None for
    vLLM's all-reduce. `ring_budget` is the ring's VMEM in bytes
    (`all_reduce_kernel.ring_vmem_budget` when None): a caller that Dynamo
    traces passes the value it read at load, since Dynamo can't trace the
    chip query."""
    size = rows * cols * 2
    two_shot = all_reduce_kernel.two_shot_split(rows, cols, num_devices)
    if size <= TWO_SHOT_MAX_BYTES and two_shot is not None:
        return "two-shot"
    if size <= ONE_SHOT_MAX_BYTES:
        return "one-shot"
    chunks = all_reduce_kernel.ring_chunks(rows, cols, num_devices, 2, ring_budget)
    if chunks is not None:
        return "ring"
    return None


class PallasAllReduce:
    """The Pallas all-reduces for the whole-world TP group."""

    def __init__(self) -> None:
        self.size = 0
        # The ring's VMEM in bytes, read from the chip in `setup`.
        self.ring_budget: int | None = None
        self._ops: dict[str, Any] = {}

    def setup(
        self, model: torch.nn.Module, vllm_config: Any, device: torch.device
    ) -> Sequence[int] | None:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

        group = get_tp_group()
        if group.world_size <= 1 or group.world_size != dist.get_world_size():
            return None
        mesh = build_ep_mesh()
        if mesh is None:
            mesh = pallas.get_pallas_mesh(axis_names=("tp",))
        if mesh.size != group.world_size:
            return None
        self.size = group.world_size
        self.ring_budget = all_reduce_kernel.ring_vmem_budget()
        ring = ring_order([_chip_coords().get(int(d.id)) for d in mesh.devices.flat])
        self._ops = {kind: build_op(mesh, kind, ring) for kind in COLLECTIVE_IDS}
        self._ops["ring-rows"] = build_rows_op(mesh, ring)
        logger.info_once(
            "Hy4-Flash: TP all-reduces run the Pallas two-shot (up to %d KiB), "
            "one-shot or ring kernel; ring order %s",
            TWO_SHOT_MAX_BYTES // 1024,
            ring,
        )
        return tuple(group.ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        if x.dtype != torch.bfloat16 or x.dim() != 2 or not self._ops:
            return None
        # A branch on the token count: each side gets its own trace
        # (`compilation/shape_variants.py`).
        if not shape_variants.can_branch_on_token_count():
            return None
        rows, cols = x.shape
        kind = kernel_for(rows, cols, self.size, self.ring_budget)
        return None if kind is None else self._ops[kind](x)

    def splits_rows(self, rows: int, cols: int) -> bool:
        """Whether `reduce_scatter` and `all_gather` take a bf16 `[rows,
        cols]` tensor."""
        layout = all_reduce_kernel.ring_rows_layout(rows, cols, self.size)
        return bool(self._ops) and layout is not None

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """`[T, D]` summed over the group, this rank's `T / n` rows of it
        (`all_reduce_kernel.ring_row_blocks`)."""
        return self._ops["ring-scatter"](x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """Every rank's `[T / n, D]` rows, as `reduce_scatter` splits them,
        back into `[T, D]`."""
        return self._ops["ring-gather"](x)

    def all_gather_with(
        self, x: torch.Tensor, rider: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`all_gather` of `x` and of `rider`, a `[T / n, C]` tensor of the
        same rows (`C` a multiple of 128, any dtype), in the same ring
        steps."""
        return self._ops["ring-gather-rider"](x, rider)

    def gather_own_rows_if(self, x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
        """`[T, ...]` `x` of any 32- or 16-bit dtype (the ring copies its bits)
        where `flag` (`[1]` int32) is above 0: every rank's own rows of its
        `x` (`take_rows`) all-gathered; else the rank's `x`."""
        return self._ops["ring-gather-own-rows"](x, flag)

    def take_rows(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of `x` `[T, ...]`, as `reduce_scatter` keeps
        them."""
        return self._ops["ring-rows"](x)

    def matmul_all_reduce(
        self, x: torch.Tensor, w: torch.Tensor, addend: torch.Tensor
    ) -> torch.Tensor | None:
        """`x @ w.T + addend` all-reduced in one kernel where the two-shot
        would reduce the sum, else None."""
        if any(t.dim() != 2 for t in (x, w, addend)):
            return None
        return self._fused("matmul-two-shot", addend.shape, x, w, addend)

    def gated_output_all_reduce(
        self,
        attn: torch.Tensor,
        x: torch.Tensor,
        w_uv: torch.Tensor,
        w_gate: torch.Tensor,
        w_o: torch.Tensor,
    ) -> torch.Tensor | None:
        """The gated MLA output of this rank's heads all-reduced in one
        kernel where the two-shot would reduce it, else None."""
        out_shape = (attn.shape[0], w_o.shape[0])
        return self._fused(
            "gated-output-two-shot", out_shape, attn, x, w_uv, w_gate, w_o
        )

    def gated_output_reduce_scatter(
        self,
        attn: torch.Tensor,
        x: torch.Tensor,
        w_uv: torch.Tensor,
        w_gate: torch.Tensor,
        w_o: torch.Tensor,
    ) -> torch.Tensor | None:
        """`reduce_scatter` of the gated MLA output of this rank's heads, in
        the kernel that computes the output (this rank's `T / n` rows), for
        steps of at least `GATED_SCATTER_MIN_TOKENS` tokens; else None."""
        if attn.shape[0] < GATED_SCATTER_MIN_TOKENS:
            return None
        return self._ops["gated-output-ring-scatter"](attn, x, w_uv, w_gate, w_o)

    def _fused(
        self, kind: str, out_shape: Sequence[int], *tensors: torch.Tensor
    ) -> torch.Tensor | None:
        if not self._ops or any(t.dtype != torch.bfloat16 for t in tensors):
            return None
        # A branch on the token count, as in `all_reduce`.
        if not shape_variants.can_branch_on_token_count():
            return None
        rows, cols = out_shape
        if kernel_for(rows, cols, self.size, self.ring_budget) != "two-shot":
            return None
        return self._ops[kind](*tensors)


def installed_pallas_all_reduce() -> PallasAllReduce | None:
    """The Pallas all-reduce if it is the model all-reduce in use, so every
    rank runs its kernels."""
    impl = model_all_reduce_impl()
    return impl if isinstance(impl, PallasAllReduce) else None


def matmul_all_reduce(
    x: torch.Tensor, w: torch.Tensor, addend: torch.Tensor
) -> torch.Tensor | None:
    """`PallasAllReduce.matmul_all_reduce` over the TP group, if the model's
    Pallas all-reduce is the one in use."""
    impl = installed_pallas_all_reduce()
    return None if impl is None else impl.matmul_all_reduce(x, w, addend)


def gated_output_all_reduce(
    attn: torch.Tensor,
    x: torch.Tensor,
    w_uv: torch.Tensor,
    w_gate: torch.Tensor,
    w_o: torch.Tensor,
) -> torch.Tensor | None:
    """`PallasAllReduce.gated_output_all_reduce` over the TP group, if the
    model's Pallas all-reduce is the one in use."""
    impl = installed_pallas_all_reduce()
    if impl is None:
        return None
    return impl.gated_output_all_reduce(attn, x, w_uv, w_gate, w_o)


def _chip_coords() -> dict[int, Sequence[int] | None]:
    """Each TPU device's chip coordinates by global device id, from the PJRT
    attributes Torchtpu gathers from every rank (the mesh's devices are
    abstract and have none)."""
    from torch_tpu._internal.distributed import tpu_distributed

    return {int(d.id): d.coords for d in tpu_distributed.global_device_attributes()}
