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
"""VMEM-in / HBM-out Pallas ICI Q-gather kernel for DCP=2 MLA decode."""

from __future__ import annotations

import math
from typing import Any

# Maximum token count for the VMEM-in / HBM-out Pallas ICI DCP=2 Q-gather
# kernel (covers decode buckets while leaving large prefill steps on XLA
# all_gather).
DCP_PALLAS_Q_GATHER_MAX_TOKENS = 128

# Reserve at most 25% of VMEM for the two resident Q-gather inputs so the
# surrounding decode attention graph retains ample VMEM headroom.
_VMEM_BUDGET_DIVISOR = 4


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _tiled_vmem_bytes(shape: tuple[int, ...], dtype: Any, info: Any) -> int:
    """Compute tiled VMEM bytes matching Mosaic's lane and sublane tiling."""
    import jax.numpy as jnp

    itemsize = jnp.dtype(dtype).itemsize
    if len(shape) == 1:
        return _align_up(shape[0], info.num_lanes) * itemsize
    lanes = _align_up(shape[-1], info.num_lanes)
    sublanes = _align_up(shape[-2], info.get_sublane_tiling(dtype))
    return math.prod(shape[:-2]) * sublanes * lanes * itemsize


def can_use_pallas_dcp_q_gather_w2(
    world: int,
    qn: Any,
    qp: Any,
    *,
    tpu_info: Any | None = None,
) -> bool:
    """Return True when ``(qn, qp)`` satisfy the Pallas DCP=2 Q-gather contract."""
    if world != 2 or qn.ndim != 3 or qp.ndim != 3:
        return False
    t, h_local, d_nope = qn.shape
    if qp.shape[:2] != (t, h_local):
        return False
    d_pe = qp.shape[-1]
    if (
        t > DCP_PALLAS_Q_GATHER_MAX_TOKENS
        or h_local % 8 != 0
        or d_nope % 128 != 0
        or d_pe % 64 != 0
    ):
        return False
    if tpu_info is None:
        from jax.experimental.pallas import tpu as pltpu

        tpu_info = pltpu.get_tpu_info()
        if tpu_info is None:
            raise RuntimeError("pltpu.get_tpu_info() returned None on TPU")
    budget = tpu_info.vmem_capacity_bytes // _VMEM_BUDGET_DIVISOR
    used = _tiled_vmem_bytes(qn.shape, qn.dtype, tpu_info) + _tiled_vmem_bytes(
        qp.shape, qp.dtype, tpu_info
    )
    return used <= budget


def pallas_dcp_q_gather_w2(
    qn: Any,
    qp: Any,
    *,
    axis_name: str,
) -> tuple[Any, Any]:
    """VMEM-in / HBM-out Pallas ICI Q-gather for ``world == 2``.

    Eliminates ``concat([d_nope, d_pe]) -> all_gather -> slice`` padding and
    HBM re-tiling copies while keeping small-M query inputs resident in VMEM
    (avoiding VMEM-to-HBM spills before the kernel). Pre-allocates aliased
    HBM output buffers via ``input_output_aliases`` so XLA MSA keeps both
    outputs directly in HBM (zero trailing VMEM-to-HBM ``copy-done`` spills
    and zero VMEM pressure on surrounding attention ops).
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    t, h_local, d_nope = qn.shape
    d_pe = qp.shape[-1]

    def _kern(
        qn_vmem,
        qp_vmem,
        _on_in_hbm,
        _op_in_hbm,
        on_hbm,
        op_hbm,
        send_sem_n,
        recv_sem_n,
        send_sem_p,
        recv_sem_p,
        loc_sem_n,
        loc_sem_p,
        bar_sem,
    ):
        me = lax.axis_index(axis_name)
        peer = jnp.int32(1) - me
        my_off = me * h_local
        pl.semaphore_signal(bar_sem, device_id={axis_name: peer})
        pl.semaphore_wait(bar_sem, 1)
        c_loc_n = pltpu.make_async_copy(
            qn_vmem, on_hbm.at[:, pl.ds(my_off, h_local), :], loc_sem_n
        )
        c_loc_p = pltpu.make_async_copy(
            qp_vmem, op_hbm.at[:, pl.ds(my_off, h_local), :], loc_sem_p
        )
        c_rem_n = pltpu.make_async_remote_copy(
            qn_vmem,
            on_hbm.at[:, pl.ds(my_off, h_local), :],
            send_sem=send_sem_n,
            recv_sem=recv_sem_n,
            device_id={axis_name: peer},
        )
        c_rem_p = pltpu.make_async_remote_copy(
            qp_vmem,
            op_hbm.at[:, pl.ds(my_off, h_local), :],
            send_sem=send_sem_p,
            recv_sem=recv_sem_p,
            device_id={axis_name: peer},
        )
        c_loc_n.start()
        c_loc_p.start()
        c_rem_n.start()
        c_rem_p.start()
        c_loc_n.wait()
        c_loc_p.wait()
        c_rem_n.wait()
        c_rem_p.wait()

    vmem_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    on_buf = pltpu.with_memory_space_constraint(
        pl.empty((t, h_local * 2, d_nope), qn.dtype), pltpu.HBM
    )
    op_buf = pltpu.with_memory_space_constraint(
        pl.empty((t, h_local * 2, d_pe), qp.dtype), pltpu.HBM
    )
    return pl.pallas_call(
        _kern,
        out_shape=[
            jax.ShapeDtypeStruct((t, h_local * 2, d_nope), qn.dtype),
            jax.ShapeDtypeStruct((t, h_local * 2, d_pe), qp.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[vmem_spec, vmem_spec, hbm_spec, hbm_spec],
            out_specs=[hbm_spec, hbm_spec],
            scratch_shapes=[
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.BARRIER,
            ],
        ),
        input_output_aliases={2: 0, 3: 1},
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            allow_collective_id_without_custom_barrier=True,
        ),
        name=f"pallas_dcp_q_gather_w2_t{t}_h{h_local}",
    )(qn, qp, on_buf, op_buf)
