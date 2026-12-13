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
"""JAX function for the decode TP8 all-reduce op (pure JAX; torch wiring is in
``ops/tp_ar_decode.py``). One member's [rows, hidden] bf16 partial -> the sum
over the 8 members of the mesh axis: H8 (``tp8_hier_all_reduce``) when it takes
the shape, else ``lax.psum`` in the same program. The row count is static inside
the op, so the choice costs nothing at run time and no torch branch depends on
the bucket.
"""

from __future__ import annotations

import functools

# Module scope, not local to global_fn: `from __future__ import annotations`
# stores fn's annotations as strings 'jax.Array'; torch_tpu jax_op evaluates
# them with inspect.signature(..., eval_str=True) in this module's globals.
import jax

from .. import envs

N_MEMBERS = 8


ENV = "VLLM_TPU_DECODE_TP_AR"
MAX_ROWS_ENV = "VLLM_TPU_DECODE_TP_AR_MAX_ROWS"
PAD16_ENV = "VLLM_TPU_DECODE_TP_AR_PAD16"
VMEM_ENV = "VLLM_TPU_DECODE_TP_AR_VMEM"
FAST_COLLECTIVES_ENV = "VLLM_TPU_C128_FAST_COLLECTIVES"
MODES = {"h8": "bf16", "h8x": "f32"}  # mode -> H8 wire


def mode() -> str:
    """'' (off), 'h8' or 'h8x'. Anything else raises."""
    value = str(envs.VLLM_TPU_DECODE_TP_AR).strip()
    if value and value not in MODES:
        raise ValueError(
            f"{ENV}={value!r}: expected one of '', {', '.join(sorted(MODES))}"
        )
    return value


def max_rows() -> int:
    """The H8 row cap: ``h8.MAX_ROWS`` (256) when VLLM_TPU_DECODE_TP_AR_MAX_ROWS
    is unset or empty; else a multiple of 16 in [16, ``h8.MAX_ROWS_LIMIT``] (up
    to 384). Anything else raises."""
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_hier_all_reduce as h8,
    )

    raw = str(envs.VLLM_TPU_DECODE_TP_AR_MAX_ROWS).strip()
    value = int(raw) if raw else h8.MAX_ROWS
    if not (16 <= value <= h8.MAX_ROWS_LIMIT) or value % 16:
        raise ValueError(
            f"{MAX_ROWS_ENV}={raw!r}: a multiple of 16 in [16, {h8.MAX_ROWS_LIMIT}]"
        )
    return value


def pad16() -> bool:
    """True when VLLM_TPU_DECODE_TP_AR_PAD16=1; False when unset or empty."""
    value = str(envs.VLLM_TPU_DECODE_TP_AR_PAD16).strip()
    if value not in ("", "1"):
        raise ValueError(f"{PAD16_ENV}={value!r}: expected '' (off) or '1'")
    return value == "1"


def vmem_io() -> bool:
    """True when VLLM_TPU_DECODE_TP_AR_VMEM is enabled; False by default."""
    return bool(envs.VLLM_TPU_DECODE_TP_AR_VMEM)


def fast_ag() -> bool:
    """True when VMEM H8 fast direct-o_vmem + pipelined D2D AG is enabled."""
    return bool(envs.VLLM_TPU_C128_FAST_COLLECTIVES and vmem_io())


def padded_rows(rows: int, hidden: int, dtype, max_rows_: int, pad16_: bool) -> int:
    """The row count H8 runs for ``[rows, hidden]``: ``rows`` when supported;
    with ``pad16_``, the next multiple of 16 when supported; else 0."""
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_hier_all_reduce as h8,
    )

    if h8.supports(rows, hidden, dtype, max_rows_):
        return rows
    if pad16_ and rows > 0 and rows % 16:
        up = -(-rows // 16) * 16
        if h8.supports(up, hidden, dtype, max_rows_):
            return up
    return 0


def compile_factors() -> dict[str, str]:
    """Compile-key factors for this lever: empty when off."""
    m = mode()
    if not m:
        return {}
    factors = {ENV: m, MAX_ROWS_ENV: str(max_rows())}
    if pad16():
        factors[PAD16_ENV] = "1"
    if vmem_io():
        factors[VMEM_ENV] = "1"
    if fast_ag():
        factors[FAST_COLLECTIVES_ENV] = "1"
    return factors


def local_body(
    x,
    *,
    axis: str,
    pairs,
    wire: str,
    max_rows_: int,
    interpret=False,
    pad16_: bool = False,
    vmem_io_: bool = False,
    fast_ag_: bool = False,
):
    """One member's all-reduce of its [rows, hidden] partial inside shard_map.

    ``interpret`` uses the Pallas TPU interpreter (CPU tests only). With
    ``pad16_``, row counts that are not multiples of 16 are zero-padded to the
    next multiple of 16 for H8 and sliced back when H8 takes the padded count.
    """
    import jax.numpy as jnp
    from jax import lax

    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_hier_all_reduce as h8,
    )

    rows, hidden = x.shape
    run = padded_rows(rows, hidden, x.dtype, max_rows_, pad16_)
    if run == rows:
        return h8.tp8_hier_all_reduce_local(
            x,
            axis=axis,
            pairs=pairs,
            ag="fwd",
            wire=wire,
            interpret=interpret,
            max_rows=max_rows_,
            vmem_io=vmem_io_,
            fast_ag=fast_ag_,
        )
    if run:
        xp = jnp.pad(x, ((0, run - rows), (0, 0)))
        out = h8.tp8_hier_all_reduce_local(
            xp,
            axis=axis,
            pairs=pairs,
            ag="fwd",
            wire=wire,
            interpret=interpret,
            max_rows=max_rows_,
            vmem_io=vmem_io_,
            fast_ag=fast_ag_,
        )
        return out[:rows]
    return lax.psum(x, axis)


def global_fn(
    mesh,
    *,
    axis: str,
    pairs,
    wire: str,
    max_rows_: int,
    interpret=False,
    pad16_: bool = False,
    vmem_io_: bool = False,
    fast_ag_: bool = False,
):
    """JAX function for the op: x [N * rows, hidden] sharded on axis 0 over
    ``mesh`` -> same layout with each member's block summed across members."""
    from jax.sharding import PartitionSpec

    spec = PartitionSpec(axis)
    body = functools.partial(
        local_body,
        axis=axis,
        pairs=pairs,
        wire=wire,
        max_rows_=max_rows_,
        interpret=interpret,
        pad16_=pad16_,
        vmem_io_=vmem_io_,
        fast_ag_=fast_ag_,
    )

    def fn(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False
        )(x)

    return fn


def pairs_from_device_ids(device_ids) -> tuple[tuple[int, int], ...]:
    """H8's (core 0, core 1) mesh indices per chip from global TPU device ids
    in mesh order (two TensorCores per chip, numbered 2 * chip + core)."""
    chips: dict[int, dict[int, int]] = {}
    for i, d in enumerate(device_ids):
        chips.setdefault(int(d) // 2, {})[int(d) % 2] = i
    if len(chips) != 4 or any(sorted(v) != [0, 1] for v in chips.values()):
        raise RuntimeError(
            f"{ENV}: EP mesh devices {tuple(device_ids)} are not 4 chips x 2 cores"
        )
    return tuple((chips[c][0], chips[c][1]) for c in sorted(chips))
