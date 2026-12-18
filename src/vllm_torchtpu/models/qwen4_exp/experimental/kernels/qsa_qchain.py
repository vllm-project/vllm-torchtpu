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
"""QSA prefill serial-chain repack (VLLM_TPU_QSA_QCHAIN, default off).

Repacks the QSA prefill serial chain (top-K end -> first walk chunk, and the
post-walk tail) on a disaggregated prefill stage. Every edit is scheduling or
layout only, or integer-exact.

Edits (VLLM_TPU_QSA_QCHAIN_EDITS, digits, default "1234"; read only with the
master key on):
  E1  qsa_rpa.qsa_attention (ZERO_PREFIX_FAST route): the decode prefix's row
      slices (q / gate / blocks / table [:capacity]) become their own buffers
      in front of the routing conditional (one optimization barrier), so
      q / gate / blocks / table are dead after the conditional and its identity
      branch hands them through without copies.
  E2  qsa_union_dense.union_walk_prefill: the per-step compact pool plan and
      copy (selection independent) are traced in front of the plan-dependent
      conditionals instead of inside them, so they no longer wait for the
      SparseCore bits plan.
  E3  the qgate relayout feeding QPREP is ordered after the layer's last top-K
      window.
  E4  the walk writes its rows in place in the 2-D [T, heads * D] layout o_proj
      reads.
"""

import jax

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs

logger = init_logger(__name__)
EDITS = ("1", "2", "3", "4")


def edits() -> frozenset[str]:
    """The engaged edits (empty with the master key off).

    A malformed selector fails at trace time.
    """
    if not envs.VLLM_TPU_QSA_QCHAIN:
        return frozenset()
    spec = envs.VLLM_TPU_QSA_QCHAIN_EDITS
    if not spec or set(spec) - set(EDITS):
        raise ValueError(
            f"VLLM_TPU_QSA_QCHAIN_EDITS must be digits from 1-4, got {spec!r}"
        )
    return frozenset(spec)


def engaged(edit: int) -> bool:
    return str(edit) in edits()


def log_engaged(edit: int, rows: int, detail: str) -> None:
    """Log one INFO line per traced call."""
    logger.info(
        "QSA QCHAIN E%d ENGAGED: %d rows, %s (VLLM_TPU_QSA_QCHAIN)",
        int(edit),
        int(rows),
        detail,
    )


def e1_pin_decode_rows(query, gate, blocks, table, capacity):
    """E1: pin ``[:capacity]`` slices before the routing conditional.

    Returns ``(query, gate, blocks, table), (q_rows, gate_rows, block_rows,
    table_rows)`` materialized in front of one optimization barrier so every
    read of the whole arrays by the decode prefix happens before the routing
    conditional. Values are unchanged (the barrier is the identity).
    """
    out = jax.lax.optimization_barrier(
        (
            query,
            gate,
            blocks,
            table,
            query[:capacity],
            gate[:capacity],
            blocks[:capacity],
            table[:capacity],
        )
    )
    log_engaged(
        1,
        len(query),
        f"decode-prefix rows {int(capacity)} pinned before the routing conditional",
    )
    return out[:4], out[4:]


def e3_q_after_selection(
    produce,
    blocks,
    qgate,
    key,
    value,
    index_qk,
    nq,
    nk,
    niq,
    positions,
    trig,
    norm_eps,
    rotary_dim,
):
    """E3: trace walk ``(q, gate)`` from qgate pinned behind ``blocks``.

    One optimization barrier ties ``qgate`` to the layer's selection so the
    qgate relayout and q prep start after the last top-K window, outside the
    SparseCore top-K chain. The caller's first ``produce`` q / gate become dead
    and XLA drops them.
    """
    pinned, _ = jax.lax.optimization_barrier((qgate, blocks))
    q, _, _, gate, _, _ = produce(
        pinned,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        positions,
        trig,
        norm_eps,
        rotary_dim,
    )
    log_engaged(
        3,
        len(qgate),
        "q / gate traced after the selection (one barrier on the top-K output)",
    )
    return q, gate


def e4_gate_2d(qgate, heads, head_dim):
    """E4: gate ``qgate.reshape(T, heads, 2 * D)[..., D:]`` as ``[T, heads * D]``.

    Built from column slices of the 2-D ``qgate`` (no ``[T, heads, 2 * D]``
    relayout): column ``h * D + d`` is ``qgate`` column ``h * 2D + D + d``.
    """
    width = 2 * head_dim
    if qgate.ndim != 2 or qgate.shape[1] != heads * width:
        raise ValueError(
            f"e4_gate_2d: qgate {qgate.shape} is not [T, {heads} x {width}]"
        )
    log_engaged(
        4,
        len(qgate),
        f"gate and walk output in o_proj's [rows, {heads * head_dim}] layout",
    )
    return jax.numpy.concatenate(
        [qgate[:, h * width + head_dim : (h + 1) * width] for h in range(heads)],
        axis=1,
    )
