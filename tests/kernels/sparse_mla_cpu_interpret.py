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
"""CPU-interpret harness for the SparseCore-layout sparse MLA kernel.

Lets kernel tests run `sparse_ragged_paged_attention` with the SparseCore
cache layout on CPU (Pallas TPU interpret mode) by replacing the SparseCore
gather with a CPU stand-in.
"""

from __future__ import annotations

import contextlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.sparse import native_sc_gather


def dsa_gather_cpu_interpret(
    nope_cache,
    rope_cache,
    indices,
    *,
    out_size=None,
    atoms_per_batch=16,
    num_live_indices=None,
    live_multiple=1,
    live_vec=None,
    live_vec_offset=None,
    kv_write=None,
    packed_rope=False,
    packed_out=False,
    nope_words=128,
    window_cache=False,
    window_pieces=None,
    window_nope_skip=False,
    window_split=False,
    **_unused,
):
    """CPU stand-in for `native_sc_gather.dsa_gather_native_sc`.

    Gathers NoPE rows and banded RoPE quads for `indices`, and poisons rows
    past the gathered live bound with `0x7F7F7F7F`. Supports `kv_write`,
    `packed_rope`, `packed_out`, and narrow NoPE (`nope_words == 64`,
    delta-swapped pairs). It re-derives the live bound and occupancy math of
    the SparseCore gather. With `window_cache` it decodes the window list:
    window streams read the window's rows, skipped streams the pool's last
    row (the SparseCore leaves other finite rows there). With
    `window_nope_skip` the nope rows of streams flagged `WINDOW_NOPE_SKIP`
    are poisoned (the SparseCore writes nothing there). With `window_split`
    each batch decodes against its core's meta row.
    """
    if out_size is None:
        out_size = indices.size
    num_cores, num_subcores, atoms_per_batch, occ, num_batches = (
        native_sc_gather.live_vec_geometry(out_size, atoms_per_batch)
    )
    num_owners = num_cores * num_subcores
    guard_tail = live_multiple % (num_owners * occ) != 0
    if live_vec_offset is not None:
        lv = indices.reshape(-1)[
            live_vec_offset : live_vec_offset + 2 * native_sc_gather.NUM_LANES
        ]
        eff = lv[0] if guard_tail else lv[native_sc_gather.NUM_LANES] * num_owners
        gathered = jnp.minimum(eff * occ, out_size)
    elif live_vec is not None:
        eff = (
            live_vec[0]
            if guard_tail
            else live_vec[native_sc_gather.NUM_LANES] * num_owners
        )
        gathered = jnp.minimum(eff * occ, out_size)
    elif num_live_indices is not None:
        lb = jnp.clip(
            (jnp.asarray(num_live_indices, jnp.int32) + occ - 1) // occ, 0, num_batches
        )
        ob = (lb + num_owners - 1) // num_owners
        gathered = jnp.minimum((lb if guard_tail else ob * num_owners) * occ, out_size)
    else:
        gathered = jnp.int32(out_size)
    rope_words = (
        native_sc_gather.PACKED_ROPE_WORDS
        if packed_rope
        else native_sc_gather.ROPE_WORDS
    )
    nope_flat = nope_cache.reshape(-1, nope_words)
    rope_flat = rope_cache.reshape(-1, rope_words)
    if kv_write is not None:
        write_rows = (
            kv_write
            if isinstance(kv_write, jax.Array)
            else native_sc_gather.pack_write_rows(*kv_write)
        )
        tp = write_rows.shape[0] // native_sc_gather.WRITE_PARTS
        dst = write_rows[2 * tp : 3 * tp, 0].astype(jnp.int32) - 1
        num_rows = nope_flat.shape[0]
        nope_src = write_rows[:tp, :nope_words]
        rope_src = write_rows[tp : 2 * tp, :rope_words]

        def _write_step(i, carry):
            nf, rf = carry
            d = dst[i]
            ok = (d >= 0) & (d < num_rows)
            sd = jnp.clip(d, 0, num_rows - 1)
            nf = nf.at[sd].set(jnp.where(ok, nope_src[i], nf[sd]))
            rf = rf.at[sd].set(jnp.where(ok, rope_src[i], rf[sd]))
            return nf, rf

        nope_flat, rope_flat = jax.lax.fori_loop(
            0, tp, _write_step, (nope_flat, rope_flat)
        )
    poison = np.uint32(0x7F7F7F7F)
    flat_idx = indices.reshape(-1)[:out_size]
    nope_skipped = None
    if window_nope_skip:
        first = flat_idx.reshape(-1, native_sc_gather.NUM_LANES)[:, :1]
        nope_skipped = jnp.broadcast_to(
            (first >= native_sc_gather.WINDOW_SPMEM)
            & ((first & native_sc_gather.WINDOW_NOPE_SKIP) != 0),
            (first.shape[0], native_sc_gather.NUM_LANES),
        ).reshape(-1, 1)
    if window_cache:
        flat_idx = _decode_window_list(
            flat_idx,
            indices.reshape(-1)[out_size:] if window_pieces is None else window_pieces,
            nope_flat.shape[0],
            batch_slots=occ if window_split else 0,
        )
    safe = jnp.clip(flat_idx, 0, nope_flat.shape[0] - 1)
    if nope_words == 64:
        gathered_raw = nope_flat[safe]
        x, y = native_sc_gather._delta_swap(
            gathered_raw[0::2], gathered_raw[1::2], 16, jnp.uint32(0x0000FFFF)
        )
        nope_paired = jnp.concatenate([x, y], axis=-1)
        nope_out = jnp.where(
            jnp.arange(out_size // 2, dtype=jnp.int32)[:, None] < (gathered // 2),
            nope_paired,
            poison,
        )
    else:
        nope_out = jnp.where(
            jnp.arange(out_size, dtype=jnp.int32)[:, None] < gathered,
            nope_flat[safe],
            poison,
        )
        if nope_skipped is not None:
            nope_out = jnp.where(nope_skipped, poison, nope_out)
    quads = rope_flat[safe].reshape(
        out_size // native_sc_gather.ROPE_PACKING,
        native_sc_gather.ROPE_PACKING,
        rope_words,
    )
    bands = native_sc_gather.transpose_quad(
        [quads[:, s, :] for s in range(native_sc_gather.ROPE_PACKING)]
    )
    rope_quads = jnp.concatenate(bands, axis=-1)
    if packed_out:
        rope_atoms = rope_quads.reshape(
            -1, native_sc_gather.QUADS_PER_ATOM, rope_quads.shape[-1]
        )
        half = native_sc_gather.PACKED_OUT_ROWS
        rope_out = jnp.concatenate(
            [
                rope_atoms[:, :half, : native_sc_gather.QUAD_ROPE_WORDS],
                rope_atoms[:, half:, : native_sc_gather.QUAD_ROPE_WORDS],
            ],
            axis=-1,
        ).reshape(-1, 128)
        rope_out = jnp.where(
            jnp.arange(rope_out.shape[0], dtype=jnp.int32)[:, None]
            < (gathered // (2 * native_sc_gather.ROPE_PACKING)),
            rope_out,
            poison,
        )
    else:
        if rope_quads.shape[-1] < 128:
            rope_quads = jnp.pad(rope_quads, ((0, 0), (0, 128 - rope_quads.shape[-1])))
        rope_out = jnp.where(
            jnp.arange(rope_quads.shape[0], dtype=jnp.int32)[:, None]
            < (gathered // native_sc_gather.ROPE_PACKING),
            rope_quads,
            poison,
        )
    if kv_write is not None:
        return (
            nope_out,
            rope_out,
            nope_flat.reshape(nope_cache.shape),
            rope_flat.reshape(rope_cache.shape),
        )
    return nope_out, rope_out


def _decode_window_list(flat_idx, pieces, num_rows, batch_slots=0):
    """Cache rows of a window-cache gather list (`dsa_gather_native_sc`'s
    `window_cache` encoding) given the window's meta row. With `batch_slots`
    (`window_split`), the meta rows of both cores: odd batches of that many
    slots decode against core 0's (lanes [0, 128)), even ones core 1's."""
    piece_rows = native_sc_gather.WINDOW_PIECE_ROWS
    num_windows = 2 if batch_slots else 1
    window_rows = (
        pieces.reshape(num_windows, 128)[:, : native_sc_gather.WINDOW_PIECES, None]
        + jnp.arange(piece_rows, dtype=jnp.int32)[None, None, :]
    ).reshape(num_windows, -1)
    streams = flat_idx.reshape(-1, native_sc_gather.NUM_LANES)
    first = streams[:, :1]
    offsets = jnp.clip(
        streams & (native_sc_gather.WINDOW_NOPE_SKIP - 1), 0, window_rows.shape[1] - 1
    )
    core = jnp.zeros((streams.shape[0], 1), jnp.int32)
    if batch_slots:
        stream = jnp.arange(streams.shape[0], dtype=jnp.int32)[:, None]
        batch = stream * native_sc_gather.NUM_LANES // batch_slots
        core = 1 - batch % 2
    rows = jnp.where(
        first >= native_sc_gather.WINDOW_SPMEM,
        window_rows[core, offsets],
        jnp.where(first == native_sc_gather.WINDOW_SKIP, num_rows - 1, streams),
    )
    return rows.reshape(-1)


@contextlib.contextmanager
def cpu_interpret_context():
    """Runs the sparse MLA kernel in Pallas TPU interpret mode on CPU.

    Patches the chip info to TPU7x and the SparseCore gather with
    `dsa_gather_cpu_interpret`. On a TPU it does nothing.
    """
    if jax.devices()[0].platform == "tpu":
        yield
        return
    pltpu.reset_tpu_interpret_mode_state()
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=info),
        mock.patch.object(
            native_sc_gather, "dsa_gather_native_sc", dsa_gather_cpu_interpret
        ),
        pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()),
    ):
        yield
