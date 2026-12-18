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
"""Fused Pallas LM head + xgrammar bitmask + greedy argmax kernel for TPU v6e.

Projects hidden states onto this TP rank's INT8 (W8A16) LM-head shard, stored
in a K-major bit-plane layout, applies the packed int32 xgrammar bitmask in
VMEM and returns the per-row masked max logit and local token index. Full-vocab
logits are never materialized. Used for greedy decode and greedy speculative
verification. Example shape: Qwen3 vocab at TP=2 gives V_local=75,968, i.e. 19
blocks of 4096 tokens.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import jax
else:
    try:
        import jax
    except ImportError:
        jax = None

LANE = 128
BITS_PER_WORD = 32
BLOCK_TOKENS = LANE * BITS_PER_WORD  # 4096
TILE = 512  # 4 bit-planes x 128 lanes; one ring slot is K x 512 INT8 (2.5 MiB @ 5120)
BITS_PER_TILE = TILE // LANE  # 4
TILES_PER_BLOCK = BITS_PER_WORD // BITS_PER_TILE  # 8
NBUF = 4  # divides TILES_PER_BLOCK=8 -> static ring slots 0..3 inside @pl.loop


def _to_i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


_BIT_MASKS = tuple(_to_i32(1 << b) for b in range(32))


def supports_vocab_shard(v_local: int, k: int, vocab_start: int = 0) -> bool:
    """True when the TP shard aligns to 32-bit xgrammar words and 128-lane K."""
    return (
        v_local > 0
        and v_local % BITS_PER_WORD == 0
        and vocab_start % BITS_PER_WORD == 0
        and k > 0
        and k % LANE == 0
    )


def _build_w8a16_kernel(m: int, k: int, num_blocks: int, nbuf: int = NBUF):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_tiles = num_blocks * TILES_PER_BLOCK

    def _kernel(x_ref, bm_ref, scale_ref, w_hbm, o_val_ref, o_idx_ref, wbuf, sem):
        def start_copy(tile_idx, slot: int):
            pltpu.make_async_copy(
                w_hbm.at[tile_idx], wbuf.at[slot], sem.at[slot]
            ).start()

        def wait_copy(tile_idx, slot: int):
            pltpu.make_async_copy(
                w_hbm.at[tile_idx], wbuf.at[slot], sem.at[slot]
            ).wait()

        for j in range(nbuf):
            start_copy(j, j)

        o_val_ref[...] = jnp.full((m, LANE), -jnp.inf, dtype=jnp.float32)
        o_idx_ref[...] = jnp.zeros((m, LANE), dtype=jnp.int32)
        lane_offsets = jax.lax.broadcasted_iota(jnp.int32, (m, LANE), 1) * jnp.int32(32)
        dn = (((1,), (0,)), ((), ()))

        @pl.loop(0, num_blocks)
        def _blk_loop(blk):
            w_bits = bm_ref[blk]
            base_idx = blk * jnp.int32(BLOCK_TOKENS) + lane_offsets
            cur_val = o_val_ref[...]
            cur_idx = o_idx_ref[...]
            xx = x_ref[...]

            for sub in range(TILES_PER_BLOCK):
                slot = sub % nbuf
                j = blk * TILES_PER_BLOCK + sub
                wait_copy(j, slot)
                w = wbuf[slot].astype(jnp.bfloat16)
                y = jax.lax.dot_general(xx, w, dn, preferred_element_type=jnp.float32)
                next_j = j + nbuf

                @pl.when(next_j < n_tiles)
                def _prefetch():
                    start_copy(next_j, slot)

                y = y * scale_ref[j][0:1, :]
                for b_off in range(BITS_PER_TILE):
                    bit = sub * BITS_PER_TILE + b_off
                    y_slice = y[:, b_off * LANE : (b_off + 1) * LANE]
                    allowed = jnp.bitwise_and(w_bits, jnp.int32(_BIT_MASKS[bit])) != 0
                    cand_val = jnp.where(allowed, y_slice, jnp.float32(-jnp.inf))
                    cand_idx = base_idx + jnp.int32(bit)
                    better = cand_val > cur_val
                    cur_val = jnp.where(better, cand_val, cur_val)
                    cur_idx = jnp.where(better, cand_idx, cur_idx)

            o_val_ref[...] = cur_val
            o_idx_ref[...] = cur_idx

    return pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct((m, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m, LANE), jnp.int32),
        ],
        grid=(1,),
        in_specs=[
            pl.BlockSpec((m, k), lambda g: (0, 0)),
            pl.BlockSpec((num_blocks, m, LANE), lambda g: (0, 0, 0)),
            pl.BlockSpec((n_tiles, 8, TILE), lambda g: (0, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((m, LANE), lambda g: (0, 0)),
            pl.BlockSpec((m, LANE), lambda g: (0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((nbuf, k, TILE), jnp.int8),
            pltpu.SemaphoreType.DMA((nbuf,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        name=f"lm_head_grammar_w8a16_m{m}_k{k}_blk{num_blocks}",
    )


_CACHE_W8A16 = functools.cache(_build_w8a16_kernel)


def _reduce_128_lanes(val_128, idx_128):
    import jax.numpy as jnp

    local_val = jnp.max(val_128, axis=-1)
    is_max = val_128 == local_val[:, None]
    local_idx = jnp.min(jnp.where(is_max, idx_128, jnp.int32(2**30)), axis=-1).astype(
        jnp.int32
    )
    return local_val, local_idx


def lm_head_grammar_argmax_w8a16(
    x: jax.Array,
    w_i8_kmaj: jax.Array,
    scale_kmaj: jax.Array,
    bm_blk: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """JAX entrypoint for the torch_tpu jax_op.

    Returns ``(local_val [M], local_idx [M])``.
    """
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    m, k = x.shape
    m_pad = bm_blk.shape[1]
    x_in = x if m == m_pad else jnp.pad(x, ((0, m_pad - m), (0, 0)))
    val_128, idx_128 = _CACHE_W8A16(m_pad, k, bm_blk.shape[0], NBUF)(
        x_in,
        bm_blk,
        scale_kmaj,
        pltpu.with_memory_space_constraint(w_i8_kmaj, pltpu.HBM),
    )
    lv, li = _reduce_128_lanes(val_128, idx_128)
    return lv[:m], li[:m]


def permute_lm_head_weight_kmaj_torch(
    w_shard: Any, scale_shard: Any
) -> tuple[Any, Any]:
    """One-time load-time permutation of an INT8 LM-head shard.

    ``(V_local, K)`` int8 -> ``(n_tiles, K, 512)``; scale -> ``(n_tiles, 8, 512)``.
    """
    import torch
    import torch.nn.functional as F

    v_local, k = int(w_shard.shape[0]), int(w_shard.shape[1])
    if v_local % BITS_PER_WORD != 0 or k % LANE != 0:
        raise ValueError(f"Unsupported shard shape {(v_local, k)}")
    num_words = v_local // BITS_PER_WORD
    num_blocks = (num_words + LANE - 1) // LANE
    n_pad = num_blocks * BLOCK_TOKENS
    n_tiles = num_blocks * TILES_PER_BLOCK

    w_pad = F.pad(w_shard, (0, 0, 0, n_pad - v_local)) if n_pad != v_local else w_shard
    w_bp = w_pad.reshape(num_blocks, LANE, BITS_PER_WORD, k).permute(0, 2, 1, 3)
    w_kmaj = w_bp.reshape(n_tiles, TILE, k).transpose(1, 2).contiguous()

    s_f32 = scale_shard.to(torch.float32)
    s_pad = F.pad(s_f32, (0, n_pad - v_local)) if n_pad != v_local else s_f32
    s_bp = (
        s_pad.reshape(num_blocks, LANE, BITS_PER_WORD)
        .permute(0, 2, 1)
        .reshape(n_tiles, TILE)
    )
    scale_kmaj = s_bp.unsqueeze(1).expand(n_tiles, 8, TILE).contiguous()
    return w_kmaj, scale_kmaj


def matmul_lm_head_kmaj_torch(x: Any, w_kmaj: Any, v_local: int) -> Any:
    """Project ``x`` through K-major ``w_kmaj`` without transposing the 3D weight.

    Contracts ``x`` directly against ``w_kmaj`` (``(n_tiles, K, 512)``) and
    unpermutes only the small ``(..., n_pad)`` output logits; matches
    ``torch.matmul(x, w_kn.to(x.dtype))`` without a weight transpose or a
    duplicate HBM copy.
    """
    import torch

    n_tiles, k, tile = int(w_kmaj.shape[0]), int(w_kmaj.shape[1]), int(w_kmaj.shape[2])
    if tile != TILE or n_tiles % TILES_PER_BLOCK != 0:
        raise ValueError(f"Unsupported w_kmaj shape {tuple(w_kmaj.shape)}")
    num_blocks = n_tiles // TILES_PER_BLOCK
    n_pad = num_blocks * BLOCK_TOKENS
    if v_local <= 0 or v_local > n_pad:
        raise ValueError(f"v_local={v_local} out of range for n_pad={n_pad}")
    batch_shape = x.shape[:-1]
    x_2d = x.reshape(-1, k)
    m_flat = x_2d.shape[0]
    y_kmaj = torch.einsum("mk,tkn->mtn", x_2d, w_kmaj.to(x_2d.dtype))
    y_v = (
        y_kmaj.reshape(m_flat, num_blocks, TILES_PER_BLOCK, BITS_PER_TILE, LANE)
        .permute(0, 1, 4, 2, 3)
        .reshape(m_flat, n_pad)
    )
    if n_pad != v_local:
        y_v = y_v[:, :v_local]
    return y_v.reshape(*batch_shape, v_local)


_LM_HEAD_GRAMMAR_W8A16_OP: Any = None


def get_lm_head_grammar_w8a16_op():
    """Return cached torch_tpu Pallas jax_op for fused W8A16 grammar lm_head argmax."""
    global _LM_HEAD_GRAMMAR_W8A16_OP
    if _LM_HEAD_GRAMMAR_W8A16_OP is not None:
        return _LM_HEAD_GRAMMAR_W8A16_OP

    import torch
    from torch_tpu._internal import pallas as torch_pallas

    op = torch_pallas.jax_op(
        "pallas::v6e_lm_head_grammar_w8a16",
        lm_head_grammar_argmax_w8a16,
    )
    op.register_fake(
        lambda x, w_i8_kmaj, scale_kmaj, bm_blk: (
            torch.empty((x.shape[0],), dtype=torch.float32, device=x.device),
            torch.empty((x.shape[0],), dtype=torch.int32, device=x.device),
        )
    )
    _LM_HEAD_GRAMMAR_W8A16_OP = op
    return op
