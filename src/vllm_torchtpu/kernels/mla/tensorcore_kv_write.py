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
"""Write one step's MLA latents into the sparse-MLA caches on the TensorCore.

The caches use the TensorCore layout of `kernels/mla/kv_cache_utils.py`:
`nope u8[pages, page_size, 4, 128]` (one 512-byte tile per token) and
`rope u8[pages, page_size // 4, 4, 128]` (four tokens per tile, 64 FP8 values
zero-padded to 128 bytes, byte-interleaved). The kernel quantizes the latents
to FP8 in VMEM, copies each (request, page) run of nope rows with one DMA,
and rebuilds the rope tiles of the run in VMEM: only a run's first tile can
hold earlier tokens, so that tile alone is read back. The per-run positions
are divided with shifts (`kernels/pow2_div.py`): the scalar core walks the
runs, one per page that a request's tokens span.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.kernels.pow2_div import floor_div as div
from vllm_torchtpu.kernels.pow2_div import floor_mod as mod

FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
GROUP = 4
CHUNK_TILES = 8
# `rope_stage` rows before the step's first token: a run that starts
# mid-tile reads its window from up to GROUP - 1 rows earlier. 8 rather than
# GROUP - 1 starts the step's rows on a whole u32 tile of 8 sublanes, so
# their one store stays aligned. The `5 * CHUNK_TILES` rows after the last
# token are the margin for the last chunk's window, which reads whole chunks
# of tiles past a run's end.
_FRONT = 8
# Segment metadata rows (SMEM).
_PAGE, _SLOT, _COUNT, _TOKEN, _TILE = range(5)


def _vmem_limit() -> int:
    """Half the chip's VMEM: the step's quantized latents and rope tiles stay
    in VMEM, beyond the compiler's default scoped limit."""
    return pltpu.get_tpu_info().vmem_capacity_bytes // 2


def _quantize(x: jax.Array, k_scale: float) -> jax.Array:
    x = x.astype(jnp.float32)
    if k_scale != 1.0:
        x = x / k_scale
    return jnp.clip(x, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)


def _kernel(
    seq_lens_ref,  # [S]
    block_tables_ref,  # [S * pages_per_seq]
    cu_q_ref,  # [S + 1]
    num_seqs_ref,  # [1]
    kv_c_ref,  # [T, 512] bf16 (VMEM)
    k_pe_ref,  # [T, 64] bf16 (VMEM)
    nope_in,  # aliased
    rope_in,  # aliased
    nope_hbm,
    rope_hbm,
    nope_stage,  # [T, 4, 128] u8
    rope_stage,  # [T + 48, 128] u32
    first_tiles,  # [max_segments, 4, 128] u8
    tile_stage,  # [max_tiles, 4, 128] u8
    meta,  # SMEM [5, max_segments]
    sems,  # DMA [3]
    *,
    k_scale: float,
):
    del nope_in, rope_in
    num_pages, page_size = nope_hbm.shape[:2]
    num_slots = seq_lens_ref.shape[0]
    pages_per_seq = block_tables_ref.shape[0] // num_slots
    tokens = kv_c_ref.shape[0]
    nope_flat = nope_hbm.reshape(num_pages * page_size, 4, 128)
    rope_flat = rope_hbm.reshape(num_pages * page_size // GROUP, 4, 128)

    # 1. Segments: one per (request, page) run of this step's tokens.
    def per_request(r, count_and_tiles):
        q_start = cu_q_ref[r]
        q_len = cu_q_ref[r + 1] - q_start
        kv_len = seq_lens_ref[r]
        first_pos = kv_len - q_len
        lo_page = div(first_pos, page_size)
        hi_page = jnp.where(q_len > 0, div(kv_len - 1, page_size) + 1, lo_page)

        def per_page(pg, carry):
            count, tiles = carry
            begin = jnp.maximum(first_pos, pg * page_size)
            stop = jnp.minimum(kv_len, (pg + 1) * page_size)
            slot = begin - pg * page_size
            n = stop - begin
            ntiles = div(slot + n - 1, GROUP) - div(slot, GROUP) + 1
            meta[_PAGE, count] = block_tables_ref[r * pages_per_seq + pg]
            meta[_SLOT, count] = slot
            meta[_COUNT, count] = n
            meta[_TOKEN, count] = q_start + begin - first_pos
            meta[_TILE, count] = tiles
            rounded = div(ntiles + CHUNK_TILES - 1, CHUNK_TILES) * CHUNK_TILES
            return count + 1, tiles + rounded

        return lax.fori_loop(lo_page, hi_page, per_page, count_and_tiles)

    count, _ = lax.fori_loop(
        0, num_seqs_ref[0], per_request, (jnp.int32(0), jnp.int32(0))
    )

    def segment(i):
        page, slot = meta[_PAGE, i], meta[_SLOT, i]
        n, token, tile = meta[_COUNT, i], meta[_TOKEN, i], meta[_TILE, i]
        ntiles = div(slot + n - 1, GROUP) - div(slot, GROUP) + 1
        return page, slot, n, token, tile, ntiles

    def nope_copy(i):
        page, slot, n, token, _, _ = segment(i)
        return pltpu.make_async_copy(
            nope_stage.at[pl.ds(token, n)],
            nope_flat.at[pl.ds(page * page_size + slot, n)],
            sems.at[0],
        )

    def first_tile_copy(i):
        page, slot, _, _, _, _ = segment(i)
        return pltpu.make_async_copy(
            rope_flat.at[page * (page_size // GROUP) + div(slot, GROUP)],
            first_tiles.at[i],
            sems.at[1],
        )

    def rope_copy(i):
        page, slot, _, _, tile, ntiles = segment(i)
        return pltpu.make_async_copy(
            tile_stage.at[pl.ds(tile, ntiles)],
            rope_flat.at[pl.ds(page * (page_size // GROUP) + div(slot, GROUP), ntiles)],
            sems.at[2],
        )

    def partial_first(i):
        return mod(meta[_SLOT, i], GROUP) != 0

    def each(body):
        def run(i, carry):
            body(i)
            return carry

        lax.fori_loop(0, count, run, None)

    # 2. Quantize; start the nope writes and the first-tile reads.
    nope_stage[...] = pltpu.bitcast(
        _quantize(kv_c_ref[...], k_scale), jnp.uint8
    ).reshape(tokens, 4, 128)
    rope = pltpu.bitcast(_quantize(k_pe_ref[...], k_scale), jnp.uint8)
    rope = jnp.concatenate([rope, jnp.zeros_like(rope)], axis=1)
    rope_stage[pl.ds(_FRONT, tokens), :] = rope.astype(jnp.uint32)

    def start_reads(i):
        nope_copy(i).start()

        @pl.when(partial_first(i))
        def _():
            first_tile_copy(i).start()

    each(start_reads)

    def wait_reads(i):
        @pl.when(partial_first(i))
        def _():
            first_tile_copy(i).wait()

    each(wait_reads)

    # 3. Rebuild each run's rope tiles, `CHUNK_TILES` at a time.
    rows = CHUNK_TILES * GROUP
    row = lax.broadcasted_iota(jnp.int32, (rows, 128), 0)

    def build(i):
        _, slot, _, token, tile, ntiles = segment(i)
        phase = mod(slot, GROUP)
        old = first_tiles[i].reshape(GROUP, 128).astype(jnp.uint32)
        old = jnp.concatenate([old, jnp.zeros((rows - GROUP, 128), jnp.uint32)], 0)

        def chunk(c, carry):
            window = rope_stage[pl.ds(_FRONT + token - phase + c * rows, rows), :]
            keep_old = (c == 0) & (row < phase)
            window = jnp.where(keep_old, old, window)
            tile_stage[pl.ds(tile + c * CHUNK_TILES, CHUNK_TILES)] = window.astype(
                jnp.uint8
            ).reshape(CHUNK_TILES, GROUP, 128)
            return carry

        lax.fori_loop(0, div(ntiles + CHUNK_TILES - 1, CHUNK_TILES), chunk, None)

    each(build)
    each(lambda i: rope_copy(i).start())
    each(lambda i: nope_copy(i).wait())
    each(lambda i: rope_copy(i).wait())


def _stage_rows(tokens: int) -> int:
    """`rope_stage` rows: the step's tokens and the margins around them."""
    return tokens + _FRONT + 5 * CHUNK_TILES


def _run_bounds(tokens: int, num_slots: int, page_size: int) -> tuple[int, int]:
    """The most (request, page) runs a step can hold, and the most rope
    tiles their rebuilt windows take."""
    max_segments = 2 * num_slots + tokens // page_size + 2
    max_tiles = tokens // GROUP + max_segments * (CHUNK_TILES + 1)
    return max_segments, max_tiles


def kv_write_vmem_bytes(tokens: int, num_slots: int, page_size: int) -> int:
    """VMEM the kernel takes for a step: the latents and their f32 copies
    while they are quantized, the quantized nope rows and u32 rope rows, the
    nope and rope staging, the runs' first tiles and the rebuilt rope tiles.
    The 64-wide RoPE keys count at the 128 lanes a VMEM row holds."""
    max_segments, max_tiles = _run_bounds(tokens, num_slots, page_size)
    latents = tokens * (512 + 128) * (2 + 4)
    values = tokens * (512 + 128 * 4)
    stages = tokens * 512 + _stage_rows(tokens) * 128 * 4
    tiles = (max_segments + max_tiles) * GROUP * 128
    return latents + values + stages + tiles


def _check_inputs(
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    kv_c: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    k_scale: float,
) -> None:
    """Raise `ValueError`, naming the value, for inputs the kernel can't
    write: it takes the TensorCore cache layout, bf16 latents and int32
    metadata."""

    def check(ok: bool, what: str, value: object) -> None:
        if not ok:
            raise ValueError(f"write_kv: {what}, got {value}")

    def desc(x: jax.Array) -> str:
        return f"{x.dtype}{list(x.shape)}"

    u8 = jnp.uint8
    check(
        cache_nope.ndim == 4
        and tuple(cache_nope.shape[2:]) == (4, 128)
        and cache_nope.dtype == u8,
        "cache_nope must be uint8[pages, page_size, 4, 128]",
        desc(cache_nope),
    )
    pages, page_size = cache_nope.shape[:2]
    check(page_size % GROUP == 0, f"page_size must be a multiple of {GROUP}", page_size)
    check(
        tuple(cache_rope.shape) == (pages, page_size // GROUP, 4, 128)
        and cache_rope.dtype == u8,
        f"cache_rope must be uint8[{pages}, {page_size // GROUP}, 4, 128]",
        desc(cache_rope),
    )
    tokens = kv_c.shape[0] if kv_c.ndim else 0
    check(
        tuple(kv_c.shape) == (tokens, 512) and kv_c.dtype == jnp.bfloat16,
        "kv_c must be bfloat16[tokens, 512]",
        desc(kv_c),
    )
    check(
        tuple(k_pe.shape) == (tokens, 64) and k_pe.dtype == jnp.bfloat16,
        f"k_pe must be bfloat16[{tokens}, 64]",
        desc(k_pe),
    )
    for name, x in (
        ("seq_lens", seq_lens),
        ("block_tables", block_tables),
        ("query_start_loc", query_start_loc),
    ):
        check(x.ndim == 1 and x.dtype == jnp.int32, f"{name} must be int32[n]", desc(x))
    num_slots = seq_lens.shape[0]
    check(
        num_slots > 0 and block_tables.shape[0] % num_slots == 0,
        f"block_tables must hold whole rows for {num_slots} requests",
        desc(block_tables),
    )
    check(
        query_start_loc.shape[0] == num_slots + 1,
        f"query_start_loc must be int32[{num_slots + 1}]",
        desc(query_start_loc),
    )
    check(k_scale > 0, "k_scale must be positive", k_scale)


def write_kv_parts(
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    kv_c: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    k_scale: float = 1.0,
):
    """`write_kv`'s kernel with its static arguments, its scratch and its
    cost estimate, for a call that runs it with other kernels."""
    _check_inputs(
        cache_nope,
        cache_rope,
        kv_c,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        k_scale,
    )
    tokens = kv_c.shape[0]
    page_size = cache_nope.shape[1]
    num_slots = seq_lens.shape[0]
    max_segments, max_tiles = _run_bounds(tokens, num_slots, page_size)
    need = kv_write_vmem_bytes(tokens, num_slots, page_size)
    limit = _vmem_limit()
    if need > limit:
        raise NotImplementedError(
            f"write_kv keeps a step's latents in VMEM: {tokens} tokens need "
            f"{need / 2**20:.1f} MiB, above its {limit / 2**20:.0f} MiB limit"
        )
    nope_row = cache_nope.shape[2] * cache_nope.shape[3]
    rope_tile = cache_rope.shape[2] * cache_rope.shape[3]
    # A scale and a clamp per latent value; each token's nope row and its
    # share of a rope tile written, and a run's first rope tile read back,
    # about one run per request.
    cost = estimate(
        flops=2 * tokens * (kv_c.shape[1] + k_pe.shape[1]),
        bytes_accessed=nbytes(seq_lens, block_tables, query_start_loc, kv_c, k_pe)
        + 4
        + tokens * (nope_row + rope_tile // GROUP)
        + min(num_slots, tokens) * rope_tile,
    )
    scratch = [
        pltpu.VMEM((tokens, 4, 128), jnp.uint8),
        pltpu.VMEM((_stage_rows(tokens), 128), jnp.uint32),
        pltpu.VMEM((max_segments, GROUP, 128), jnp.uint8),
        pltpu.VMEM((max_tiles, GROUP, 128), jnp.uint8),
        pltpu.SMEM((5, max_segments), jnp.int32),
        pltpu.SemaphoreType.DMA((3,)),
    ]
    return functools.partial(_kernel, k_scale=k_scale), scratch, cost


def write_kv(
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    kv_c: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    *,
    k_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Quantize and write this step's latents; returns the updated caches.

    The kernel rewrites whole four-token rope tiles, so a request's slots
    past its `seq_lens` may change: no reader takes them before a later step
    writes them.

    Args:
        cache_nope: `u8[pages, page_size, 4, 128]`.
        cache_rope: `u8[pages, page_size // 4, 4, 128]`.
        kv_c: `[T, 512]` bf16 normalized latents.
        k_pe: `[T, 64]` bf16 RoPE keys.
        seq_lens: `[S]` KV lengths including this step's tokens.
        block_tables: `[S * pages_per_seq]`.
        query_start_loc: `[S + 1]`.
        distribution: `[3]`; entry 2 is the request count.
        k_scale: FP8 cache scale.
    """
    kernel, scratch, cost = write_kv_parts(
        cache_nope,
        cache_rope,
        kv_c,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        k_scale=k_scale,
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=[vmem, vmem, hbm, hbm],
            out_specs=[hbm, hbm],
            scratch_shapes=scratch,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(cache_nope.shape, cache_nope.dtype),
            jax.ShapeDtypeStruct(cache_rope.shape, cache_rope.dtype),
        ],
        input_output_aliases={6: 0, 7: 1},
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_vmem_limit(),
        ),
        name="mla_tensorcore_kv_write",
    )(
        seq_lens,
        block_tables,
        query_start_loc,
        distribution[2:3],
        kv_c,
        k_pe,
        cache_nope,
        cache_rope,
    )
