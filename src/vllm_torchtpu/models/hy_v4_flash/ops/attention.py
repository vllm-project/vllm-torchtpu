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
"""The ops of Hy4-Flash's attention (`attention.py`): the MLA prologue,
the cache write and masked MLA, the gated output, and the IndexPool's
projections, pool update and group selection.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any, cast

import jax
import torch
from jax.experimental import shard_map
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.config import get_current_vllm_config

from vllm_torchtpu.kernels.mla import gated_output as mla_gated_output
from vllm_torchtpu.kernels.mla import prologue as mla_prologue
from vllm_torchtpu.kernels.mla import tensorcore_kv_write
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackendImpl
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.kernels import (
    dsa_compact_sc,
    indexer_projections,
    indexpool,
    sparse_core_info,
)
from vllm_torchtpu.models.hy_v4_flash.kernels import mla as flash_mla
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)

if TYPE_CHECKING:
    from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashMLA

_OPS: dict[str, Any] = {}


# KV tokens per block of the MLA's prefill and verify calls (its default),
# to which the compact verify pages are filled.
_COMPACT_BKV = 512


# The most tokens whose latents the attention call writes into the caches
# itself: a one-request step saves the write's call. At 96 requests (1,024
# tokens) on a v6e-8 the merged call left XLA's weight prefetches 0.3 ms more
# to wait for in a forward.
FUSED_WRITE_TOKENS = 256


# The drafter's compacted attention over a rank's share of the caches
# (`Settings.dfly_shard_compact`): the KV block of its compact pages, in
# tokens.
_SHARD_COMPACT_BKV = 512


# The tokens of compact pages allocated for a step's blocks of prefill rows;
# a step that needs more streams the caches' pages instead.
_SHARD_COMPACT_TOKENS = 262144


# The same for a step's decodes and verify windows, which the drafter's
# blocks are (`Settings.dfly_shard_compact_windows`).
_SHARD_COMPACT_WINDOW_TOKENS = 65536


def indexer_projections_op(eps: float):
    """IndexPool's projections op (`models/hy_v4_flash/kernels/indexer_projections.py`)
    for a key norm with epsilon `eps`."""
    key = f"pallas::hy4_flash_indexer_projections_e{eps:.3g}"
    key = key.replace(".", "p").replace("-", "m")
    if key in _OPS:
        return _OPS[key]

    def run(
        q_c: jax.Array,
        x: jax.Array,
        w_query: jax.Array,
        w_head: jax.Array,
        w_key: jax.Array,
        key_norm: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return indexer_projections.indexer_projections(
            q_c, x, w_query, w_head, w_key, key_norm, eps=eps
        )

    op = pallas.jax_op(key, run)

    def fake(q_c, x, w_query, w_head, w_key, key_norm):
        tokens = x.shape[0]
        return (
            q_c.new_empty((tokens, w_query.shape[0])),
            x.new_empty((tokens, w_head.shape[0])),
            x.new_empty((tokens, w_key.shape[0])),
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


def mla_prologue_op(eps: float, block_tokens: int = 512):
    """The fused MLA prologue op (`kernels/mla/prologue.py`) for norms with
    epsilon `eps`, `block_tokens` tokens a grid step. It writes `q_pe` in the
    MLA kernel's 128 lanes, zeros past the RoPE dims, so the MLA call pads
    nothing. It takes the stacks of the layers' RoPE frequencies and norm
    weights and the layer's indices in them (`param_bank.stacked_entries`)."""
    key = f"pallas::mla_prologue_e{eps:.3g}".replace(".", "p").replace("-", "m")
    if block_tokens != 512:
        key += f"_b{block_tokens}"
    if key in _OPS:
        return _OPS[key]

    def run(
        x: jax.Array,
        positions: jax.Array,
        inv_freq: jax.Array,
        q_norm: jax.Array,
        kv_norm: jax.Array,
        w_kv_a: jax.Array,
        w_q_a: jax.Array,
        w_q_b: jax.Array,
        w_uk_t: jax.Array,
        indices: jax.Array,
    ) -> tuple[jax.Array, ...]:
        return mla_prologue.mla_prologue(
            x,
            positions,
            inv_freq,
            q_norm,
            kv_norm,
            w_kv_a,
            w_q_a,
            w_q_b,
            w_uk_t,
            indices,
            eps=eps,
            block_tokens=block_tokens,
            q_pe_lanes=flash_mla.ROPE_LANES,
        )

    op = pallas.jax_op(key, run)

    def fake(
        x, positions, inv_freq, q_norm, kv_norm, w_kv_a, w_q_a, w_q_b, w_uk_t, indices
    ):
        tokens = x.shape[0]
        heads, _, latent = w_uk_t.shape
        rope = w_kv_a.shape[0] - latent
        return (
            x.new_empty(tokens, w_q_a.shape[0]),
            x.new_empty(tokens, heads, latent),
            x.new_empty(tokens, heads, flash_mla.ROPE_LANES),
            x.new_empty(tokens, latent),
            x.new_empty(tokens, rope),
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


def mla_gated_output_op():
    """The fused gated output op (`kernels/mla/gated_output.py`): this
    chip's share of `o_proj(up_project(attn) * sigmoid(linear_gate(x)))`."""
    key = "pallas::mla_gated_output"
    if key in _OPS:
        return _OPS[key]

    def run(
        attn: jax.Array,
        x: jax.Array,
        w_uv: jax.Array,
        w_gate: jax.Array,
        w_o: jax.Array,
    ) -> jax.Array:
        return mla_gated_output.mla_gated_output(attn, x, w_uv, w_gate, w_o)

    op = pallas.jax_op(key, run)

    def fake(attn, x, w_uv, w_gate, w_o):
        return x.new_empty(x.shape[0], w_o.shape[0])

    op.register_fake(fake)
    _OPS[key] = op
    return op


def compact_runs(window: int | None) -> int:
    """Runs in which the SparseCores compact the DSA verify windows' KV
    (`dsa_compact_sc.attend_compacted`) for a layer with this sliding window,
    0 for none: only DSA layers (no window), with speculative decoding, on a
    chip with SparseCores."""
    if window is not None or static_verify_q_len(get_current_vllm_config()) is None:
        return 0
    runs = settings.active().dsa_sc_compact
    if not runs:
        return 0
    info = sparse_core_info(
        "DSA verify windows attend their selected KV without compacting it"
    )
    return runs if info is not None else 0


def program_compact_runs(runs: int, num_tokens: int, min_tokens: int) -> int:
    """`runs` (`compact_runs`) in a program of `num_tokens` scheduled tokens,
    0 below `min_tokens` (`Settings.dsa_sc_compact_min_tokens`). On a v6e, a
    program with any SparseCore call idles the TensorCore ~14 us at its start
    and ~8 us at its end (the drafter's ~9 and ~8 us), and its conditionals
    move XLA's weight prefetches. With one request's window that ties at 1k
    and 8k contexts and wins at 80k."""
    return runs if num_tokens >= min_tokens else 0


def flash_mla_op(layer: HyFlashMLA, window: int | None):
    """The cache write + masked MLA op, shared by the layers with the same
    head count, scales and window."""
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = 1.0
    if layer.kv_cache_quantized_dtype is not None:
        _, scale, _ = impl._get_kv_scales(layer)
        k_scale = float(scale) if scale is not None else 1.0
    # The runner leads the requests after the decodes with the full verify
    # windows, `1 + K` queries each, and ends them at `distribution[1]`; in
    # the drafter's programs they are its own `1 + K` blocks.
    q_len = static_verify_q_len(get_current_vllm_config())
    verify_bq = None if q_len is None else -(-q_len // 8) * 8
    # DSA verify windows over their selected groups, compacted by the
    # SparseCores; the verify call's KV block is the prefill one.
    runs = compact_runs(window)
    min_tokens = settings.active().dsa_sc_compact_min_tokens
    sc_info = get_sparse_core_info() if runs else None
    key = f"h{layer.num_heads}_s{layer.scale:.8g}_k{k_scale}_w{window}_v{verify_bq}"
    key += f"_c{runs}"
    if key in _OPS:
        return _OPS[key]
    mesh = get_vllm_model_wrapper_context().mesh
    sm_scale = layer.scale

    def run(nope, rope, ql_nope, q_pe, kv_c, k_pe, *meta_sinks_words):
        seq_lens, tables, qsl, dist, sinks, sink_col, *words = meta_sinks_words
        compact_verify = None
        # Steps of up to FUSED_WRITE_TOKENS tokens write the latents in the
        # attention call (`write`); larger steps, and those whose SparseCore
        # compaction reads the written caches, write them first.
        stages = program_compact_runs(runs, ql_nope.shape[0], min_tokens)
        write = None
        if ql_nope.shape[0] <= FUSED_WRITE_TOKENS and not (stages and words):
            write = (kv_c, k_pe)
        else:
            nope, rope = tensorcore_kv_write.write_kv(
                nope, rope, kv_c, k_pe, seq_lens, tables, qsl, dist, k_scale=k_scale
            )
        if stages and words:
            assert q_len is not None and sc_info is not None
            compact_verify = functools.partial(
                dsa_compact_sc.attend_compacted,
                words=words[0],
                seq_lens=seq_lens,
                block_tables=tables,
                query_start_loc=qsl,
                distribution=dist,
                cache_nope=nope,
                cache_rope=rope,
                verify_q_len=q_len,
                bkv=_COMPACT_BKV,
                stage_pages=dsa_compact_sc.STAGE_TOKENS // nope.shape[1],
                stages=stages,
                sc_info=sc_info,
            )
        out = flash_mla.hy4_flash_mla(
            ql_nope,
            q_pe,
            nope,
            rope,
            seq_lens,
            tables,
            qsl,
            dist,
            sinks,
            sink_col,
            words[0] if words else None,
            window=window,
            sm_scale=sm_scale,
            k_scale=k_scale,
            prefill_bkv=_COMPACT_BKV,
            verify_bq=verify_bq,
            compact_verify=compact_verify,
            write=write,
        )
        if write is not None:
            out, nope, rope = out
        return nope, rope, out

    def sharded(*args):
        specs = tuple(P() for _ in args)
        return jax.jit(
            shard_map.shard_map(
                run,
                mesh=mesh,
                in_specs=specs,
                out_specs=(P(), P(), P()),
                check_rep=False,
            )
        )(*args)

    if window is None:

        def core(
            nope: jax.Array,
            rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            tables: jax.Array,
            qsl: jax.Array,
            dist: jax.Array,
            sinks: jax.Array,
            sink_col: jax.Array,
            words: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return sharded(
                nope,
                rope,
                ql_nope,
                q_pe,
                kv_c,
                k_pe,
                seq_lens,
                tables,
                qsl,
                dist,
                sinks,
                sink_col,
                words,
            )

    else:

        def core(
            nope: jax.Array,
            rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            tables: jax.Array,
            qsl: jax.Array,
            dist: jax.Array,
            sinks: jax.Array,
            sink_col: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return sharded(
                nope,
                rope,
                ql_nope,
                q_pe,
                kv_c,
                k_pe,
                seq_lens,
                tables,
                qsl,
                dist,
                sinks,
                sink_col,
            )

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_mla_{len(_OPS)}", core, donate_argnums=(0, 1)
    )

    def fake(nope, rope, ql_nope, *args, **kwargs):
        return torch.empty_like(nope), torch.empty_like(rope), torch.empty_like(ql_nope)

    op.register_fake(fake)
    _OPS[key] = op
    return op


def _pool_groups(pool_cache: torch.Tensor) -> int:
    """Groups a page of an IndexPool cache holds (`indexpool.pool_groups`)."""
    return indexpool.pool_groups(pool_cache.shape[1], pool_cache.element_size())


def flash_mla_sharded_op(layer: HyFlashMLA):
    """The cache write and DSA attention over this rank's share of the caches
    (`Settings.dsa_kv_shards`), shared by the layers with the same head count
    and scales: the output over the rank's keys and its log-sum-exp."""
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = 1.0
    if layer.kv_cache_quantized_dtype is not None:
        _, scale, _ = impl._get_kv_scales(layer)
        k_scale = float(scale) if scale is not None else 1.0
    shards = layer.kv_shards
    served = settings.active()
    skip_pages = served.dsa_shard_skip
    # Only the drafter's layers compact (rows a block, 0 for none).
    compact_rows = served.dfly_shard_compact if layer.draft else 0
    sc_info = None
    if compact_rows:
        sc_info = sparse_core_info(
            "the drafter's layers attend their selected KV without compacting it"
        )
    window_context = served.dfly_shard_compact_windows if layer.draft else 0
    key = f"shard{shards}_h{layer.num_heads}_s{layer.scale:.8g}_k{k_scale}"
    key += "_skip" if skip_pages else ""
    if sc_info is not None:
        key += f"_c{compact_rows}"
        if window_context:
            key += f"_w{window_context}"
    if key in _OPS:
        return _OPS[key]
    mesh = get_vllm_model_wrapper_context().mesh
    sm_scale = layer.scale

    def run(nope, rope, ql_nope, q_pe, kv_c, k_pe, seq_lens, tables, qsl, dist, *rest):
        words, rank = rest
        nope, rope = flash_mla.write_kv_sharded(
            nope,
            rope,
            kv_c,
            k_pe,
            seq_lens,
            tables,
            qsl,
            dist,
            rank[0],
            shards=shards,
            k_scale=k_scale,
        )
        out, lse = flash_mla.hy4_flash_mla_sharded(
            ql_nope,
            q_pe,
            nope,
            rope,
            seq_lens,
            tables,
            qsl,
            dist,
            words,
            rank[0],
            shards=shards,
            sm_scale=sm_scale,
            k_scale=k_scale,
            skip_pages=skip_pages,
            compact_prefill=None
            if sc_info is None
            else functools.partial(
                dsa_compact_sc.compact_prefill_blocks,
                shards=shards,
                bq=compact_rows,
                bkv=_SHARD_COMPACT_BKV,
                stage_pages=_SHARD_COMPACT_TOKENS // nope.shape[1],
                sc_info=sc_info,
            ),
            compact_bq=compact_rows or 16,
            compact_bkv=_SHARD_COMPACT_BKV,
            compact_windows=None
            if sc_info is None or not window_context
            else functools.partial(
                dsa_compact_sc.compact_prefill_blocks,
                shards=shards,
                bq=compact_rows,
                bkv=_SHARD_COMPACT_BKV,
                stage_pages=_SHARD_COMPACT_WINDOW_TOKENS // nope.shape[1],
                sc_info=sc_info,
            ),
            compact_windows_min_context=window_context or 16384,
        )
        return nope, rope, out, lse

    def core(
        nope: jax.Array,
        rope: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        tables: jax.Array,
        qsl: jax.Array,
        dist: jax.Array,
        words: jax.Array,
        rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        args = (nope, rope, ql_nope, q_pe, kv_c, k_pe, seq_lens, tables, qsl, dist)
        args += (words, rank)
        return jax.jit(
            shard_map.shard_map(
                run,
                mesh=mesh,
                in_specs=tuple(P() for _ in args),
                out_specs=(P(), P(), P(), P()),
                check_rep=False,
            )
        )(*args)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_mla_shard_{len(_OPS)}", core, donate_argnums=(0, 1)
    )

    def fake(nope, rope, ql_nope, *args, **kwargs):
        lse = ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32)
        return (
            torch.empty_like(nope),
            torch.empty_like(rope),
            torch.empty_like(ql_nope),
            lse,
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


@dataclasses.dataclass(frozen=True)
class IndexPoolOpSpec:
    """What a DSA layer's IndexPool ops are built for
    (`attention.HyFlashIndexer`)."""

    theta: float
    eps: float
    group_topk: int
    # Tokens of a full verify window, or None (`static_verify_q_len`).
    verify_q_len: int | None
    # `Settings.indexpool_sc_share`, `indexpool_verify_pages`,
    # `indexpool_sc_single_buffer`, `indexpool_split_verify` and
    # `indexpool_fp8`.
    sc_share: int
    verify_pages: int
    sc_single: bool
    split_verify: int
    fp8: bool


def _indexpool_key(spec: IndexPoolOpSpec, kind: str) -> str:
    verify_q_len = spec.verify_q_len
    sc_share = spec.sc_share
    pages = spec.verify_pages
    return (
        (
            f"pallas::hy_v4_flash_indexpool{kind}_t{spec.theta:.6g}_e{spec.eps:.3g}"
            f"_g{spec.group_topk}_v{verify_q_len}_sc{sc_share}"
            + (f"_vp{pages}" if pages > 1 else "")
            + ("_sc1" if spec.sc_single else "")
            + ("_sv" if spec.split_verify and kind == "_select" else "")
            + ("_fp8" if spec.fp8 else "")
        )
        .replace(".", "p")
        .replace("+", "")
        .replace("-", "m")
    )


def indexpool_op(spec: IndexPoolOpSpec):
    """A DSA layer's IndexPool op: the pool update, then the groups each
    row's query selects."""
    # The full verify windows share selection blocks, and the SparseCores
    # select some prefill blocks (`select_groups`).
    verify_q_len = spec.verify_q_len
    sc_share = spec.sc_share
    key = _indexpool_key(spec, "")
    op = _OPS.get(key)
    if op is not None:
        return op
    theta, eps, group_topk = spec.theta, spec.eps, spec.group_topk
    verify_pages = max(1, spec.verify_pages)
    sc_single = spec.sc_single

    def run(
        query: jax.Array,
        head_weights: jax.Array,
        token_keys: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        distribution: jax.Array,
        tail_cache: jax.Array,
        pool_cache: jax.Array,
        key_value: jax.Array,
        key_gate: jax.Array,
        ape: jax.Array,
        key_norm: jax.Array,
        indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        meta = (seq_lens, block_tables, query_start_loc, distribution)
        tail_cache, pool_cache = indexpool.update_pool(
            tail_cache,
            pool_cache,
            token_keys,
            *meta,
            key_value,
            key_gate,
            ape,
            key_norm,
            indices,
            theta=theta,
            eps=eps,
        )
        words = indexpool.select_groups(
            query,
            head_weights,
            pool_cache,
            *meta,
            theta=theta,
            group_topk=group_topk,
            verify_q_len=verify_q_len,
            verify_pages=verify_pages,
            sparse_core_share=sc_share,
            sparse_core_single_buffer=sc_single,
        )
        return words, tail_cache, pool_cache

    op = pallas.jax_op(key, run, donate_argnums=(7, 8))

    def fake(
        query,
        head_weights,
        token_keys,
        seq_lens,
        block_tables,
        query_start_loc,
        distribution,
        tail_cache,
        pool_cache,
        *args,
    ):
        pages_per_seq = block_tables.shape[0] // seq_lens.shape[0]
        words = indexpool.mask_words(pages_per_seq * _pool_groups(pool_cache))
        return (
            torch.empty(
                (query.shape[0], 1, words), dtype=torch.int32, device=query.device
            ),
            torch.empty_like(tail_cache),
            torch.empty_like(pool_cache),
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


def indexpool_split_ops(spec: IndexPoolOpSpec):
    """Sequence-parallel steps: the pool update (every rank) and the
    selection of this rank's rows (`sequence_parallel.row_ranges`), as two
    ops; the selection reads the updated pool and donates nothing."""
    verify_q_len = spec.verify_q_len
    sc_share = spec.sc_share
    update_key, select_key = (
        _indexpool_key(spec, "_update"),
        _indexpool_key(spec, "_select"),
    )
    update_op, select_op = _OPS.get(update_key), _OPS.get(select_key)
    if update_op is not None and select_op is not None:
        return update_op, select_op
    theta, eps, group_topk = spec.theta, spec.eps, spec.group_topk
    verify_pages = max(1, spec.verify_pages)
    sc_single = spec.sc_single
    split_verify = spec.split_verify > 0

    def update(
        token_keys: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        distribution: jax.Array,
        tail_cache: jax.Array,
        pool_cache: jax.Array,
        key_value: jax.Array,
        key_gate: jax.Array,
        ape: jax.Array,
        key_norm: jax.Array,
        indices: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return indexpool.update_pool(
            tail_cache,
            pool_cache,
            token_keys,
            seq_lens,
            block_tables,
            query_start_loc,
            distribution,
            key_value,
            key_gate,
            ape,
            key_norm,
            indices,
            theta=theta,
            eps=eps,
        )

    def select(
        query: jax.Array,
        head_weights: jax.Array,
        pool_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        distribution: jax.Array,
        row_ranges: jax.Array,
    ) -> jax.Array:
        return indexpool.select_groups(
            query,
            head_weights,
            pool_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            distribution,
            theta=theta,
            group_topk=group_topk,
            verify_q_len=verify_q_len,
            verify_pages=verify_pages,
            sparse_core_share=sc_share,
            sparse_core_single_buffer=sc_single,
            row_ranges=row_ranges,
            split_verify=split_verify,
        )

    update_op = pallas.jax_op(update_key, update, donate_argnums=(5, 6))
    update_op.register_fake(
        lambda *args: (torch.empty_like(args[5]), torch.empty_like(args[6]))
    )
    select_op = pallas.jax_op(select_key, select)

    def select_fake(query, head_weights, pool_cache, seq_lens, block_tables, *args):
        pages_per_seq = block_tables.shape[0] // seq_lens.shape[0]
        words = indexpool.mask_words(pages_per_seq * _pool_groups(pool_cache))
        return torch.empty(
            (query.shape[0], 1, words), dtype=torch.int32, device=query.device
        )

    select_op.register_fake(select_fake)
    _OPS[update_key], _OPS[select_key] = update_op, select_op
    return update_op, select_op
