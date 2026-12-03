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
"""Torch entry point for the fused qk norm + rope kernel."""

import functools
from collections.abc import Callable

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope


_logged: list[int] = []


@functools.cache
def get_qk_norm_rope_op(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_head_major: bool,
    rotate_q: bool = False,
    extra_index_heads: int = 0,
    piece_ranks: int = 0,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    """`qk_norm_rope.qk_norm_rope` as a torch op, built once per config from
    module ``__init__`` (as `ops.msa.get_msa_op`). `rotate_q`: q comes out
    rotated (`msa_fp4.rotate_queries`, TPU_MINIMAX_M3_QK_NORM_ROPE_ROTATE_Q).
    `extra_index_heads`: the op takes a fourth input ``[T, E * D]``, the other
    lanes' index heads, and returns them normed and rotated as a sixth output
    (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q, `qk_norm_rope.qk_norm_rope`).
    TPU_MINIMAX_M3_QK_NORM_ROPE_V2 (read here, once per op): the kernel's
    `steps_v2` grid steps; with `piece_ranks` (only under it) the op takes
    ``qkv`` as the two row pieces of a sequence-parallel step over that many
    ranks, then the rest."""
    from vllm_torchtpu import envs

    steps_v2 = bool(envs.TPU_MINIMAX_M3_QK_NORM_ROPE_V2)
    if piece_ranks and (not steps_v2 or rotate_q or extra_index_heads):
        raise ValueError("piece_ranks needs TPU_MINIMAX_M3_QK_NORM_ROPE_V2, plain q")

    def _norm_rope_impl(
        qkv,
        cos_sin: jax.Array,
        weight: jax.Array,
        extra: jax.Array | None,
    ) -> tuple[jax.Array, ...]:
        block = int(envs.TPU_MINIMAX_M3_QK_NORM_ROPE_BLOCK_TOKENS)
        num_tokens = sum(x.shape[0] for x in qkv) if isinstance(qkv, tuple) else qkv.shape[0]
        kw = {"steps_v2": True} if steps_v2 else {}
        if piece_ranks:
            kw["piece_ranks"] = piece_ranks
        if block > 0 and num_tokens >= block:
            # Rows are independent (per-row norm, exact 0/+-1 rope products):
            # same bits at any block.
            kw["block_tokens"] = block
            if not _logged:
                _logged.append(block)
                print(
                    f"TPU_MINIMAX_M3_QK_NORM_ROPE_BLOCK_TOKENS=1: qk norm + rope "
                    f"in {block}-token blocks",
                    flush=True,
                )
        return qk_norm_rope.qk_norm_rope(
            qkv,
            cos_sin,
            weight,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=eps,
            q_head_major=q_head_major,
            rotate_q=rotate_q,
            extra=extra,
            **kw,
        )

    def _norm_rope_jax(
        qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, ...]:
        return _norm_rope_impl(qkv, cos_sin, weight, None)

    def _norm_rope_pieces_jax(
        qkv0: jax.Array, qkv1: jax.Array, cos_sin: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, ...]:
        return _norm_rope_impl((qkv0, qkv1), cos_sin, weight, None)

    def _norm_rope_xq_jax(
        qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array, extra: jax.Array
    ) -> tuple[jax.Array, ...]:
        return _norm_rope_impl(qkv, cos_sin, weight, extra)

    op = pallas.jax_op(
        f"pallas::minimax_m3_qk_norm_rope_q{num_heads}_kv{num_kv_heads}_d{head_dim}"
        f"_e{eps!r}_hm{int(q_head_major)}{'_rq' if rotate_q else ''}"
        f"{f'_xq{extra_index_heads}' if extra_index_heads else ''}"
        f"{'_v2' if steps_v2 else ''}{f'_pieces{piece_ranks}' if piece_ranks else ''}".replace(
            ".", "p"
        ).replace("-", "m"),
        _norm_rope_xq_jax
        if extra_index_heads
        else _norm_rope_pieces_jax
        if piece_ranks
        else _norm_rope_jax,
    )

    def _fake(qkv, cos_sin, weight, extra=None):
        num_tokens = qkv.shape[0]
        q_shape = (
            (num_heads, num_tokens, head_dim)
            if q_head_major
            else (num_tokens, num_heads * head_dim)
        )
        kv = qkv.new_empty((num_tokens, num_kv_heads * head_dim))
        out = (
            qkv.new_empty(q_shape),
            kv,
            torch.empty_like(kv),
            torch.empty_like(kv),
            qkv.new_empty((num_tokens, head_dim)),
        )
        if extra is not None:
            out += (torch.empty_like(extra),)
        return out

    def _fake_xq(qkv, cos_sin, weight, extra):
        return _fake(qkv, cos_sin, weight, extra)

    def _fake_pieces(qkv0, qkv1, cos_sin, weight):
        return _fake(torch.cat([qkv0, qkv1]), cos_sin, weight)

    op.register_fake(
        _fake_xq if extra_index_heads else _fake_pieces if piece_ranks else _fake
    )
    return op
