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
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp_heads,
    msa_fp4,
    qk_norm_rope,
)

_logged: list[int] = []

# qk_norm_rope_large_block (r5 668ab7b14d): calls of more than this many
# tokens (the 8192-token prefill chunk) take 1024-token blocks. tpu7x at 8192
# tokens: 28.8 vs 34.3 us for the query heads, 15.4 vs 24.1 us for the KV
# heads, same bits. Smaller calls keep the kernel's default block.
_LARGE_CALL_TOKENS = 6144
_LARGE_CALL_BLOCK = 1024
# Calls whose qkv rows take at most this many bytes (decode steps: 512 TP8
# rows of 2688 bf16 columns are 2.6 MiB) run as one block rather than in the
# kernel's 256-token blocks; wider calls (every head on one rank) keep them,
# as the kernel's VMEM grows with the block. tpu7x, MiniMax M3 decode shape
# (8 q heads, 4 KV heads, rotated e4m3 q), kernel at 288 / 352 / 448 tokens:
# 3.60 / 3.67 / 3.77 us in 256-token blocks, 2.19 / 2.44 / 2.80 us as one block.
_WHOLE_CALL_BYTES = 3 << 20


def _block_kw(qkv: jax.Array) -> dict[str, int]:
    """The kernel's ``block_tokens`` for a call on rows ``qkv``
    (qk_norm_rope_block_tokens / qk_norm_rope_large_block, else one block up
    to `_WHOLE_CALL_BYTES`), if not default."""
    num_tokens = qkv.shape[0]
    block = int(model_plan.value("qk_norm_rope_block_tokens"))
    if block <= 0 and qkv.size * qkv.dtype.itemsize <= _WHOLE_CALL_BYTES:
        # Rows are independent: same bits as any block.
        return {"block_tokens": num_tokens}
    if (
        block <= 0
        and model_plan.value("qk_norm_rope_large_block")
        and num_tokens > _LARGE_CALL_TOKENS
    ):
        block = _LARGE_CALL_BLOCK
    kw = {}
    if block > 0 and num_tokens >= block:
        # Rows are independent (per-row norm, exact 0/+-1 rope products):
        # same bits at any block.
        kw["block_tokens"] = block
        if not _logged:
            _logged.append(block)
            print(
                f"qk_norm_rope_block_tokens=1: qk norm + rope "
                f"in {block}-token blocks",
                flush=True,
            )
    return kw


_KERNELS = {
    "all": qk_norm_rope.qk_norm_rope,
    "kv": qk_norm_rope.qk_norm_rope_kv,
    "q": qk_norm_rope.qk_norm_rope_q,
}


def _e4m3_queries(e4m3_dcp: int, part: str, num_tokens: int) -> bool:
    """Whether q comes out e4m3: pre-rotated queries of a step whose DCP
    group of `e4m3_dcp` ranks takes them as e4m3
    (`msa_dcp_heads.queries_arrive_e4m3`) take that cast here instead of in
    a pass of its own."""
    return (
        part != "kv"
        and msa_fp4.queries_prerotated(e4m3_dcp > 0, num_tokens)
        and msa_dcp_heads.queries_arrive_e4m3(num_tokens, e4m3_dcp)
    )


@functools.cache
def get_qk_norm_rope_op(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_head_major: bool,
    rotate_queries: bool = False,
    rotate_all_steps: bool = False,
    part: str = "all",
    e4m3_dcp: int = 0,
) -> Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]:
    """`qk_norm_rope.qk_norm_rope` as a torch op, built once per config from
    module ``__init__`` (as `ops.msa.get_msa_op`). `rotate_queries`: q and
    index_q come out rotated on steps that `msa_fp4.queries_prerotated`.
    `rotate_all_steps` (pp_prefill_q_prerotate): on every step, q in its
    own layout (`msa_fp4.norm_rope_rotation`). `e4m3_dcp` (the layer's DCP
    degree, with `rotate_queries`): q comes out e4m3 on steps that
    `_e4m3_queries`. ``part`` "kv" / "q" takes only those columns of qkv and
    returns only their heads (`qk_norm_rope.qk_norm_rope_kv` / `_q`); without
    rotation or e4m3 q that is `get_qk_norm_rope_part_op`."""
    if part != "all" and not rotate_queries and not rotate_all_steps and not e4m3_dcp:
        return get_qk_norm_rope_part_op(
            num_heads, num_kv_heads, head_dim, eps, q_head_major, part
        )
    kernel = _KERNELS[part]

    def _norm_rope(qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array):
        kw = _block_kw(qkv)
        num_tokens = qkv.shape[0]
        # Pre-rotated decode q feeds the DCP query all-gather, whose operand
        # is laid out head-major: the kernel writes it so, and the token-major
        # view returned is a transpose of it (no relayout copy of q). With
        # rotate_all_steps q keeps its layout.
        rotate, head_major = msa_fp4.norm_rope_rotation(
            rotate_queries, rotate_all_steps, q_head_major, num_tokens
        )
        if part == "kv":
            head_major = q_head_major
        if _e4m3_queries(e4m3_dcp, part, num_tokens):
            kw["q_dtype"] = jnp.float8_e4m3fn
        res = kernel(
            qkv,
            cos_sin,
            weight,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=eps,
            q_head_major=head_major,
            rotate=rotate,
            **kw,
        )
        if head_major and not q_head_major:
            if part == "q":
                return res.transpose(1, 0, 2).reshape(num_tokens, num_heads * head_dim)
            q, *rest = res
            q = q.transpose(1, 0, 2).reshape(num_tokens, num_heads * head_dim)
            return (q, *rest)
        return res

    # jax_op reads the return annotation: one per part.
    if part == "q":

        def _norm_rope_jax(
            qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array
        ) -> jax.Array:
            return _norm_rope(qkv, cos_sin, weight)

    elif part == "kv":

        def _norm_rope_jax(
            qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _norm_rope(qkv, cos_sin, weight)

    else:

        def _norm_rope_jax(
            qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            return _norm_rope(qkv, cos_sin, weight)

    suffix = "" if part == "all" else f"_{part}"
    if e4m3_dcp:
        suffix += f"_q8d{e4m3_dcp}"
    op = pallas.jax_op(
        f"pallas::minimax_m3_qk_norm_rope{suffix}_q{num_heads}_kv{num_kv_heads}"
        f"_d{head_dim}_e{eps!r}_hm{int(q_head_major)}"
        f"{'_qr' if rotate_queries else ''}"
        f"{'_qra' if rotate_all_steps else ''}".replace(".", "p").replace("-", "m"),
        _norm_rope_jax,
    )

    def _fake(qkv, cos_sin, weight):
        num_tokens = qkv.shape[0]
        q_shape = (
            (num_heads, num_tokens, head_dim)
            if q_head_major
            else (num_tokens, num_heads * head_dim)
        )
        q = qkv.new_empty(q_shape)
        if _e4m3_queries(e4m3_dcp, part, num_tokens):
            q = q.to(torch.float8_e4m3fn)
        if part == "q":
            return q
        kv = qkv.new_empty((num_tokens, num_kv_heads * head_dim))
        heads = (
            kv,
            torch.empty_like(kv),
            torch.empty_like(kv),
            qkv.new_empty((num_tokens, head_dim)),
        )
        return heads if part == "kv" else (q, *heads)

    op.register_fake(_fake)
    return op


@functools.cache
def get_qk_norm_rope_part_op(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_head_major: bool,
    part: str,
) -> Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]:
    """`get_qk_norm_rope_op`'s kernel over part of qkv's columns
    (sp_kv_first, r5 1c0f03f749): ``part`` "kv" takes ``[k | v | index_q |
    index_k]`` and returns those four heads (`qk_norm_rope.qk_norm_rope_kv`),
    "q" takes the query columns and returns q (`qk_norm_rope.qk_norm_rope_q`;
    never rotated). ``weight`` is the full table. Same bits as the full op."""
    kw0 = dict(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eps=eps,
        q_head_major=q_head_major,
    )
    # jax_op reads the return annotation: one function per part.
    if part == "q":

        def _norm_rope_jax(
            qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array
        ) -> jax.Array:
            return qk_norm_rope.qk_norm_rope_q(
                qkv, cos_sin, weight, **kw0, **_block_kw(qkv)
            )

    elif part == "kv":

        def _norm_rope_jax(
            qkv: jax.Array, cos_sin: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return qk_norm_rope.qk_norm_rope_kv(
                qkv, cos_sin, weight, **kw0, **_block_kw(qkv)
            )

    else:
        raise ValueError(f"qk norm + rope part {part!r} is not 'q' or 'kv'")

    op = pallas.jax_op(
        f"pallas::minimax_m3_qk_norm_rope_{part}_q{num_heads}_kv{num_kv_heads}"
        f"_d{head_dim}_e{eps!r}_hm{int(q_head_major)}".replace(".", "p").replace(
            "-", "m"
        ),
        _norm_rope_jax,
    )

    def _fake(qkv, cos_sin, weight):
        num_tokens = qkv.shape[0]
        if part == "q":
            return qkv.new_empty(
                (num_heads, num_tokens, head_dim)
                if q_head_major
                else (num_tokens, num_heads * head_dim)
            )
        kv = qkv.new_empty((num_tokens, num_kv_heads * head_dim))
        return (
            kv,
            torch.empty_like(kv),
            torch.empty_like(kv),
            qkv.new_empty((num_tokens, head_dim)),
        )

    op.register_fake(_fake)
    return op
