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
"""The DCP heads merge of `msa_dcp_heads.merge_partials` (several KV heads
per DCP group) as one Pallas call per rank and layer.

The served merge of a decode step is an all-gather of the LSEs, a weighting
pass, a bf16 reduce-scatter of the ``[dcp * Hl, T, D]`` weighted partials
and an unrotation (four ops, ~32 us per layer at c64 T=256). The all-to-all
merge (`msa_dcp_heads._merge_partials_a2a`) is two all-to-alls plus
`msa_dcp.merge_partials`.

`merge_partials_remote` runs the all-to-all merge in one call, inside a
``shard_map`` over the DCP group:

1. barrier with the ``dcp - 1`` peers;
2. remote DMAs of head block ``d`` of this rank's bf16 partials (straight
   from HBM) and of its f32 LSEs into rank ``d``'s VMEM slot ``[rank]``,
   and local copies of its own block;
3. the LSE weights of every rank once all LSEs are in, then the f32 sum of
   the weighted partials in rank order ``0 .. dcp - 1`` as each rank's
   block arrives, rounded once to bf16 and unrotated per head
   (`msa_dcp._merge_partials_kernel`'s arithmetic, in the same order).

The result is bitwise equal to `_merge_partials_a2a` (same products, same
summation order, same rounding); the bf16 reduce-scatter merge rounds each
weighted partial to bf16 and sums in bf16, so it differs in the last bits.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4

ENV = "TPU_MINIMAX_M3_DCP_MERGE_PALLAS_MAX_TOKENS"
# The barrier semaphore id shared with the other DCP kernels (every use
# waits for data its peers send after their own barrier).
_COLLECTIVE_ID = msa_dcp_fused._COLLECTIVE_ID
# Steps are whole 8-row tiles.
ROW_MULTIPLE = 8
MAX_TOKENS = 1024
_VMEM_LIMIT_BYTES = 32 * 1024 * 1024
_PART, _LSE = 0, 1
# Sum each rank's terms as its block lands (see `merge_partials_remote`).
PIPELINED = False


def eligible(num_tokens: int, num_heads: int, head_dim: int, dcp: int, limit: int) -> bool:
    """Whether a merge of ``[num_heads, num_tokens, head_dim]`` partials
    over `dcp` ranks takes the call (``limit``: the env's row cap)."""
    return (
        0 < num_tokens <= min(limit, MAX_TOKENS)
        and num_tokens % ROW_MULTIPLE == 0
        and dcp > 1
        and num_heads % dcp == 0
        and head_dim % 128 == 0
    )


def _body(rank_ref, out_hbm, lse_hbm, hadamard_ref, o_ref, recv_o, recv_lse, acc,
          send_sem, recv_sem, local_sem, *, axis, dcp, interpret, pipelined):
    """``out_hbm [dcp * Hl, T, D]`` bf16 partials (HBM), ``lse_hbm [dcp, T,
    Hl]`` f32 (HBM, block ``d`` = rank ``d``'s heads), ``hadamard_ref [D,
    D]``, ``o_ref [T, Hl * D]``; scratch ``recv_o [dcp, Hl, T, D]``,
    ``recv_lse [dcp, T, Hl]``, ``acc [Hl, T, D]`` f32."""
    _, num_heads, num_tokens, head_dim = recv_o.shape
    me = rank_ref[0]
    peers = range(1, dcp)  # offsets: peer (me + k) % dcp

    def peer(k):
        return jax.lax.rem(me + k, dcp)

    def remote(src, dst, kind, k):
        return msa_dcp_fused._remote(
            src, dst, send_sem.at[kind, k], recv_sem.at[kind, k], axis, peer(k),
            interpret,
        )

    if not interpret:  # the CPU interpreter runs the ranks in lockstep
        barrier = pltpu.get_barrier_semaphore()
        for k in peers:
            pl.semaphore_signal(
                barrier, inc=1, device_id={axis: peer(k)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, dcp - 1)

    def heads(r):
        return pl.ds(pl.multiple_of(r * num_heads, num_heads), num_heads)

    # LSEs first (small), then the partials.
    for k in peers:
        remote(lse_hbm.at[peer(k)], recv_lse.at[me], _LSE, k).start()
    for k in peers:
        remote(out_hbm.at[heads(peer(k))], recv_o.at[me], _PART, k).start()
    own_lse = pltpu.make_async_copy(lse_hbm.at[me], recv_lse.at[me], local_sem.at[0])
    own_part = pltpu.make_async_copy(out_hbm.at[heads(me)], recv_o.at[me], local_sem.at[1])
    own_lse.start()
    own_part.start()
    own_lse.wait()
    for k in peers:
        msa_dcp_fused._wait(recv_lse.at[0], recv_sem.at[_LSE, k])

    # `msa_dcp._merge_partials_kernel`: torch.logsumexp over the ranks; a
    # token no rank attended (every lse -inf) gets NaN weights -> zeros.
    lse = recv_lse[...]  # [dcp, T, Hl]
    peak = jnp.max(lse, axis=0)
    peak = jnp.where(jnp.isinf(peak), 0.0, peak)
    total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
    weight = jnp.exp(lse - total[None])
    weight = jnp.where(weight > 0, weight, 0.0)

    def finish(h, merged):
        merged = merged.astype(o_ref.dtype)
        merged = jnp.dot(merged, hadamard_ref[...], preferred_element_type=jnp.float32)
        merged = (merged * (1.0 / head_dim)).astype(o_ref.dtype)
        o_ref[:, h * head_dim : (h + 1) * head_dim] = merged

    def term(r, h):
        # A plain product: a rank that attended nothing for a token has a
        # zero partial, never NaN.
        w = jnp.broadcast_to(weight[r, :, h : h + 1], (num_tokens, head_dim))
        return recv_o[r, h].astype(jnp.float32) * w

    if not pipelined:
        # Every block in, then `msa_dcp._merge_partials_kernel`'s loop.
        own_part.wait()
        for k in peers:
            msa_dcp_fused._wait(recv_o.at[0], recv_sem.at[_PART, k])
        for h in range(num_heads):
            merged = None
            for r in range(dcp):
                t = term(r, h)
                merged = t if merged is None else merged + t
            finish(h, merged)
    else:
        # The same sum in rank order, each rank's terms added as its block
        # lands (the f32 partial sums kept in `acc`).
        for r in range(dcp):
            src_k = jax.lax.rem(me - r + dcp, dcp)  # rank r sent with offset src_k

            @pl.when(src_k == 0)
            def _():
                own_part.wait()

            for k in peers:

                @pl.when(src_k == k)
                def _(k=k):
                    msa_dcp_fused._wait(recv_o.at[0], recv_sem.at[_PART, k])

            for h in range(num_heads):
                if r == 0:
                    acc[h] = term(r, h)
                elif r < dcp - 1:
                    acc[h] = acc[h] + term(r, h)
                else:
                    finish(h, acc[h] + term(r, h))

    for k in peers:
        msa_dcp_fused._wait(recv_lse.at[0], send_sem.at[_LSE, k])
        msa_dcp_fused._wait(recv_o.at[0], send_sem.at[_PART, k])


def vmem_bytes(num_tokens: int, num_heads: int = 8, head_dim: int = 128, dcp: int = 4) -> int:
    """VMEM of the call ((8, 128)-tile padding): received partials, f32
    accumulator, output, LSEs and the Hadamard matrix."""
    t, hl, d = num_tokens, num_heads, head_dim
    lanes = -(-hl // 128) * 128
    return (
        dcp * hl * t * d * 2  # recv_o bf16
        + hl * t * d * 4  # acc
        + t * hl * d * 2  # out
        + dcp * (-(-t // 8) * 8) * lanes * 4  # recv_lse
        + d * d * 2
    )


@functools.partial(jax.jit, static_argnames=("axis", "dcp", "interpret", "pipelined"))
def merge_partials_remote(
    out: jax.Array,
    lse: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    interpret: bool = False,
    pipelined: bool = PIPELINED,
) -> jax.Array:
    """`msa_dcp_heads._merge_partials_a2a` in one Pallas call per rank,
    inside a ``shard_map`` over `axis` (the DCP group, `dcp` ranks): this
    rank's (``rank``, ``int32[1]``) head-major partials ``out [dcp * Hl, T,
    D]`` bf16 (4-bit cache: rotated basis) and ``lse [dcp * Hl, T]`` ->
    its heads' merged, unrotated output ``[T, Hl, D]``, bitwise equal to
    the all-to-all merge. `pipelined`: sum each rank's terms as its block
    lands (f32 partial sums in VMEM) instead of after the last block."""
    num_heads_all, num_tokens, head_dim = out.shape
    if num_heads_all % dcp:
        raise ValueError(f"{num_heads_all} heads over dcp={dcp}")
    num_heads = num_heads_all // dcp
    # token-major LSE blocks per destination rank, as the all-to-all merge
    # sends them: [dcp, T, Hl]
    lses = lse.astype(jnp.float32).reshape(dcp, num_heads, num_tokens).transpose(0, 2, 1)
    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16)
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(1,),
        in_specs=[hbm, hbm, vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((dcp, num_heads, num_tokens, head_dim), out.dtype),
            pltpu.VMEM((dcp, num_tokens, num_heads), jnp.float32),
            pltpu.VMEM(
                (num_heads, num_tokens, head_dim) if pipelined else (8, 128),
                jnp.float32,
            ),
            pltpu.SemaphoreType.DMA((2, dcp)),
            pltpu.SemaphoreType.DMA((2, dcp)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    merged = pl.pallas_call(
        functools.partial(
            _body, axis=axis, dcp=dcp, interpret=interpret, pipelined=pipelined
        ),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), out.dtype),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=msa_dcp_fused._INTERPRET if interpret else False,
        name="minimax_m3_msa_dcp_merge_remote",
    )(rank, out, lses, hadamard)
    return merged.reshape(num_tokens, num_heads, head_dim)
