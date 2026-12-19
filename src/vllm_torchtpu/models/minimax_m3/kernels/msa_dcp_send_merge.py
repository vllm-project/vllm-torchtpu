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
"""The MSA DCP head merge of a decode step with its transfers under the
attention (TPU_MINIMAX_M3_DCP_SEND_MERGE).

`msa_dcp_merge_rh` starts moving the partials once the attention call has
written all of them, and the step waits for its three hops and merges. Here
the attention call itself (`msa_attention_lse._attention_call` `dcp_send`)
sends each KV head's two head blocks of the partial and their LSEs straight
to the blocks' owners as soon as that head's grid step ends, while the next
heads attend. Each rank attends the KV heads in a rotated order that ends
with its own (`rotation`), so the copies of the last grid step stay on the
chip (to itself and its sibling core) and every chip-to-chip copy runs under
attention. The call ends once the 7 peers' blocks of the rank's heads have
landed; `finish` then merges the 8
partials of its head block in f32 with `msa_dcp_merge_rh._call_direct`'s
arithmetic (the bits of the one-hop merge) and unrotates them.

The blocks move once, raw (bf16 partials, f32 LSEs), as in the one-hop
merge: 6 of a rank's 7 blocks cross chips, twice the chip-to-chip bytes of
the tree, which only pays while the attention left to run covers them.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4

BF16, F32 = jnp.bfloat16, jnp.float32
ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE"
DCP = 8
_LANES = 128


def applies(num_tokens: int, num_q_heads: int, num_kv_heads: int, head_dim: int,
            dcp: int) -> bool:
    """Whether a DCP-attention decode step of `num_tokens` rows merges by
    `finish` (TPU_MINIMAX_M3_DCP_SEND_MERGE token intervals, read at trace
    time): 8 ranks, each KV head's query heads whole head blocks of 128-dim
    heads."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

    spans = msa_dcp_heads._token_intervals(ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE)
    local = num_q_heads // dcp
    return (
        dcp == DCP
        and num_q_heads % dcp == 0
        and (num_q_heads // num_kv_heads) % local == 0
        and head_dim == _LANES
        and any(lo <= num_tokens <= hi for lo, hi in spans)
    )


def rotation(rank: jax.Array, num_q_heads: int, num_kv_heads: int, dcp: int) -> jax.Array:
    """The attention's KV head rotation of `rank`: its KV head ``h`` is the
    group's ``(h + rotation) % G``, so the last is the one owning the rank's
    head block."""
    blocks = (num_q_heads // num_kv_heads) // (num_q_heads // dcp)
    # A non-negative rank: truncating division, no floor fix-ups.
    return jax.lax.rem(jax.lax.div(jnp.asarray(rank, jnp.int32), blocks) + 1, num_kv_heads)


def spec(axis: str, dcp: int) -> msa_attention_lse.DcpSend:
    return msa_attention_lse.DcpSend(dcp=dcp, axis=axis)


@functools.cache
def _call(num_q_heads: int, num_kv_heads: int, num_tokens: int, lse_cols: int,
          head_dim: int, dcp: int, interpret: bool):
    local = num_q_heads // dcp
    q_per_head = num_q_heads // num_kv_heads
    blocks = q_per_head // local
    own_base = (num_kv_heads - 1) * q_per_head  # the last KV head is the rank's own
    T, D = num_tokens, head_dim
    tp = -(-T // _LANES) * _LANES
    rows = dcp * local  # weight rows: rank r's head h at r * local + h

    def kernel(rank_ref, o_hbm, lse_hbm, recv_hbm, recv_lse_hbm, had_ref, y_ref, part_o,
               part_l, fac_ref, sems):
        me = rank_ref[0]
        mine = pl.ds(pl.multiple_of(own_base + jax.lax.rem(me, blocks) * local, local), local)
        copies = [
            pltpu.make_async_copy(o_hbm.at[mine], part_o.at[me], sems.at[0, 0]),
            pltpu.make_async_copy(lse_hbm.at[mine], part_l.at[me], sems.at[0, 1]),
        ]
        for c in copies:
            c.start()
        for k in range(1, dcp):
            d = jax.lax.rem(me + k, dcp)
            for n, (src, dst) in enumerate(((recv_hbm.at[d], part_o.at[d]),
                                            (recv_lse_hbm.at[d], part_l.at[d]))):
                c = pltpu.make_async_copy(src, dst, sems.at[1, n])
                c.start()
                copies.append(c)
        for c in copies:
            c.wait()

        # `msa_dcp_merge_rh._call_direct`'s arithmetic (keep the two in step).
        lse = part_l[...][:, :, :T]  # [DCP, local, T]
        peak = jnp.max(lse, axis=0)
        peak = jnp.where(jnp.isinf(peak), 0.0, peak)
        total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
        weight = jnp.exp(lse - total[None])
        weight = jnp.where(weight > 0, weight, 0.0)  # NaN (no rank attended) -> 0
        fac_ref[:, :T] = weight.reshape(rows, T)
        fac = fac_ref[...].T  # [tp, rows]: a weight column per (rank, head)
        hadamard = had_ref[...]
        for h in range(local):
            merged = None
            for r in range(dcp):
                col = r * local + h
                term = part_o[r, h].astype(F32) * fac[:T, col:col + 1]
                merged = term if merged is None else merged + term
            o = jnp.dot(merged.astype(BF16), hadamard, preferred_element_type=F32)
            y_ref[:, h * D:(h + 1) * D] = (o * (1.0 / D)).astype(BF16)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    vmem_bytes = (dcp * local * (T * D * 2 + lse_cols * 4) + rows * tp * 4 + tp * rows * 4
                  + T * local * D * 2 + D * D * 2)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_spec, any_spec, hbm, hbm, vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((dcp, local, T, D), BF16),  # every rank's partials of my heads
                pltpu.VMEM((dcp, local, lse_cols), F32),  # and their LSEs
                pltpu.VMEM((rows, tp), F32),  # fac_ref: weight rows
                pltpu.SemaphoreType.DMA((2, 2)),  # own / peers' loads, o / lse
            ],
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=2 * vmem_bytes + (4 << 20)),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_send_merge",
    )


def finish(out: jax.Array, lse: jax.Array, recv: jax.Array, recv_lse: jax.Array,
           rank: jax.Array, *, num_kv_heads: int, interpret: bool = False) -> jax.Array:
    """This rank's heads ``[T, H / dcp, D]`` bf16, unrotated, of the LSE merge
    of the partials an attention call with `dcp_send` sent: its own partial
    ``out [H, T, D]``, ``lse [H, >= T]`` (in the call's rotated head order,
    `rotation`) and the peers' head blocks in ``recv [dcp, H / dcp, T, D]``,
    ``recv_lse [dcp, H / dcp, >= T]``."""
    num_q_heads, num_tokens, head_dim = out.shape
    dcp = recv.shape[0]
    lse_cols = recv_lse.shape[2]
    if lse.shape[1] != lse_cols:  # the call's lse lanes, padded past 128 tokens
        lse = jnp.pad(lse, ((0, 0), (0, lse_cols - lse.shape[1])))
    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim).T, BF16)
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    y = _call(num_q_heads, num_kv_heads, num_tokens, lse_cols, head_dim, dcp,
              interpret)(rank, out, lse, recv, recv_lse, hadamard)
    return y.reshape(num_tokens, num_q_heads // dcp, head_dim)
