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
"""FlashNucleus: fused LM-head + lane-parallel certified sampling kernel.

Replaces full-vocabulary ``[B, V]`` HBM logit materialization, full-vocab TP
all-gather, and multi-pass threshold search with a single-pass associative
monoid accumulated independently across TPU's 128 native vector lanes
(``j % 128 == lane``):

    M_c = (m_c, l_c, (v_c^1, id_c^1), ..., (v_c^{K_lane}, id_c^{K_lane}),
           r_rem_c, [g_c, gid_c])

Exact Certification Theorem:
    Let ``theta_cert = max_{shard s, lane c} r_rem^{(s)}[c]`` (tightened with
    ``v_{K_send}`` when trimming per-shard candidates before TP all-gather).
    Every vocabulary token ``j`` with scaled logit ``z_j > theta_cert`` is
    provably in ``C_> = {(v, id) : v > theta_cert}``, with no excluded token
    able to tie any element of ``C_>``. Using the exact global online-softmax
    normalizer ``(m*, l*)``:
      - Greedy (``T <= eps``): always exact via ``(m*, lowest-ID argmax)``.
      - Pure temperature (``top_k <= 0``, ``top_p >= 1``): always exact via
        in-VMEM counter-based Threefry-2x32 online Gumbel-max.
      - Top-k (``1 <= top_k < V``): exact (including ties at the k-th value)
        whenever ``|C_>| >= top_k``.
      - Top-p (``top_p < 1``): exact (including ties at the p-cutoff) whenever
        all valid tokens lie in ``C_>`` or
        ``sum_{c in C_>} exp(v_c - m*) / l* >= top_p + margin``.
    Uncertified rows execute an exact on-device micro-batched ``lax.scan`` +
    ``lax.cond`` fallback (<= 8 rows/chunk, 0 us when certified) for both
    ``TP=1`` and ``TP>1``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

LOG2E = 1.4426950408889634
NEG_INF = -1e30
INT32_MAX = int(jnp.iinfo(jnp.int32).max)
LANE_WIDTH = 128
SUBLANE_WIDTH = 8
# 4 candidates per 128-lane bucket (512 local candidates/shard) eliminates lane
# collisions on frequency-ordered SentencePiece vocabularies where common tokens
# cluster into early IDs on shard 0.
DEFAULT_K_LANE = 4
CERT_PROB_MARGIN = 1e-5
SAMPLING_EPS = 1e-5
# Default double-buffered weight DMA tile fraction of per-core VMEM (P-11, P-15):
# 1/16 of VMEM keeps Mosaic weight double-buffering active alongside the monoid
# scratch buffers across TPU generations (e.g. 2 MiB on 32 MiB, 4 MiB on 64 MiB).
_WEIGHT_TILE_VMEM_DIVISOR = 16
_VMEM_BUDGET_FRACTION = 0.70
_VMEM_LIMIT_FRACTION = 0.875
_DEFAULT_CPU_VMEM_BYTES = 64 * 1024 * 1024
_TF_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_TF_KS_PARITY = 0x1BD11BDA

ShardMonoid = tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]


def tpu_vmem_capacity_bytes() -> int:
    """Queries per-core TPU VMEM capacity at runtime (R-4.4)."""
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)


def _rotl32(x: jax.Array, r: int) -> jax.Array:
    return (x << jnp.uint32(r)) | (x >> jnp.uint32(32 - r))


def _threefry2x32_uniform(
    key0: jax.Array,
    key1: jax.Array,
    c0: jax.Array,
    c1: jax.Array,
    rounds: int = 12,
) -> jax.Array:
    """Stateless counter-based Threefry-2x32 uniform in ``[1e-7, 1 - 1e-7]``."""
    k0 = key0.astype(jnp.uint32)
    k1 = key1.astype(jnp.uint32)
    ks = (k0, k1, k0 ^ k1 ^ jnp.uint32(_TF_KS_PARITY))
    x0 = c0.astype(jnp.uint32) + k0
    x1 = c1.astype(jnp.uint32) + k1
    for r in range(rounds):
        x0 = x0 + x1
        x1 = _rotl32(x1, _TF_ROTS[r & 7]) ^ x0
        if (r & 3) == 3:
            inj = (r + 1) >> 2
            x0 = x0 + ks[inj % 3]
            x1 = x1 + ks[(inj + 1) % 3] + jnp.uint32(inj)
    u_bits = (x0 >> jnp.uint32(9)) | jnp.uint32(0x3F800000)
    u = lax.bitcast_convert_type(u_bits, jnp.float32) - jnp.float32(1.0)
    return jnp.clip(u, jnp.float32(1e-7), jnp.float32(1.0 - 1e-7))


def _gumbel_from_uniform(u: jax.Array) -> jax.Array:
    u_safe = jnp.clip(u, jnp.float32(1e-7), jnp.float32(1.0 - 1e-7))
    return -jnp.log(-jnp.log(u_safe))


def is_pallas_supported(
    hidden_size: int,
    shard_vocab: int,
    weight_dtype: DTypeLike,
    *,
    has_bias: bool = False,
) -> bool:
    """Hard support envelope for the fused Pallas LM-head + monoid kernel."""
    if has_bias:
        return False
    dtype = jnp.dtype(weight_dtype)
    if dtype not in (
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.float32),
    ):
        return False
    return (
        hidden_size >= LANE_WIDTH
        and hidden_size % LANE_WIDTH == 0
        and shard_vocab >= LANE_WIDTH
        and shard_vocab % LANE_WIDTH == 0
    )


def select_block_sizes(
    batch_size: int,
    hidden_size: int,
    shard_vocab: int,
    weight_itemsize: int = 2,
    k_lane: int = DEFAULT_K_LANE,
    vmem_capacity_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Derives ``(b_m, b_v, b_k)`` from shapes and per-core VMEM capacity.

    Keeps weight DMAs double-buffered (``<= vmem // 16``) and caps ``b_m`` so
    double-buffered tiles, accumulator, and monoid scratch fit inside 70% of
    per-core VMEM across all TPU generations (P-11, P-15, R-4.4).
    """
    vmem_bytes = (
        _DEFAULT_CPU_VMEM_BYTES if vmem_capacity_bytes is None else vmem_capacity_bytes
    )
    max_weight_tile_bytes = max(
        LANE_WIDTH * LANE_WIDTH * weight_itemsize,
        vmem_bytes // _WEIGHT_TILE_VMEM_DIVISOR,
    )
    b_v = LANE_WIDTH
    for cand_bv in (1024, 512, 256, 128):
        if shard_vocab % cand_bv == 0:
            b_v = cand_bv
            break

    max_bk = max(LANE_WIDTH, max_weight_tile_bytes // (b_v * weight_itemsize))
    b_k = LANE_WIDTH
    k_units = hidden_size // LANE_WIDTH
    for u in range(min(k_units, max_bk // LANE_WIDTH), 0, -1):
        if k_units % u == 0:
            b_k = u * LANE_WIDTH
            break

    # Prefer b_v=512 if b_v=1024 forced a tiny b_k (< 512) while 512 gives >= 2x b_k.
    if b_v == 1024 and b_k < 512 and shard_vocab % 512 == 0:
        alt_max_bk = max(LANE_WIDTH, max_weight_tile_bytes // (512 * weight_itemsize))
        for u in range(min(k_units, alt_max_bk // LANE_WIDTH), 0, -1):
            if k_units % u == 0:
                if u * LANE_WIDTH >= 2 * b_k:
                    b_v = 512
                    b_k = u * LANE_WIDTH
                break

    vmem_budget = int(vmem_bytes * _VMEM_BUDGET_FRACTION)

    def _est_vmem_bytes(bm: int) -> int:
        weight_2x = 2 * b_v * b_k * weight_itemsize
        x_2x = 2 * bm * b_k * weight_itemsize
        acc_and_z = (2 if b_k < hidden_size else 1) * bm * b_v * 4
        monoid_scratch = bm * LANE_WIDTH * 4 * (5 + 2 * k_lane)
        out_2x = 2 * bm * LANE_WIDTH * 4 * (6 + 2 * k_lane)
        return weight_2x + x_2x + acc_and_z + monoid_scratch + out_2x

    max_needed = max(SUBLANE_WIDTH, ((batch_size + 7) // 8) * 8)
    max_fit_bm = SUBLANE_WIDTH
    for cand_bm in (512, 256, 128, 64, 32, 16, 8):
        if _est_vmem_bytes(cand_bm) <= vmem_budget:
            max_fit_bm = cand_bm
            break

    if max_needed <= max_fit_bm:
        b_m = max_needed
    else:
        n_blocks = (max_needed + max_fit_bm - 1) // max_fit_bm
        b_m = min(
            max_fit_bm,
            (((max_needed + n_blocks - 1) // n_blocks + 7) // 8) * 8,
        )
    return b_m, b_v, b_k


def _apply_logit_postprocess(
    z: jax.Array,
    *,
    out_dtype: DTypeLike,
    scale: float,
    soft_cap: float | None,
) -> jax.Array:
    """Matches vLLM ``LogitsProcessor.forward`` (``soft_cap`` then ``scale``)."""
    z_out = z.astype(out_dtype).astype(jnp.float32)
    if soft_cap is not None:
        z_out = (
            (jnp.float32(soft_cap) * jnp.tanh(z_out * jnp.float32(1.0 / soft_cap)))
            .astype(out_dtype)
            .astype(jnp.float32)
        )
    if scale != 1.0:
        z_out = (z_out * jnp.float32(scale)).astype(out_dtype).astype(jnp.float32)
    return z_out


def flash_nucleus_shard_pallas(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
    seed0: jax.Array | None = None,
    seed1: jax.Array | None = None,
    b_m: int | None = None,
    b_v: int | None = None,
    b_k: int | None = None,
) -> ShardMonoid:
    """Fused Pallas LM-head projection + lane-parallel certified monoid.

    Returns ``(m_shard, l_shard, theta_shard, greedy_id, cand_vals, cand_ids,
    gumbel_val, gumbel_id)`` with leading dimension ``B``.
    """
    assert k_lane >= 1, f"k_lane must be >= 1, got {k_lane}"
    assert scale > 0.0, f"scale must be > 0, got {scale}"
    assert soft_cap is None or soft_cap > 0.0, f"soft_cap must be > 0, got {soft_cap}"

    batch_size, hidden_size = x.shape
    shard_vocab = weight.shape[1] if weight_transposed else weight.shape[0]
    vmem_capacity = tpu_vmem_capacity_bytes()
    vmem_limit = int(vmem_capacity * _VMEM_LIMIT_FRACTION)
    auto_bm, auto_bv, auto_bk = select_block_sizes(
        batch_size,
        hidden_size,
        shard_vocab,
        weight.dtype.itemsize,
        k_lane=k_lane,
        vmem_capacity_bytes=vmem_capacity,
    )
    eff_bm = auto_bm if b_m is None else min(b_m, auto_bm)
    eff_bv = auto_bv if b_v is None else b_v
    eff_bk = auto_bk if b_k is None else b_k
    assert eff_bm >= SUBLANE_WIDTH and eff_bm % SUBLANE_WIDTH == 0
    assert shard_vocab % eff_bv == 0 and hidden_size % eff_bk == 0
    assert eff_bv % LANE_WIDTH == 0 and eff_bk % LANE_WIDTH == 0

    b_pad = ((batch_size + eff_bm - 1) // eff_bm) * eff_bm
    pad_m = b_pad - batch_size
    x_in = jnp.pad(x, ((0, pad_m), (0, 0))) if pad_m else x
    inv_pad = (
        jnp.pad(inv_temp, ((0, pad_m),), constant_values=1.0) if pad_m else inv_temp
    )
    inv_2d = jnp.repeat(inv_pad[:, None], LANE_WIDTH, axis=1)
    valid_v = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    vstart_s = vocab_start.astype(jnp.int32).reshape(())
    meta_smem = jnp.stack([valid_v, vstart_s])

    s0_2d: jax.Array | None = None
    s1_2d: jax.Array | None = None
    if with_gumbel:
        assert seed0 is not None and seed1 is not None
        s0_p = jnp.pad(seed0, ((0, pad_m),), constant_values=0) if pad_m else seed0
        s1_p = jnp.pad(seed1, ((0, pad_m),), constant_values=0) if pad_m else seed1
        s0_2d = jnp.repeat(s0_p[:, None], LANE_WIDTH, axis=1).astype(jnp.uint32)
        s1_2d = jnp.repeat(s1_p[:, None], LANE_WIDTH, axis=1).astype(jnp.uint32)

    num_m = b_pad // eff_bm
    num_v = shard_vocab // eff_bv
    num_k = hidden_size // eff_bk
    n_stripes = eff_bv // LANE_WIDTH
    k_tot = k_lane * LANE_WIDTH
    dot_dims = (
        (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    )
    out_dtype = x.dtype
    is_2d = num_k == 1

    def _monoid_body(
        z, m_i, v_i, inv_ref, meta_ref, outs_refs, scratch_refs, seed_refs
    ):
        m_out, l_out, th_out, cv_out, ci_out = outs_refs[:5]
        m_l_ref, l_l_ref, r_ref, vs_ref, is_ref = scratch_refs[:5]
        gv_out, gi_out = outs_refs[5:7] if with_gumbel else (None, None)
        gv_ref, gi_ref = scratch_refs[5:7] if with_gumbel else (None, None)
        s0_ref, s1_ref = seed_refs if with_gumbel else (None, None)

        z = _apply_logit_postprocess(
            z, out_dtype=out_dtype, scale=scale, soft_cap=soft_cap
        )
        inv_t = inv_ref[...]
        valid_limit = meta_ref[0]
        v_offset = meta_ref[1]
        lane_iota = lax.broadcasted_iota(jnp.int32, (eff_bm, LANE_WIDTH), 1)
        base_v = v_i * eff_bv
        neg_inf = jnp.full((eff_bm, LANE_WIDTH), NEG_INF, dtype=jnp.float32)

        @pl.when(v_i == 0)
        def _init():
            m_l_ref[...] = neg_inf
            l_l_ref[...] = jnp.zeros((eff_bm, LANE_WIDTH), dtype=jnp.float32)
            r_ref[...] = neg_inf
            for s in range(k_lane):
                vs_ref[s, :, :] = neg_inf
                is_ref[s, :, :] = jnp.full((eff_bm, LANE_WIDTH), -1, dtype=jnp.int32)
            if with_gumbel:
                assert gv_ref is not None and gi_ref is not None
                gv_ref[...] = neg_inf
                gi_ref[...] = jnp.zeros((eff_bm, LANE_WIDTH), dtype=jnp.int32)

        def _update_tile(*, padded: bool) -> None:
            m_lane = m_l_ref[...]
            l_lane = l_l_ref[...]
            r_rem = r_ref[...]
            vs = [vs_ref[s, :, :] for s in range(k_lane)]
            ids = [is_ref[s, :, :] for s in range(k_lane)]
            g_val = g_id = s0 = s1 = row_iota = None
            if with_gumbel:
                assert (
                    gv_ref is not None
                    and gi_ref is not None
                    and s0_ref is not None
                    and s1_ref is not None
                )
                g_val = gv_ref[...]
                g_id = gi_ref[...]
                s0 = s0_ref[...]
                s1 = s1_ref[...]
                row_iota = (
                    m_i * eff_bm
                    + lax.broadcasted_iota(jnp.int32, (eff_bm, LANE_WIDTH), 0)
                ).astype(jnp.uint32)

            stripes, s_ids, s_valid = [], [], []
            tile_m = neg_inf
            for st in range(n_stripes):
                local_id = base_v + st * LANE_WIDTH + lane_iota
                sc = z[:, st * LANE_WIDTH : (st + 1) * LANE_WIDTH] * inv_t
                if padded:
                    is_val = local_id < valid_limit
                    sc = jnp.where(is_val, sc, neg_inf)
                    s_valid.append(is_val)
                stripes.append(sc)
                s_ids.append(local_id + v_offset if with_gumbel else local_id)
                tile_m = jnp.maximum(tile_m, sc)

            m_new = jnp.maximum(m_lane, tile_m)
            l_acc = l_lane * jnp.exp2((m_lane - m_new) * LOG2E)
            for st in range(n_stripes):
                term = jnp.exp2((stripes[st] - m_new) * LOG2E)
                if padded:
                    term = jnp.where(s_valid[st], term, jnp.float32(0.0))
                l_acc = l_acc + term

            for st in range(n_stripes):
                cv, ci = stripes[st], s_ids[st]
                if with_gumbel:
                    assert (
                        s0 is not None
                        and s1 is not None
                        and g_val is not None
                        and g_id is not None
                        and row_iota is not None
                    )
                    u = _threefry2x32_uniform(s0, s1, ci.astype(jnp.uint32), row_iota)
                    gv = cv + _gumbel_from_uniform(u)
                    if padded:
                        gv = jnp.where(s_valid[st], gv, neg_inf)
                    g_gt = gv > g_val
                    g_val = jnp.where(g_gt, gv, g_val)
                    g_id = jnp.where(g_gt, ci, g_id)
                for slot in range(k_lane):
                    gt = cv > vs[slot]
                    nv = jnp.where(gt, vs[slot], cv)
                    ni = jnp.where(gt, ids[slot], ci)
                    vs[slot] = jnp.where(gt, cv, vs[slot])
                    ids[slot] = jnp.where(gt, ci, ids[slot])
                    cv, ci = nv, ni
                r_rem = jnp.maximum(r_rem, cv)

            m_l_ref[...] = m_new
            l_l_ref[...] = l_acc
            r_ref[...] = r_rem
            for slot in range(k_lane):
                vs_ref[slot, :, :] = vs[slot]
                is_ref[slot, :, :] = ids[slot]
            if with_gumbel:
                assert (
                    gv_ref is not None
                    and gi_ref is not None
                    and g_val is not None
                    and g_id is not None
                )
                gv_ref[...] = g_val
                gi_ref[...] = g_id

        tile_unpadded = (base_v + eff_bv) <= valid_limit

        @pl.when(tile_unpadded)
        def _fast_unpadded():
            _update_tile(padded=False)

        @pl.when(~tile_unpadded)
        def _tail_padded():
            _update_tile(padded=True)

        @pl.when(v_i == num_v - 1)
        def _fin():
            m_new = m_l_ref[...]
            l_acc = l_l_ref[...]
            m_row = jnp.max(m_new, axis=-1, keepdims=True)
            l_row = jnp.sum(
                jnp.where(
                    l_acc > 0.0,
                    l_acc * jnp.exp2((m_new - m_row) * LOG2E),
                    jnp.float32(0.0),
                ),
                axis=-1,
                keepdims=True,
            )
            th_row = jnp.max(r_ref[...], axis=-1, keepdims=True)
            m_out[...] = jnp.broadcast_to(m_row, (eff_bm, LANE_WIDTH))
            l_out[...] = jnp.broadcast_to(l_row, (eff_bm, LANE_WIDTH))
            th_out[...] = jnp.broadcast_to(th_row, (eff_bm, LANE_WIDTH))
            for slot in range(k_lane):
                cv_out[:, slot * LANE_WIDTH : (slot + 1) * LANE_WIDTH] = vs_ref[
                    slot, :, :
                ]
                ci_out[:, slot * LANE_WIDTH : (slot + 1) * LANE_WIDTH] = is_ref[
                    slot, :, :
                ]
            if with_gumbel:
                assert (
                    gv_out is not None
                    and gi_out is not None
                    and gv_ref is not None
                    and gi_ref is not None
                )
                g_val = gv_ref[...]
                gm = jnp.max(g_val, axis=-1, keepdims=True)
                gw = jnp.min(
                    jnp.where(g_val == gm, gi_ref[...], jnp.int32(INT32_MAX)),
                    axis=-1,
                    keepdims=True,
                )
                gv_out[...] = jnp.broadcast_to(gm, (eff_bm, LANE_WIDTH))
                gi_out[...] = jnp.broadcast_to(gw, (eff_bm, LANE_WIDTH))

    n_in = 6 if with_gumbel else 4
    n_out = 7 if with_gumbel else 5

    def _kernel(*refs):
        x_r, w_r, inv_r, meta_r = refs[:4]
        seed_refs = refs[4:6] if with_gumbel else ()
        outs_refs = refs[n_in : n_in + n_out]
        rem = refs[n_in + n_out :]
        part = lax.dot_general(
            x_r[...], w_r[...], dot_dims, preferred_element_type=jnp.float32
        )
        m_i, v_i = pl.program_id(0), pl.program_id(1)
        if is_2d:
            _monoid_body(part, m_i, v_i, inv_r, meta_r, outs_refs, rem, seed_refs)
            return
        acc_r, scratch_refs = rem[0], rem[1:]
        k_i = pl.program_id(2)

        @pl.when(k_i == 0)
        def _z0():
            acc_r[...] = part

        @pl.when((k_i > 0) & (k_i < num_k - 1))
        def _za():
            acc_r[...] = acc_r[...] + part

        @pl.when(k_i == num_k - 1)
        def _zl():
            _monoid_body(
                acc_r[...] + part,
                m_i,
                v_i,
                inv_r,
                meta_r,
                outs_refs,
                scratch_refs,
                seed_refs,
            )

    row_idx = (lambda m, v: (m, 0)) if is_2d else (lambda m, v, k: (m, 0))
    if is_2d:
        x_spec = pl.BlockSpec((eff_bm, hidden_size), lambda m, v: (m, 0))
        w_spec = (
            pl.BlockSpec((hidden_size, eff_bv), lambda m, v: (0, v))
            if weight_transposed
            else pl.BlockSpec((eff_bv, hidden_size), lambda m, v: (v, 0))
        )
    else:
        x_spec = pl.BlockSpec((eff_bm, eff_bk), lambda m, v, k: (m, k))
        w_spec = (
            pl.BlockSpec((eff_bk, eff_bv), lambda m, v, k: (k, v))
            if weight_transposed
            else pl.BlockSpec((eff_bv, eff_bk), lambda m, v, k: (v, k))
        )

    in_specs = [
        x_spec,
        w_spec,
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    args: list[jax.Array] = [x_in, weight, inv_2d, meta_smem]
    out_shapes = [
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, k_tot), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, k_tot), jnp.int32),
    ]
    out_specs = [
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, k_tot), row_idx),
        pl.BlockSpec((eff_bm, k_tot), row_idx),
    ]
    scratch_shapes = ([] if is_2d else [pltpu.VMEM((eff_bm, eff_bv), jnp.float32)]) + [
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((k_lane, eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((k_lane, eff_bm, LANE_WIDTH), jnp.int32),
    ]
    if with_gumbel:
        assert s0_2d is not None and s1_2d is not None
        in_specs.extend(
            [
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
            ]
        )
        args.extend([s0_2d, s1_2d])
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.int32),
            ]
        )
        out_specs.extend(
            [
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
            ]
        )
        scratch_shapes.extend(
            [
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.int32),
            ]
        )

    grid = (num_m, num_v) if is_2d else (num_m, num_v, num_k)
    dim_sem = (
        ("parallel", "arbitrary") if is_2d else ("parallel", "arbitrary", "arbitrary")
    )
    outs = pl.pallas_call(
        _kernel,
        out_shape=out_shapes,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_limit,
        ),
        name=(
            f"flash_nucleus_{'2d' if is_2d else '3d'}"
            f"_{'wt' if weight_transposed else 'vh'}"
            f"_bm{eff_bm}_bv{eff_bv}_bk{eff_bk}_kl{k_lane}_g{int(with_gumbel)}"
        ),
    )(*args)

    m_s = outs[0][:batch_size, 0]
    l_s = outs[1][:batch_size, 0]
    th_s = outs[2][:batch_size, 0]
    cv_s = outs[3][:batch_size]
    ci_raw = outs[4][:batch_size]
    ci_s = (
        ci_raw
        if with_gumbel
        else jnp.where(ci_raw >= 0, ci_raw + vstart_s, jnp.int32(-1))
    )
    # Exact lowest global token ID achieving m_s from slot-0 lane maxima.
    gid_s = jnp.min(
        jnp.where(
            (cv_s[:, :LANE_WIDTH] == m_s[:, None]) & (ci_s[:, :LANE_WIDTH] >= 0),
            ci_s[:, :LANE_WIDTH],
            jnp.int32(INT32_MAX),
        ),
        axis=-1,
    )
    if with_gumbel:
        gv_s = outs[5][:batch_size, 0]
        gi_s = outs[6][:batch_size, 0]
    else:
        gv_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
        gi_s = jnp.zeros((batch_size,), dtype=jnp.int32)
    return m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s


def flash_nucleus_shard_xla(
    logits: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    k_lane: int = DEFAULT_K_LANE,
    with_gumbel: bool = False,
    seed0: jax.Array | None = None,
    seed1: jax.Array | None = None,
) -> ShardMonoid:
    """Pure-JAX lane-parallel certified monoid over pre-projected shard logits.

    Used when ``[B, V_shard]`` fits below the VMEM spill threshold or when
    running on CPU/unsupported Pallas shapes.
    """
    assert k_lane >= 1, f"k_lane must be >= 1, got {k_lane}"
    batch_size, shard_vocab = logits.shape
    vstart = vocab_start.astype(jnp.int32).reshape(())
    valid_v = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    cols = jnp.arange(shard_vocab, dtype=jnp.int32)[None, :]
    is_valid = cols < valid_v
    z = logits.astype(jnp.float32) * inv_temp[:, None]
    z = jnp.where(is_valid, z, jnp.float32(NEG_INF))

    m_s = jnp.max(z, axis=-1)
    l_s = jnp.sum(
        jnp.where(is_valid, jnp.exp2((z - m_s[:, None]) * LOG2E), jnp.float32(0.0)),
        axis=-1,
    )
    has_valid = jnp.any(is_valid, axis=-1)
    gid_s = jnp.where(
        has_valid,
        jnp.argmax(z, axis=-1).astype(jnp.int32) + vstart,
        jnp.int32(INT32_MAX),
    )

    tail = shard_vocab % LANE_WIDTH
    z_pad = (
        jnp.pad(
            z, ((0, 0), (0, LANE_WIDTH - tail)), constant_values=jnp.float32(NEG_INF)
        )
        if tail
        else z
    )
    n_stripes = z_pad.shape[1] // LANE_WIDTH
    z3 = z_pad.reshape(batch_size, n_stripes, LANE_WIDTH)
    lane_iota = jnp.arange(LANE_WIDTH, dtype=jnp.int32)[None, :]
    s_iota = jnp.arange(n_stripes, dtype=jnp.int32)[None, :, None]
    cur = z3
    cv_list, ci_list = [], []
    for _ in range(k_lane):
        idx = jnp.argmax(cur, axis=1).astype(jnp.int32)
        val = jnp.take_along_axis(cur, idx[:, None, :], axis=1)[:, 0, :]
        cid = jnp.where(
            val > jnp.float32(NEG_INF * 0.5),
            idx * LANE_WIDTH + lane_iota + vstart,
            jnp.int32(-1),
        )
        cv_list.append(val)
        ci_list.append(cid)
        cur = jnp.where(s_iota == idx[:, None, :], jnp.float32(NEG_INF), cur)
    th_s = jnp.max(cur, axis=(1, 2))
    cv_s = jnp.concatenate(cv_list, axis=-1)
    ci_s = jnp.concatenate(ci_list, axis=-1)

    if with_gumbel:
        assert seed0 is not None and seed1 is not None
        row_iota = jnp.arange(batch_size, dtype=jnp.uint32)[:, None]
        g_ids_i32 = cols + vstart
        u = _threefry2x32_uniform(
            seed0[:, None], seed1[:, None], g_ids_i32.astype(jnp.uint32), row_iota
        )
        noisy = jnp.where(is_valid, z + _gumbel_from_uniform(u), jnp.float32(NEG_INF))
        gv_s = jnp.max(noisy, axis=-1)
        gi_s = jnp.argmax(noisy, axis=-1).astype(jnp.int32) + vstart
    else:
        gv_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
        gi_s = jnp.zeros((batch_size,), dtype=jnp.int32)
    return m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s


def flash_nucleus_sample_from_monoid(
    m_star: jax.Array,
    l_star: jax.Array,
    theta_cert: jax.Array,
    greedy_id: jax.Array,
    cand_vals: jax.Array,
    cand_ids: jax.Array,
    gumbel_id: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    *,
    has_gumbel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Samples exact tokens and per-row certification mask from merged monoid."""
    batch_size, k_width = cand_vals.shape
    neg_vals, s_ids = lax.sort_key_val(
        -cand_vals, cand_ids, dimension=-1, is_stable=True
    )
    s_vals = -neg_vals
    safe_l = jnp.maximum(l_star, jnp.float32(1e-30))
    valid = (s_vals > theta_cert[:, None]) & (s_ids >= 0)
    s_probs_global = jnp.where(
        valid,
        jnp.exp2((s_vals - m_star[:, None]) * LOG2E) / safe_l[:, None],
        jnp.float32(0.0),
    )
    m_cert = jnp.sum(s_probs_global, axis=-1)
    n_cert = jnp.sum(valid.astype(jnp.int32), axis=-1)

    is_greedy = temperatures <= SAMPLING_EPS
    has_topk = top_k > 0
    has_topp = top_p < 1.0
    is_pure_temp = (~is_greedy) & (~has_topk) & (~has_topp)

    # All valid tokens are in C_> when theta_cert <= NEG_INF / 2.
    # Otherwise require strict margin above top_p so top_p near 1.0 with
    # excluded tail mass routes cleanly to exact fallback.
    all_in_cand = theta_cert <= jnp.float32(NEG_INF * 0.5)
    cert_topk = has_topk & (all_in_cand | (n_cert >= top_k))
    cert_topp = (
        (~has_topk)
        & has_topp
        & (all_in_cand | (m_cert >= (top_p + jnp.float32(CERT_PROB_MARGIN))))
    )
    cert_pure = is_pure_temp & jnp.bool_(has_gumbel)
    certified = is_greedy | cert_pure | cert_topk | cert_topp

    rows = jnp.arange(batch_size)
    k_idx = jnp.clip(top_k - 1, 0, k_width - 1)
    k_cut = s_vals[rows, k_idx]
    eff_valid = jnp.where(
        certified[:, None],
        valid,
        (s_vals > jnp.float32(NEG_INF * 0.5)) & (s_ids >= 0),
    )
    keep_k = jnp.where(
        has_topk[:, None], eff_valid & (s_vals >= k_cut[:, None]), eff_valid
    )
    l_after_k = jnp.where(keep_k, s_vals, -jnp.inf)

    probs_renorm = jax.nn.softmax(l_after_k, axis=-1)
    probs_for_topp = jnp.where(
        (has_topk | ~certified)[:, None], probs_renorm, s_probs_global
    )
    cs = jnp.cumsum(probs_for_topp, axis=-1)
    ge_mask = cs >= top_p[:, None]
    any_ge = jnp.any(ge_mask, axis=-1)
    first_ge = jnp.argmax(ge_mask, axis=-1)
    p_cut = jnp.where(any_ge, probs_for_topp[rows, first_ge], jnp.float32(0.0))
    keep_p = jnp.where(
        has_topp[:, None], keep_k & (probs_for_topp >= p_cut[:, None]), keep_k
    )
    final_logits = jnp.where(keep_p, l_after_k, -jnp.inf)

    assert u_cand.shape[1] >= k_width, (
        f"u_cand width {u_cand.shape[1]} < candidate width {k_width}"
    )
    win_col = jnp.argmax(
        final_logits + _gumbel_from_uniform(u_cand[:, :k_width]), axis=-1
    )
    sampled_tok = s_ids[rows, win_col]
    if has_gumbel:
        sampled_tok = jnp.where(is_pure_temp, gumbel_id, sampled_tok)
    return jnp.where(is_greedy, greedy_id, sampled_tok).astype(jnp.int32), certified


def _exact_fallback_chunk(
    x_c: jax.Array,
    weight: jax.Array,
    temps_c: jax.Array,
    topk_c: jax.Array,
    topp_c: jax.Array,
    seed0_c: jax.Array,
    seed1_c: jax.Array,
    row_ids_c: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    scale: float,
    soft_cap: float | None,
    tp_axis_name: str | None,
) -> jax.Array:
    """Exact full-vocab 4-way bit-sliced fallback on one micro-batch chunk."""
    dims = (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    z_local = lax.dot_general(x_c, weight, dims, preferred_element_type=jnp.float32)
    z_local = _apply_logit_postprocess(
        z_local, out_dtype=x_c.dtype, scale=scale, soft_cap=soft_cap
    )
    chunk_rows, shard_vocab = z_local.shape
    vstart = vocab_start.astype(jnp.int32).reshape(())
    valid_v = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    local_cols = jnp.arange(shard_vocab, dtype=jnp.int32)
    z_local = jnp.where(local_cols[None, :] < valid_v, z_local, -jnp.inf)
    local_ids = local_cols + vstart

    if tp_axis_name is not None:
        z = lax.all_gather(z_local, axis_name=tp_axis_name, axis=-1, tiled=True)
        v_ids = lax.all_gather(local_ids, axis_name=tp_axis_name, axis=-1, tiled=True)
    else:
        z = z_local
        v_ids = local_ids

    is_greedy = temps_c <= SAMPLING_EPS
    greedy_tok = v_ids[jnp.argmax(z, axis=-1)].astype(jnp.int32)
    inv_t = jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temps_c)
    scaled = z * inv_t[:, None]

    # Exact 16-round 4-way top-k search over monotonic int32 keys.
    valid = scaled > -jnp.inf
    canon = jnp.where(scaled == 0.0, jnp.float32(0.0), scaled)
    bits = lax.bitcast_convert_type(canon, jnp.int32)
    keys = jnp.where(
        valid,
        jnp.bitwise_xor(bits, jnp.where(bits < 0, jnp.int32(INT32_MAX), jnp.int32(0))),
        jnp.int32(jnp.iinfo(jnp.int32).min),
    )

    def _count_quarter(q1: jax.Array, q2: jax.Array, q3: jax.Array) -> jax.Array:
        return (
            (jnp.sum((keys >= q1).astype(jnp.int32), axis=-1) >= topk_c).astype(
                jnp.int32
            )
            + (jnp.sum((keys >= q2).astype(jnp.int32), axis=-1) >= topk_c).astype(
                jnp.int32
            )
            + (jnp.sum((keys >= q3).astype(jnp.int32), axis=-1) >= topk_c).astype(
                jnp.int32
            )
        )

    j0 = _count_quarter(jnp.int32((-1) << 30), jnp.int32(0), jnp.int32(1 << 30))
    prefix_k = (j0 - jnp.int32(2)) << jnp.int32(30)

    def _k_step(r: jax.Array, pref: jax.Array) -> jax.Array:
        shift = jnp.int32(32) - jnp.int32(2) * (r + jnp.int32(1))
        j = _count_quarter(
            (pref | (jnp.int32(1) << shift))[:, None],
            (pref | (jnp.int32(2) << shift))[:, None],
            (pref | (jnp.int32(3) << shift))[:, None],
        )
        return pref | (j << shift)

    theta_k = lax.fori_loop(1, 16, _k_step, prefix_k)
    after_k = jnp.where(
        (topk_c > 0)[:, None],
        jnp.where(valid & (keys >= theta_k[:, None]), scaled, -jnp.inf),
        scaled,
    )

    # Exact 15-round 4-way top-p search over float32 probabilities in [0, 1].
    probs = jax.nn.softmax(after_k, axis=-1)
    zeros = jnp.zeros_like(probs)

    def _p_step(r: jax.Array, pref: jax.Array) -> jax.Array:
        shift = jnp.int32(30) - jnp.int32(2) * (r + jnp.int32(1))
        q1 = lax.bitcast_convert_type(pref | (jnp.int32(1) << shift), jnp.float32)[
            :, None
        ]
        q2 = lax.bitcast_convert_type(pref | (jnp.int32(2) << shift), jnp.float32)[
            :, None
        ]
        q3 = lax.bitcast_convert_type(pref | (jnp.int32(3) << shift), jnp.float32)[
            :, None
        ]
        m1 = jnp.sum(jnp.where(probs >= q1, probs, zeros), axis=-1)
        m2 = jnp.sum(jnp.where(probs >= q2, probs, zeros), axis=-1)
        m3 = jnp.sum(jnp.where(probs >= q3, probs, zeros), axis=-1)
        j = (
            (m1 >= topp_c).astype(jnp.int32)
            + (m2 >= topp_c).astype(jnp.int32)
            + (m3 >= topp_c).astype(jnp.int32)
        )
        return pref | (j << shift)

    p_cut_bits = lax.fori_loop(
        0, 15, _p_step, jnp.zeros((chunk_rows,), dtype=jnp.int32)
    )
    p_cut = lax.bitcast_convert_type(p_cut_bits, jnp.float32)
    masked = jnp.where(
        (topp_c < 1.0)[:, None],
        jnp.where(probs >= p_cut[:, None], after_k, -jnp.inf),
        after_k,
    )

    u = _threefry2x32_uniform(
        seed0_c[:, None] ^ jnp.uint32(0x9E3779B9),
        seed1_c[:, None],
        v_ids[None, :].astype(jnp.uint32),
        row_ids_c[:, None].astype(jnp.uint32),
    )
    sampled = v_ids[jnp.argmax(masked + _gumbel_from_uniform(u), axis=-1)].astype(
        jnp.int32
    )
    return jnp.where(is_greedy, greedy_tok, sampled)


def _exact_microbatched_fallback(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    fast_tok: jax.Array,
    cert: jax.Array,
    *,
    weight_transposed: bool,
    scale: float,
    soft_cap: float | None,
    tp_axis_name: str | None,
) -> jax.Array:
    """Micro-batched selective exact fallback (``<= 8`` rows per chunk).

    Caps static fallback HBM scratch to ``[8, V]`` (~8 MiB at V=262K) and skips
    all certified 8-row chunks via ``lax.cond``.
    """
    # Prevent XLA from hoisting weight layout copies out of the uncertified
    # lax.cond branch onto the certified fast path (P-2).
    weight = lax.optimization_barrier(weight)
    batch_size, hidden_size = x.shape
    m_fb = min(batch_size, SUBLANE_WIDTH)
    b_fb = ((batch_size + m_fb - 1) // m_fb) * m_fb
    pad = b_fb - batch_size
    row_ids = jnp.arange(b_fb, dtype=jnp.int32)

    if pad > 0:
        x_p = jnp.pad(x, ((0, pad), (0, 0)))
        t_p = jnp.pad(temperatures, ((0, pad),), constant_values=0.0)
        k_p = jnp.pad(top_k, ((0, pad),), constant_values=0)
        p_p = jnp.pad(top_p, ((0, pad),), constant_values=1.0)
        s0_p = jnp.pad(seed0, ((0, pad),), constant_values=0)
        s1_p = jnp.pad(seed1, ((0, pad),), constant_values=0)
        ft_p = jnp.pad(fast_tok, ((0, pad),), constant_values=0)
        c_p = jnp.pad(cert, ((0, pad),), constant_values=True)
    else:
        x_p, t_p, k_p, p_p = x, temperatures, top_k, top_p
        s0_p, s1_p, ft_p, c_p = seed0, seed1, fast_tok, cert

    n_chunks = b_fb // m_fb
    xs = (
        x_p.reshape(n_chunks, m_fb, hidden_size),
        t_p.reshape(n_chunks, m_fb),
        k_p.reshape(n_chunks, m_fb),
        p_p.reshape(n_chunks, m_fb),
        s0_p.reshape(n_chunks, m_fb),
        s1_p.reshape(n_chunks, m_fb),
        row_ids.reshape(n_chunks, m_fb),
        ft_p.reshape(n_chunks, m_fb),
        c_p.reshape(n_chunks, m_fb),
    )

    def _scan_body(_carry, chunk):
        x_c, t_c, k_c, p_c, s0_c, s1_c, rid_c, ft_c, c_c = chunk
        tok_c = lax.cond(
            jnp.all(c_c),
            lambda _: ft_c,
            lambda _: jnp.where(
                c_c,
                ft_c,
                _exact_fallback_chunk(
                    x_c,
                    weight,
                    t_c,
                    k_c,
                    p_c,
                    s0_c,
                    s1_c,
                    rid_c,
                    vocab_start,
                    num_padding,
                    weight_transposed=weight_transposed,
                    scale=scale,
                    soft_cap=soft_cap,
                    tp_axis_name=tp_axis_name,
                ),
            ),
            None,
        )
        return None, tok_c

    _, out_chunks = lax.scan(_scan_body, None, xs)
    return out_chunks.reshape(b_fb)[:batch_size]


def _compute_local_monoid(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
    seed0: jax.Array,
    seed1: jax.Array,
) -> ShardMonoid:
    """Dispatches local shard projection + monoid to Pallas or fused XLA."""
    rows = x.shape[0]
    shard_vocab = weight.shape[1] if weight_transposed else weight.shape[0]
    logit_bytes = rows * shard_vocab * 4
    use_pallas_now = use_pallas and (
        vmem_spill_threshold_bytes <= 0 or logit_bytes >= vmem_spill_threshold_bytes
    )
    if use_pallas_now:
        return flash_nucleus_shard_pallas(
            x,
            weight,
            inv_temp,
            vocab_start,
            num_padding,
            weight_transposed=weight_transposed,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            seed0=seed0 if with_gumbel else None,
            seed1=seed1 if with_gumbel else None,
        )
    dims = (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    z_local = lax.dot_general(x, weight, dims, preferred_element_type=jnp.float32)
    z_local = _apply_logit_postprocess(
        z_local, out_dtype=x.dtype, scale=scale, soft_cap=soft_cap
    )
    return flash_nucleus_shard_xla(
        z_local,
        inv_temp,
        vocab_start,
        num_padding,
        k_lane=k_lane,
        with_gumbel=with_gumbel,
        seed0=seed0 if with_gumbel else None,
        seed1=seed1 if with_gumbel else None,
    )


def _tp_merge_shard_monoid(
    monoid: ShardMonoid,
    *,
    tp_axis_name: str,
    tp_size: int,
    k_send: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Trims per-shard candidates, all-gathers across TP, and merges the monoid."""
    m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s = monoid
    rows = m_s.shape[0]
    if k_send < cv_s.shape[1]:
        neg_loc, si_loc = lax.sort_key_val(-cv_s, ci_s, dimension=-1, is_stable=True)
        sv_loc = -neg_loc
        th_send = jnp.maximum(th_s, sv_loc[:, k_send])
        send_v = sv_loc[:, :k_send]
        send_i = si_loc[:, :k_send]
    else:
        th_send = th_s
        send_v = cv_s[:, :k_send]
        send_i = ci_s[:, :k_send]

    payload = jnp.concatenate(
        [
            lax.bitcast_convert_type(m_s[:, None], jnp.int32),
            lax.bitcast_convert_type(l_s[:, None], jnp.int32),
            lax.bitcast_convert_type(th_send[:, None], jnp.int32),
            gid_s[:, None],
            lax.bitcast_convert_type(gv_s[:, None], jnp.int32),
            gi_s[:, None],
            lax.bitcast_convert_type(send_v, jnp.int32),
            send_i,
        ],
        axis=-1,
    )
    gathered = lax.all_gather(payload, axis_name=tp_axis_name, axis=1, tiled=False)
    m_all = lax.bitcast_convert_type(gathered[:, :, 0], jnp.float32)
    l_all = lax.bitcast_convert_type(gathered[:, :, 1], jnp.float32)
    th_all = lax.bitcast_convert_type(gathered[:, :, 2], jnp.float32)
    gid_all = gathered[:, :, 3]
    gv_all = lax.bitcast_convert_type(gathered[:, :, 4], jnp.float32)
    gi_all = gathered[:, :, 5]
    cv_all = lax.bitcast_convert_type(
        gathered[:, :, 6 : 6 + k_send].reshape(rows, tp_size * k_send),
        jnp.float32,
    )
    ci_all = gathered[:, :, 6 + k_send :].reshape(rows, tp_size * k_send)

    m_star = jnp.max(m_all, axis=-1)
    l_star = jnp.sum(
        jnp.where(
            l_all > 0.0,
            l_all * jnp.exp2((m_all - m_star[:, None]) * LOG2E),
            jnp.float32(0.0),
        ),
        axis=-1,
    )
    l_star = jnp.maximum(l_star, jnp.float32(1e-30))
    theta_glob = jnp.max(th_all, axis=-1)
    greedy_id = jnp.min(
        jnp.where(m_all == m_star[:, None], gid_all, jnp.int32(INT32_MAX)),
        axis=-1,
    )
    gumbel_win = gi_all[jnp.arange(rows), jnp.argmax(gv_all, axis=-1)]
    return m_star, l_star, theta_glob, greedy_id, cv_all, ci_all, gumbel_win


def _flash_nucleus_exact_body(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
    tp_axis_name: str | None,
    tp_size: int,
    k_send: int,
) -> tuple[jax.Array, jax.Array]:
    """Unified single-shard (``tp_axis_name=None``) and SPMD TP exact sampler."""
    is_greedy = temperatures <= SAMPLING_EPS
    inv_temp = jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temperatures)
    monoid = _compute_local_monoid(
        x,
        weight,
        inv_temp,
        vocab_start,
        num_padding,
        weight_transposed=weight_transposed,
        use_pallas=use_pallas,
        vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        k_lane=k_lane,
        scale=scale,
        soft_cap=soft_cap,
        with_gumbel=with_gumbel,
        seed0=seed0,
        seed1=seed1,
    )
    if tp_axis_name is not None:
        m_star, l_star, th_glob, greedy_id, cv_all, ci_all, gumbel_win = (
            _tp_merge_shard_monoid(
                monoid, tp_axis_name=tp_axis_name, tp_size=tp_size, k_send=k_send
            )
        )
    else:
        m_star, l_star, th_glob, greedy_id, cv_all, ci_all, _, gumbel_win = monoid

    fast_tok, cert = flash_nucleus_sample_from_monoid(
        m_star,
        l_star,
        th_glob,
        greedy_id,
        cv_all,
        ci_all,
        gumbel_win,
        temperatures,
        top_k,
        top_p,
        u_cand,
        has_gumbel=with_gumbel,
    )
    tokens = lax.cond(
        jnp.all(cert),
        lambda _: fast_tok,
        lambda _: _exact_microbatched_fallback(
            x,
            weight,
            temperatures,
            top_k,
            top_p,
            seed0,
            seed1,
            vocab_start,
            num_padding,
            fast_tok,
            cert,
            weight_transposed=weight_transposed,
            scale=scale,
            soft_cap=soft_cap,
            tp_axis_name=tp_axis_name,
        ),
        None,
    )
    return tokens, cert


def flash_nucleus_single_shard_exact(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    use_pallas: bool = True,
    vmem_spill_threshold_bytes: int = 0,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-shard (``TP=1``) FlashNucleus with micro-batched exact fallback."""
    return _flash_nucleus_exact_body(
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        jnp.int32(0),
        num_padding,
        weight_transposed=weight_transposed,
        use_pallas=use_pallas,
        vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        k_lane=k_lane,
        scale=scale,
        soft_cap=soft_cap,
        with_gumbel=with_gumbel,
        tp_axis_name=None,
        tp_size=1,
        k_send=0,
    )


def flash_nucleus_tp_shard_exact(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    tp_axis_name: str,
    tp_size: int,
    k_send: int,
    weight_transposed: bool,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """SPMD ``TP > 1`` FlashNucleus body (run inside ``jax.shard_map``)."""
    assert 1 <= k_send <= k_lane * LANE_WIDTH, (
        f"k_send={k_send} must lie in [1, {k_lane * LANE_WIDTH}]"
    )
    return _flash_nucleus_exact_body(
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        vocab_start,
        num_padding,
        weight_transposed=weight_transposed,
        use_pallas=use_pallas,
        vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        k_lane=k_lane,
        scale=scale,
        soft_cap=soft_cap,
        with_gumbel=with_gumbel,
        tp_axis_name=tp_axis_name,
        tp_size=tp_size,
        k_send=k_send,
    )
