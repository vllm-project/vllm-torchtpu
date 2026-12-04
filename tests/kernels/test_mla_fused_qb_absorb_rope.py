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
"""`TPU_PREFILL_FUSED_QB_ABSORB_ROPE`: the q rope in `fused_qb_absorb`'s epilogue.

On CPU (TPU Pallas interpret mode): `fused_qb_absorb(flat_out=True,
rope_cs=...)` feeding the sparse attention kernel without a rope table gives
the same output and LSE bits as the raw tail with the kernel's in-kernel rope,
on the live-group body with the default levers at 16- and 32-token steps, over
empty, partial, full and overflow rows.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.kernels.test_mla_sparse_flat_q import (
    _bits16,
    _bits32,
    _packed_gathered_kv,
    _rope_tab_and_ref,
)
from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla

TOKENS, TOPK, CAP, HEADS, K_DIM = 64, 256, 128, 16, 256


def _inputs():
    rng = np.random.default_rng(5)

    def f8(shape):
        return jnp.asarray(rng.uniform(-1, 1, shape).astype(np.float32)).astype(
            jnp.float8_e4m3fn
        )

    q_q = f8((TOKENS, K_DIM))
    q_s = jnp.asarray(rng.uniform(0.01, 0.02, (TOKENS, 1)).astype(np.float32))
    w_qb = f8((K_DIM, HEADS * 256))
    s_qb = jnp.asarray(rng.uniform(0.01, 0.02, (HEADS * 256,)).astype(np.float32))
    w_uk = jnp.asarray(
        rng.normal(0, 0.05, (HEADS, 192, 512)).astype(np.float32), jnp.bfloat16
    )
    q_raw = jnp.asarray(
        rng.normal(size=(TOKENS, HEADS, 256)).astype(np.float32), jnp.bfloat16
    )
    cs = jnp.asarray(rng.normal(size=(TOKENS, 64)).astype(np.float32), jnp.bfloat16)
    tab, _ = _rope_tab_and_ref(q_raw, cs)
    gnope, grope = _packed_gathered_kv(rng, TOPK // CAP, TOKENS, CAP)
    kv = rng.integers(0, CAP + 1, size=TOKENS).astype(np.int32)
    kv[:3] = [0, CAP, CAP + 40]  # empty, full, overflow (fix-up)
    return q_q, q_s, w_qb, s_qb, w_uk, tab, gnope, grope, kv


@pytest.mark.parametrize("batch_size", [16, 32])
def test_epilogue_rope_matches_in_kernel_rope_cpu_interpret(batch_size):
    q_q, q_s, w_qb, s_qb, w_uk, tab, gnope, grope, kv = _inputs()
    ql0, tail = fused_qb_absorb(
        q_q, q_s, w_qb, s_qb, w_uk, flat_out=True, interpret=True
    )
    ql1, roped = fused_qb_absorb(
        q_q,
        q_s,
        w_qb,
        s_qb,
        w_uk,
        flat_out=True,
        rope_cs=(tab[:, 0], tab[:, 1]),
        interpret=True,
    )
    np.testing.assert_array_equal(_bits16(ql0), _bits16(ql1))
    assert not np.array_equal(_bits16(tail), _bits16(roped))

    atom = sparse_mla.GATHER_ATOM_ROWS
    groups = TOKENS // batch_size
    group_max = np.maximum(kv.reshape(groups, batch_size).clip(0, CAP).max(1), 1)
    live = -(-group_max // atom)
    offsets = np.concatenate([[0], np.cumsum(live)[:-1]])
    group_tab = jnp.asarray(np.concatenate([live, offsets]).astype(np.int32))
    block = batch_size * atom
    views = (
        gnope.reshape(TOKENS * TOPK // block, batch_size, atom, 128),
        grope.reshape(TOKENS * TOPK // block, batch_size, atom // 4, 128),
    )

    def run(ql, q_pe, table):
        return sparse_mla.sparse_attention_chunk(
            ql,
            gnope,
            grope,
            jnp.asarray(kv),
            None,
            jnp.full((TOKENS, HEADS), -jnp.inf, jnp.float32),
            start_pos=0,
            end_pos=TOKENS,
            token_end=jnp.int32(TOKENS),
            sm_scale=0.0625,
            k_scale=1.0,
            attention_kernel_batch_size=batch_size,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=CAP,
            topk_override=TOPK,
            q_pe=q_pe,
            q_rope_table=table,
            lse_lane_dense=True,
            lse_mask_empty=True,
            group_tab=group_tab,
            group_levers=sparse_mla.MIXED_BODY_DEFAULT
            + sparse_mla.MIXED_KERNEL_V2_LEVERS,
            group_widths=(64,),
            pre_gathered=(gnope, grope, views),
        )

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        o_ref, l_ref = run(ql0, tail, tab)
        o_new, l_new = run(ql1, roped, None)
    np.testing.assert_array_equal(_bits16(o_new), _bits16(o_ref))
    np.testing.assert_array_equal(_bits32(l_new), _bits32(l_ref))


@pytest.mark.parametrize("batch_size", [16, 32])
def test_preroped_flat_q_through_public_entry_tpu7x_aot(batch_size, monkeypatch):
    """Deviceless tpu7x AoT compile of `fused_qb_absorb(flat_out=True,
    rope_cs=...) -> sparse_ragged_paged_attention(q_rope_table=None)` at the
    4096-token prefill bucket: the public entry takes the flat pre-roped q, and
    no bf16 relayout copy sits between the two kernels."""
    import re
    from unittest import mock

    import jax
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental import topologies

    tokens = 4096
    monkeypatch.setenv("TPU_ALLOW_MULTIPLE_LIBTPU_LOAD", "true")
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x2")
    mesh = jax.sharding.Mesh(topo.devices, ("dcp",))
    pspec = jax.sharding.PartitionSpec()
    rep = jax.sharding.NamedSharding(mesh, pspec)
    info_7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)

    def step(
        q_q, q_s, w_qb, s_qb, w_uk, nope_cache, rope_cache, topk, ptab, cu, dist, rt
    ):
        ql_nope, q_pe = fused_qb_absorb(
            q_q, q_s, w_qb, s_qb, w_uk, flat_out=True, rope_cs=(rt[:, 0], rt[:, 1])
        )
        return sparse_mla.sparse_ragged_paged_attention(
            ql_nope,
            nope_cache,
            rope_cache,
            topk,
            ptab,
            cu,
            dist,
            sm_scale=0.125,
            k_scale=0.75,
            return_lse=True,
            is_dcp_mode=True,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=512,
            topk_cap=512,
            attention_kernel_batch_size=batch_size,
            small_chunk_batch_size=4,
            small_chunk_tokens=16,
            lse_lane_dense=True,
            lse_mask_empty=True,
            fused_window_prep=True,
            mixed_live_gather=True,
            mixed_live_widths=(192, 256, 384),
            mixed_body_levers=(
                sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS
            ),
            mixed_fused_prep=True,
            q_pe=q_pe,
            q_rope_table=None,
        )

    def sds(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=rep)

    sharded = jax.shard_map(
        step,
        mesh=mesh,
        in_specs=(pspec,) * 12,
        out_specs=(pspec, pspec),
        check_vma=False,
    )
    with (
        mock.patch("jax._src.tpu_custom_call.ir_version_override", lambda: 16),
        mock.patch("jax._src.tpu_info.get_tpu_info", return_value=info_7x),
        mock.patch.object(tpu_info, "get_tpu_info", return_value=info_7x),
        mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
        mock.patch.object(pltpu, "get_tpu_info", return_value=info_7x),
    ):
        hlo = (
            jax.jit(sharded, out_shardings=(rep, rep))
            .lower(
                sds((tokens, 1536), jnp.float8_e4m3fn),
                sds((tokens, 1), jnp.float32),
                sds((1536, 64 * 256), jnp.float8_e4m3fn),
                sds((64 * 256,), jnp.float32),
                sds((64, 192, 512), jnp.bfloat16),
                sds((64, 256, 128), jnp.uint32),
                sds((64, 64, 128), jnp.uint32),
                sds((tokens, 2048), jnp.int32),
                sds((64,), jnp.int32),
                sds((9,), jnp.int32),
                sds((3,), jnp.int32),
                sds((tokens, 2, 128), jnp.float32),
            )
            .compile()
            .as_text()
        )
    assert re.findall(r"\bbf16\[[^\n]*\bcopy\(", hlo) == []
    assert re.search(rf"MLA-sparsecore-p_\d+-bz_{batch_size}-", hlo), "no MLA call"
