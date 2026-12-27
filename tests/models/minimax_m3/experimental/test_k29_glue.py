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
"""k29_glue levers on CPU: the head-major unrotation into
token-major rows (interpret mode) and the token-major decode-row merge, both
against the paths they replace, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp_heads,
    msa_fp4,
    sp_quant_rows,
)


def test_unrotate_head_major_rows_matches_xla(monkeypatch):
    model_plan.pin_value("k29_glue", "unrot2d", monkeypatch)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((8, 4096, 128)) * 3, jnp.bfloat16)
    got = msa_fp4.unrotate_head_major_rows(x)
    model_plan.pin_value("k29_glue", "", monkeypatch)
    assert msa_fp4.unrotate_head_major_rows(x) is None
    ref = msa_fp4.unrotate_head_major(x).reshape(4096, -1)
    assert got.shape == (4096, 1024) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)
    )


@pytest.mark.parametrize("amax", [False, True])
@pytest.mark.parametrize("dec_head_major", [False, True])
@pytest.mark.parametrize("to_hbm", [False, True])
@pytest.mark.parametrize("tokens", [1024, 4096, 8192])
@pytest.mark.parametrize("num_decode", [None, 0, 37, 256, "scatter"])
def test_unrotate_split_rows_matches_relayout(
    monkeypatch, tokens, num_decode, to_hbm, dec_head_major, amax
):
    """The row split's landed outputs [R, Hl, T / 16, 8, D], unrotated in
    their layout (with the decode-row prefix merged in, the decode rows
    token-major or head-major), equal the head-major relayout + t2d (+ the
    merge) bit for bit; the kernel's row amax equals the amax pass's."""
    if dec_head_major and num_decode is None:
        pytest.skip("no decode rows")
    model_plan.pin_value("k29_glue", "unrot2d", monkeypatch)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    rng = np.random.default_rng(2)
    r, h, d = 2, 8, 128
    x = jnp.asarray(rng.standard_normal((r, h, tokens // 16, 8, d)) * 3, jnp.bfloat16)
    head_major = jnp.moveaxis(x, 0, 2).reshape(h, tokens, d)
    ref = msa_fp4.unrotate_head_major(head_major).reshape(tokens, h * d)
    decode = None
    if num_decode is not None:
        dec = jnp.asarray(rng.standard_normal((256, h * d)), jnp.bfloat16)
        src = np.arange(256, dtype=np.int32)
        if num_decode == "scatter":  # decode rows that are not the step's first rows
            num_decode = 41
            src[:num_decode] = rng.choice(tokens, num_decode, replace=False)
        src = jnp.asarray(src)
        given = jnp.swapaxes(dec.reshape(256, h, d), 0, 1) if dec_head_major else dec
        decode = (given, jnp.int32(num_decode), src)
        ref = msa_dcp_heads.merge_decode_rows_flat(ref, dec, src, jnp.int32(num_decode))
    got = msa_fp4.unrotate_split_rows(x, decode, to_hbm=to_hbm, amax=amax)
    if amax:
        got, got_amax = got
        shape = sp_quant_rows.amax_shape(tokens)
        ref_amax = sp_quant_rows.row_amax(ref, interpret=True).reshape(shape)
        assert got_amax.shape == shape and got_amax.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(got_amax), np.asarray(ref_amax))
    assert got.shape == (tokens, h * d) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)
    )


def _merge_cond(out, dcp_out, src_row, num_decode):
    """attend_and_merge's lax.cond form."""
    num_tokens, rows = out.shape[0], dcp_out.shape[0]
    p = jnp.arange(rows, dtype=jnp.int32)

    def decode_prefix(out):
        head = jnp.where((p < num_decode)[:, None], dcp_out, out[:rows])
        return jax.lax.dynamic_update_slice_in_dim(out, head, 0, 0)

    def scatter(out):
        dest = jnp.where(p < num_decode, src_row, num_tokens)
        return out.at[dest].set(dcp_out, mode="drop")

    prefix = jnp.all((p >= num_decode) | (src_row == p))
    return jax.lax.cond(prefix, decode_prefix, scatter, out)


@pytest.mark.parametrize("case", ["prefix", "scatter", "none"])
def test_merge_decode_rows_flat_matches_cond(case):
    rng = np.random.default_rng(1)
    t, rows, w = 256, 24, 128
    out = jnp.asarray(rng.standard_normal((t, w)), jnp.bfloat16)
    dcp = jnp.asarray(rng.standard_normal((rows, w)), jnp.bfloat16)
    num_decode = {"prefix": 10, "scatter": 10, "none": 0}[case]
    src = np.arange(rows, dtype=np.int32)
    if case == "scatter":
        src[:num_decode] = rng.choice(np.arange(rows, t), num_decode, replace=False)
    src = jnp.asarray(src)
    nd = jnp.int32(num_decode)
    got = jax.jit(msa_dcp_heads.merge_decode_rows_flat)(out, dcp, src, nd)
    ref = jax.jit(_merge_cond)(out, dcp, src, nd)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)
    )


@pytest.mark.parametrize("dcp", [2, 4])
def test_class_candidates_nocat_matches(monkeypatch, dcp):
    """ "nocat": a prefill step's packed candidates (large and small tile
    classes) equal the concatenate + gather form."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

    page, d, topk = 128, 128, 16
    rng = np.random.default_rng(dcp)
    q_lens = np.array([300, 9, 140, 3])
    ctx = np.array([5000, 9000, 700, 3000])
    reqs, g = len(q_lens), dcp // 2
    t = int(q_lens.sum())
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * page))
    max_seqs = reqs + 1
    pps = int(logical.max()) + 1
    num_pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, t, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    dist = np.array([0, 0, reqs], np.int32)
    kv = jnp.asarray(
        rng.integers(0, 256, (num_pages, page // 8, 4, 2 * g * d), np.uint8)
    )
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, page)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    outs = []
    for spec in ("", "nocat"):
        model_plan.pin_value("k29_glue", spec, monkeypatch)
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, k, iq, ik, kv, idx, *meta, topk=topk, init_blocks=1, local_blocks=1,
            rank=1, dcp=dcp, scale_cache=sc, interpret=True,
        )  # fmt: skip
        outs.append(np.asarray(out[-1]))
    assert outs[0].shape == (t, g * 2 * topk)
    np.testing.assert_array_equal(outs[1].view(np.uint32), outs[0].view(np.uint32))


def test_lookup_scales_match_xla():
    """`sp_quant_rows.lookup_scales` gives XLA's scale of every finite bf16
    amax >= 0 (on the backend that computed the table), in the lane-dense
    and in the [T, 1] layout of the scale expression."""
    bits = np.arange(0x7F80, dtype=np.uint32) << 16
    a = jnp.asarray(bits.view(np.float32).reshape(-1, 128))
    table = sp_quant_rows.scale_table(sp_quant_rows.scale_table_input())
    got = np.asarray(jax.jit(sp_quant_rows.lookup_scales)(a, table))
    for shape in (a.shape, (a.size, 1)):
        want = jax.jit(sp_quant_rows.pow2_scales)(a.reshape(shape))
        want = np.asarray(want).reshape(got.shape)
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("mode", ["2k", "2ki"])
def test_quantize_rows_pow2_given_amax(mode):
    """The "2k" quantization from the rows' amax given (the unrotation
    kernel's) has the bits of its own amax pass."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1024, 1024)) * 10.0 ** rng.integers(-3, 4, (1024, 1))
    x = jnp.asarray(x, jnp.bfloat16)
    want = sp_quant_rows.quantize_rows_pow2(x, mode=mode, interpret=True)
    amax = sp_quant_rows.row_amax(x, interpret=True)
    got = sp_quant_rows.quantize_rows_pow2(x, amax, mode=mode, interpret=True)
    for g, w in zip(got, want):
        g, w = np.asarray(g, np.float32), np.asarray(w, np.float32)
        np.testing.assert_array_equal(g, w)
def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")


@pytest.mark.parametrize("kind", ["rows", "head_major", "rows_t2d"])
@pytest.mark.parametrize("heads", [8, 64])
def test_rotation_kernels_fit_vmem_for_tpu7x(kind, heads, monkeypatch):
    """A TP1 pipeline stage rotates all 64 local query heads of an 8192-token
    step (bf16[524288, 128] rows): the kernels compile deviceless for tpu7x
    within scoped VMEM (PP8 c128, "Ran out of memory in memory space vmem" in
    minimax_m3_hadamard_rows)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    model_plan.pin_value("k29_glue", "unrot2d", monkeypatch)
    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    tokens = 8192
    if kind == "rows":
        shape, fn = (tokens, heads, 128), lambda x: msa_fp4._pallas_hadamard(x, False)
    elif kind == "head_major":
        shape, fn = (heads, tokens, 128), lambda x: msa_fp4._pallas_hadamard(x, True)
    else:
        shape, fn = (heads, tokens, 128), msa_fp4.unrotate_head_major_rows
    x = jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        jax.jit(fn).lower(x).compile()
