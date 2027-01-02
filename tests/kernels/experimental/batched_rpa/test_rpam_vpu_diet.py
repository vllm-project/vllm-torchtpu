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
"""Batched RPA outputs and KV write-back against an f32 reference, on TPU.

`vpu_diet=True` must give the bits of `vpu_diet=False` in MIXED and DECODE and
in both KV layouts; the cases at 160k context run nightly.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

pytestmark = pytest.mark.tpu_test


@pytest.fixture(autouse=True)
def _require_tpu():
    # At setup, not in a module-level skipif: asking for devices at import
    # starts a JAX backend during collection (see tests/conftest.py).
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Mosaic kernel needs a TPU")


_LAYOUT = configs.KVLayout.SEQ_ALONG_LANE
_SUBLANE = configs.KVLayout.HEAD_ALONG_SUBLANE
_PAGE = 128
_NQ, _NKV, _D = 4, 1, 256
_MAX_SEQS = 8
_FULL = configs.AttentionScope.FULL
_CACHE = configs.AttentionScope.CACHE_ONLY
_NEW = configs.AttentionScope.NEW_TOKENS_ONLY
# (cached tokens, new tokens). Total new tokens 1025 -> default bq_sz=1024.
_SHORT = ((0, 300), (1000, 213), (4097, 211), (9000, 300), (127, 1))
_LONG = ((160_000, 512), (39_001, 300), (100_000, 212), (156_127, 1))
# Every sequence in the DECODE segment (at most decode_query_size=4 tokens).
_DECODE = ((1000, 1), (4097, 4), (127, 3), (9000, 2), (300, 4))
_NIGHTLY = pytest.mark.nightly


def _setup(kv_dtype, seqs, seed=0, cp=1, rank=0, layout=_LAYOUT):
    """Random history in a (possibly CP-sharded) paged cache + new tokens."""
    key = jax.random.PRNGKey(seed)
    ks = jax.random.split(key, 8)
    q_lens = [t for _, t in seqs]
    kv_lens = [c + t for c, t in seqs]
    total = sum(q_lens)
    pages_per_seq = max(kv_lens) // (_PAGE * cp) + 2
    needed = [kv // (_PAGE * cp) + 2 for kv in kv_lens]
    num_pages = sum(needed) + 3
    shape = wrapper.get_kv_cache_shape(
        num_pages, _PAGE, _NKV, _D, kv_dtype, kv_layout=layout
    )

    def rnd(k, *s):
        return (jax.random.normal(k, s, jnp.float32) * 0.5).astype(kv_dtype)

    perm = np.random.default_rng(seed).permutation(num_pages)
    table = np.zeros((_MAX_SEQS, pages_per_seq), np.int32)
    off = 0
    for s_idx, n in enumerate(needed):
        table[s_idx, :n] = perm[off : off + n]
        off += n
    page_table = jnp.asarray(table)
    # Build lane-major [pages, lane, k/v, head_dim]: SEQ_ALONG_LANE transposes it
    # to [pages, k/v, head_dim / packing, packing, lane], and HEAD_ALONG_SUBLANE
    # keeps it with k/v padded to the packing ([pages, lane, 1, packing,
    # head_dim]). Garbage first so unwritten lanes and pad slots are finite but
    # wrong.
    slots = 2 if layout == _LAYOUT else shape[3]
    cache_t = rnd(ks[1], num_pages, _PAGE, slots, _D)
    q = (jax.random.normal(ks[2], (total, _NQ, _D)) * 0.5).astype(jnp.bfloat16)
    k_new = rnd(ks[3], total, _NKV, _D)
    v_new = rnd(ks[4], total, _NKV, _D)
    logical = []
    start = 0
    for s, (ctx, t) in enumerate(seqs):
        kh = rnd(jax.random.fold_in(ks[5], s), ctx, _D)
        vh = rnd(jax.random.fold_in(ks[6], s), ctx, _D)
        pos = jnp.arange(ctx)
        owned = (pos // _PAGE) % cp == rank
        page = page_table[s, jnp.minimum((pos // _PAGE) // cp, pages_per_seq - 1)]
        page = jnp.where(owned, page, num_pages)  # Out of range -> dropped.
        cache_t = cache_t.at[page, pos % _PAGE, 0].set(kh, mode="drop")
        cache_t = cache_t.at[page, pos % _PAGE, 1].set(vh, mode="drop")
        logical.append(
            (
                jnp.concatenate([kh, k_new[start : start + t, 0]]),
                jnp.concatenate([vh, v_new[start : start + t, 0]]),
            )
        )
        start += t
    if layout == _LAYOUT:
        cache = cache_t.reshape(num_pages, _PAGE, 2, *shape[2:4])
        cache = cache.transpose(0, 2, 3, 4, 1)
    else:
        cache = cache_t.reshape(shape)
    assert cache.shape == tuple(shape)
    kv_lens_arr = np.zeros(_MAX_SEQS, np.int32)
    kv_lens_arr[: len(seqs)] = kv_lens
    cu = np.full(_MAX_SEQS + 1, total, np.int32)
    cu[: len(seqs) + 1] = np.cumsum([0, *q_lens])
    n_decode = len(seqs) if seqs is _DECODE else 0
    inputs = dict(
        queries=q,
        keys=k_new,
        values=v_new,
        cache=cache,
        kv_lens=jnp.asarray(kv_lens_arr),
        page_indices=page_table.ravel(),
        cu_q_lens=jnp.asarray(cu),
        distribution=jnp.array([n_decode, n_decode, len(seqs)], jnp.int32),
        cp=cp,
        rank=rank,
        layout=layout,
    )
    return inputs, logical, np.asarray(page_table)


def _run(inputs, diet, k_scale=None, prefill_blocks=None, **kw):
    if inputs["cp"] > 1:
        kw.update(
            cp_group_size=inputs["cp"],
            cp_rank=jnp.array([inputs["rank"]], jnp.int32),
        )
    out = wrapper.ragged_paged_attention(
        inputs["queries"],
        inputs["keys"],
        inputs["values"],
        jnp.copy(inputs["cache"]),
        inputs["kv_lens"],
        inputs["page_indices"],
        inputs["cu_q_lens"],
        inputs["distribution"],
        sm_scale=_D**-0.5,
        k_scale=k_scale,
        v_scale=None if k_scale is None else 1.0,
        kv_layout=inputs["layout"],
        decode_query_size=4,
        prefill_block_sizes=prefill_blocks,
        # Default tiles and call structure: those of the Qwen3.5 TP8 decode
        # shape (_NQ, _NKV, _D; the tuned tiles take an fp8 SEQ_ALONG_LANE
        # cache only).
        tile_options=configs.TileOptions(
            tuned_tiles=jnp.dtype(inputs["cache"].dtype) == jnp.float8_e4m3fn
            and inputs["layout"] == _LAYOUT
        ),
        skip_empty_mixed=True,
        vpu_diet=diet,
        **kw,
    )
    out = jax.block_until_ready(out)
    return [np.asarray(x.astype(jnp.float32)) for x in out]


def _reference(inputs, logical, seqs, scope=_FULL, k_scale=1.0):
    """f32 (out, lse, valid_row) per new token, computed on device."""
    q = inputs["queries"].astype(jnp.float32)
    cp, rank = inputs["cp"], inputs["rank"]
    outs, lses, valid = [], [], []
    start = 0
    for (ctx, t), (k, v) in zip(seqs, logical):
        k = k.astype(jnp.float32) * k_scale
        v = v.astype(jnp.float32)
        pos = jnp.arange(ctx + t)
        for c0 in range(0, t, 128):
            rows = jnp.arange(c0, min(t, c0 + 128))
            qpos = ctx + rows
            vis = pos[None, :] <= qpos[:, None]
            if scope == _CACHE:
                vis &= (pos[None, :] < ctx) & ((pos[None, :] // _PAGE) % cp == rank)
            elif scope == _NEW:
                vis &= pos[None, :] >= ctx
            s = jnp.einsum("nhd,td->nht", q[start + rows], k, precision="highest") * (
                _D**-0.5
            )
            s = jnp.where(vis[:, None, :], s, -jnp.inf)
            m = jnp.max(s, axis=-1, keepdims=True)
            m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
            w = jnp.exp(s - m_safe)
            den = jnp.sum(w, axis=-1, keepdims=True)
            outs.append(
                jnp.einsum(
                    "nht,td->nhd", w / jnp.maximum(den, 1e-30), v, precision="highest"
                )
            )
            lses.append((m_safe + jnp.log(jnp.maximum(den, 1e-30)))[..., 0])
            valid.append(jnp.any(vis, axis=-1))
        start += t
    return (
        np.asarray(jnp.concatenate(outs)),
        np.asarray(jnp.concatenate(lses)),
        np.asarray(jnp.concatenate(valid)),
    )


def _check_writeback(cache, inputs, logical, seqs, page_table):
    cp, rank = inputs["cp"], inputs["rank"]
    for s, ((ctx, t), (k, v)) in enumerate(zip(seqs, logical)):
        k = np.asarray(k.astype(jnp.float32))
        v = np.asarray(v.astype(jnp.float32))
        for pos in range(ctx, ctx + t):
            if (pos // _PAGE) % cp != rank:
                continue
            page = page_table[s, (pos // _PAGE) // cp]
            if inputs["layout"] == _LAYOUT:
                got = cache[page, :, :, :, pos % _PAGE]
            else:
                got = cache[page, pos % _PAGE, 0]
            np.testing.assert_array_equal(got[0].reshape(_D), k[pos])
            np.testing.assert_array_equal(got[1].reshape(_D), v[pos])


_TOL = dict(atol=1.5e-2, rtol=2e-2)


def test_bq1024_matches_bq128_bkv128():
    # bq_sz capped at num_lanes takes the O(1) per-vreg stitch. That stitch
    # covers at most two lane columns of new tokens, so bkv_sz must be capped
    # too for a MIXED block to be correct: bq_sz=128 with bkv_sz > 128 can
    # misplace new KV that does not start on a lane boundary.
    inputs, logical, page_table = _setup(jnp.float8_e4m3fn, _SHORT)
    total = int(inputs["cu_q_lens"][-1])
    blocks = configs.BlockSizes(bq_sz=128, bq_c_sz=64, bkv_sz=128, batch_size=2)
    out_1024, _ = _run(inputs, diet=False)
    out_128, cache_128 = _run(inputs, diet=False, prefill_blocks=blocks)
    np.testing.assert_allclose(
        out_128[:total], _reference(inputs, logical, _SHORT)[0], **_TOL
    )
    np.testing.assert_allclose(out_1024[:total], out_128[:total], atol=1e-2)
    _check_writeback(cache_128, inputs, logical, _SHORT, page_table)


@pytest.mark.parametrize("cp", [1, 4], ids=["nocp", "dcp4"])
@pytest.mark.parametrize("scope", [_CACHE, _NEW], ids=["cache_only", "new_only"])
@pytest.mark.parametrize(
    "seqs", [_SHORT, pytest.param(_LONG, marks=_NIGHTLY)], ids=["short", "160k"]
)
def test_dcp_scopes_match_reference(seqs, scope, cp):
    inputs, logical, page_table = _setup(
        jnp.float8_e4m3fn, seqs, seed=5, cp=cp, rank=1 if cp > 1 else 0
    )
    lse_tol = dict(atol=5e-2, rtol=1e-2)
    if seqs is _LONG:
        # The online-softmax m and l carries use the output dtype. In bf16 the
        # LSE of a 160k-token row drifts with the KV tile width, past the bf16
        # tolerance, while a dropped or doubled KV block (512-1024 tokens)
        # moves it by only 0.003-0.006. f32 queries give f32 carries and
        # output, so the long cases can check the LSE tightly enough to catch
        # one such block. The bf16 values of q are unchanged.
        inputs["queries"] = inputs["queries"].astype(jnp.float32)
        lse_tol = dict(atol=1e-3, rtol=0)
    total = int(inputs["cu_q_lens"][-1])
    ref_o, ref_lse, valid = _reference(inputs, logical, seqs, scope=scope)
    out, cache, lse = _run(inputs, diet=True, attention_scope=scope, return_lse=True)
    rows = valid  # Rows with at least one visible key.
    assert np.isfinite(out[:total][rows]).all()
    np.testing.assert_allclose(out[:total][rows], ref_o[rows], **_TOL)
    np.testing.assert_allclose(lse[:total][rows], ref_lse[rows], **lse_tol)
    if scope == _NEW:
        _check_writeback(cache, inputs, logical, seqs, page_table)


# Explicit tiles keep bq_sz=1024. With bkv_sz=2048 a two-lane MIXED step needs
# 68-80 MiB of VMEM (fp8 / bf16 KV), more than TPU7x's 64 MiB, so those cases
# run one lane: still a KV block wider than the q block. The default-tile
# diet=False calls also check the outputs and the KV write-back against the
# reference.
@pytest.mark.parametrize(
    "seqs, layout, bkv, bq_c, batch",
    [
        pytest.param(_SHORT, _LAYOUT, None, None, None, id="short"),
        pytest.param(_LONG, _LAYOUT, None, None, None, id="160k", marks=_NIGHTLY),
        pytest.param(_SHORT, _LAYOUT, 2048, 64, 1, id="short-bkv2048"),
        pytest.param(_SHORT, _LAYOUT, 1024, 128, 2, id="short-bkv1024"),
        pytest.param(_LONG, _LAYOUT, 2048, 128, 1, id="160k-bkv2048", marks=_NIGHTLY),
        pytest.param(_DECODE, _LAYOUT, None, None, None, id="decode"),
        pytest.param(_SHORT, _SUBLANE, None, None, None, id="short-sublane"),
    ],
)
@pytest.mark.parametrize("kv_dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
def test_vpu_diet_bit_exact(kv_dtype, seqs, layout, bkv, bq_c, batch):
    inputs, logical, page_table = _setup(kv_dtype, seqs, seed=1, layout=layout)
    total = int(inputs["cu_q_lens"][-1])
    blocks = None
    if bkv is not None:
        blocks = configs.BlockSizes(
            bq_sz=1024, bq_c_sz=bq_c, bkv_sz=bkv, batch_size=batch
        )
    old, old_cache = _run(inputs, diet=False, prefill_blocks=blocks)
    new, new_cache = _run(inputs, diet=True, prefill_blocks=blocks)
    np.testing.assert_array_equal(new[:total], old[:total])
    np.testing.assert_array_equal(new_cache, old_cache)
    np.testing.assert_allclose(
        new[:total], _reference(inputs, logical, seqs)[0], **_TOL
    )
    _check_writeback(new_cache, inputs, logical, seqs, page_table)


@pytest.mark.parametrize("cp", [1, 4], ids=["nocp", "dcp4"])
@pytest.mark.parametrize("scope", [_CACHE, _NEW], ids=["cache_only", "new_only"])
@pytest.mark.parametrize(
    "seqs", [_SHORT, pytest.param(_LONG, marks=_NIGHTLY)], ids=["short", "160k"]
)
def test_vpu_diet_bit_exact_scoped(seqs, scope, cp):
    inputs, _, _ = _setup(
        jnp.float8_e4m3fn, seqs, seed=3, cp=cp, rank=2 if cp > 1 else 0
    )
    total = int(inputs["cu_q_lens"][-1])
    old = _run(inputs, diet=False, attention_scope=scope, return_lse=True)
    new = _run(inputs, diet=True, attention_scope=scope, return_lse=True)
    np.testing.assert_array_equal(new[0][:total], old[0][:total])
    np.testing.assert_array_equal(new[2][:total], old[2][:total])
    np.testing.assert_array_equal(new[1], old[1])


def test_vpu_diet_non_pow2_k_scale():
    # The fold needs each factor to be a power of two: sm_scale (1/16 at
    # head_dim 256) is one, k_scale 0.37 is not. So the diet keeps the
    # original path's multiplies and only skips masks.
    inputs, logical, _ = _setup(jnp.float8_e4m3fn, _SHORT, seed=2)
    total = int(inputs["cu_q_lens"][-1])
    old, _ = _run(inputs, diet=False, k_scale=0.37)
    new, _ = _run(inputs, diet=True, k_scale=0.37)
    np.testing.assert_array_equal(new[:total], old[:total])
    np.testing.assert_allclose(
        new[:total], _reference(inputs, logical, _SHORT, k_scale=0.37)[0], **_TOL
    )
