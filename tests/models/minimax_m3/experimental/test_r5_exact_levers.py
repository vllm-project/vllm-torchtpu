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
"""The exact r5 levers (variants.py): each gives the bits of its off setting
(CPU interpret).

- k25_fold_max_rows: K25 fold one-hot rows past 512 = the row gather.
- dcp_merge_whole_tiles: whole-tile merge blocks, same selection.
- msa_work_list_max_tiles: the work-list kernel past 128 tiles, same outputs.
- msa_whole_page_copy: whole-row page copies with one KV head, same outputs.
- qk_norm_rope_large_block: 1024-token blocks on calls past 6144 tokens.
- hp_skip_empty_decode_rows: a head-parallel step without decode rows.
"""

import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.experimental import test_minimax_m3_msa_decode_paths as dp
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_attention_lse,
    msa_dcp,
)


def _bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.mark.parametrize("num_tokens,heads", [(192, 4), (512, 4), (96, 4)])
def test_k25_fold_max_rows_same_rows(monkeypatch, num_tokens, heads):
    reqs = num_tokens // 8
    seq_lens = np.full(reqs, 128 * 9 + 5, np.int32)
    cu = np.arange(reqs + 1, dtype=np.int32) * 8
    q = jax.random.normal(jax.random.PRNGKey(num_tokens), (num_tokens, heads, 128))
    q = q.astype(jnp.bfloat16)
    out = {}
    for opt, rows in (("", "512"), ("fold", "512"), ("fold", "2048")):
        model_plan.pin_value("index_fold_opt", "gather", monkeypatch)
        model_plan.pin_value("decode_glue_k25", opt, monkeypatch)
        model_plan.pin_value("k25_fold_max_rows", rows, monkeypatch)
        jax.clear_caches()
        f = jax.jit(msa.fold_index_heads)
        out[(opt, rows)] = f(q, jnp.asarray(seq_lens), jnp.asarray(cu))
    for key in (("fold", "512"), ("fold", "2048")):
        for a, b in zip(out[("", "512")], out[key]):
            _bits_equal(a, b)


@pytest.mark.parametrize("num_tokens", [128, 192, 288, 480, 512, 520])
def test_dcp_merge_whole_tiles_same_selection(monkeypatch, num_tokens):
    dcp, topk, heads = 8, 16, 2
    rng = np.random.default_rng(num_tokens)
    parts = []
    for _ in range(dcp):
        per_head = []
        for _ in range(heads):
            scores = rng.standard_normal((num_tokens, topk)).astype(np.float32)
            blocks = rng.integers(0, 4096, (num_tokens, topk)).astype(np.int32)
            per_head.append(
                msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))
            )
        parts.append(jnp.concatenate(per_head, axis=-1))
    cands = jnp.stack(parts)
    out = {}
    for flag in ("0", "1"):
        model_plan.pin_value("dcp_merge_whole_tiles", flag, monkeypatch)
        jax.clear_caches()
        out[flag] = msa_dcp.merge_head_candidates(cands, topk, True)
    _bits_equal(out["0"], out["1"])
    if 128 <= num_tokens <= 512:
        assert msa_dcp._merge_block_tokens(num_tokens) % 128 == 0


def _decode(heads, reqs, fp4):
    q, kv, sel, local, limit, table, sc = dp._attention_inputs(
        np.random.default_rng(heads * 100 + reqs), heads, reqs, fp4
    )
    jax.clear_caches()
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=dp.D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True,
    )


def test_work_list_max_tiles_same_bits(monkeypatch):
    # 4 heads x 40 8-token tiles = 160 tiles: XLA work list at 128, the
    # kernel at 256.
    model_plan.pin_value(msa_attention_lse.WORK_LIST_KERNEL_SLOT, "1", monkeypatch)
    model_plan.pin_value(msa_attention_lse.ONE_CALL_SLOT, "1", monkeypatch)
    model_plan.pin_value("msa_work_list_max_tiles", "128", monkeypatch)
    assert 4 * 40 > msa_attention_lse._work_kernel_max_tiles()
    ref = _decode(4, 40, True)
    model_plan.pin_value("msa_work_list_max_tiles", "256", monkeypatch)
    assert 4 * 40 <= msa_attention_lse._work_kernel_max_tiles()
    got = _decode(4, 40, True)
    for a, b in zip(ref, got):
        _bits_equal(a, b)


@pytest.mark.parametrize("heads,fp4", [(1, True), (1, False), (2, True)])
def test_whole_page_copy_same_bits(monkeypatch, heads, fp4):
    model_plan.pin_value("msa_whole_page_copy", "0", monkeypatch)
    ref = _decode(heads, 3, fp4)
    model_plan.pin_value("msa_whole_page_copy", "1", monkeypatch)
    got = _decode(heads, 3, fp4)
    for a, b in zip(ref, got):
        _bits_equal(a, b)


def test_qk_norm_rope_large_block_bits():
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import qk_norm_rope as K
    from vllm_torchtpu.models.minimax_m3.experimental.ops import (
        qk_norm_rope as ops_qk,
    )

    tokens = ops_qk._LARGE_CALL_TOKENS + 256
    rng = np.random.default_rng(3)
    qkv = jnp.asarray(rng.standard_normal((tokens, 12 * 128), np.float32), jnp.bfloat16)
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)).astype(np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (11, 128)).astype(np.float32))
    kw = dict(num_heads=8, num_kv_heads=1, head_dim=128, eps=1e-6, q_head_major=True,
              interpret=True)
    ref = K.qk_norm_rope(qkv, cs, w, **kw)
    got = K.qk_norm_rope(qkv, cs, w, block_tokens=ops_qk._LARGE_CALL_BLOCK, **kw)
    for a, b in zip(got, ref):
        _bits_equal(a, b)


def test_qk_norm_rope_whole_call_block(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental.ops import (
        qk_norm_rope as ops_qk,
    )

    model_plan.pin_value("qk_norm_rope_block_tokens", "0", monkeypatch)
    model_plan.pin_value("qk_norm_rope_large_block", "1", monkeypatch)
    decode = jnp.zeros((448, 2688), jnp.bfloat16)  # TP8 qkv rows: one block
    assert ops_qk._block_kw(decode) == {"block_tokens": 448}
    wide = jnp.zeros((448, 9856), jnp.bfloat16)  # every head on one rank
    assert ops_qk._block_kw(wide) == {}
    chunk = jnp.zeros((ops_qk._LARGE_CALL_TOKENS + 256, 2688), jnp.bfloat16)
    assert ops_qk._block_kw(chunk) == {"block_tokens": ops_qk._LARGE_CALL_BLOCK}
    model_plan.pin_value("qk_norm_rope_block_tokens", "128", monkeypatch)
    assert ops_qk._block_kw(decode) == {"block_tokens": 128}


_HP_SCRIPT = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    model_plan.pin_value("dcp_hp_prefill_config", "8:16::64")
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from tests.models.minimax_m3.experimental import test_msa_index_reuse as t
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H, msa_fp4

    dcp, R = 4, 2
    g = dcp // R
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=4, rs_out_precision=False, head_parallel_min_tokens=8,
                  interpret=True)
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep = P("d"), P()
    cat = lambda i, src: jnp.concatenate([c[i] for c in src])
    # (q_lens, distribution): no decode rows; then 1 + 3 + 1 decode rows.
    for q_lens in ([130, 64, 33, 9], [1, 130, 3, 1]):
        t.Q_LENS = q_lens
        rng, num_tokens, meta = t._setup(7, dcp)
        layer = t._layer(rng, num_tokens, dcp, g, "fp4")
        dist = jnp.asarray([0, 0, len(t.Q_LENS)], jnp.int32)
        caches, cands = t._full(layer, meta, dcp)
        q = msa_fp4.rotate_queries(layer["q"])
        hl = q.shape[1] // dcp
        q_r = jnp.concatenate([q[:, r * hl:(r + 1) * hl] for r in range(dcp)])

        def run():
            f = lambda rank, q, kv, sc, cand, *m: H.attend_and_merge(
                rank, q, kv, sc, cand, *m, **common)
            return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 5 + (rep,) * 4,
                                 out_specs=sh, check_vma=False)(
                jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, caches), cat(2, caches),
                jnp.concatenate(list(cands)), *meta, dist)

        for spec in ("", "8"):
            model_plan.pin_value("dcp_hp_decode_buckets", spec)
            res = {}
            for skip in ("0", "1"):
                model_plan.pin_value("hp_skip_empty_decode_rows", skip)
                jax.clear_caches()
                res[skip] = np.asarray(jax.jit(run)().astype(jnp.float32))
            a = res["0"]
            assert np.all(np.isfinite(a[: sum(t.Q_LENS)])) and np.abs(a).sum() > 0
            assert np.array_equal(a.view(np.uint32), res["1"].view(np.uint32)), (
                q_lens, spec, float(np.abs(a - res["1"]).max()))
            print(q_lens, repr(spec), "same", flush=True)
    print("OK")
    """
)


def test_hp_skip_empty_decode_rows_same_bits():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    out = subprocess.run(
        [sys.executable, "-c", _HP_SCRIPT], cwd=root, env=env,
        capture_output=True, text=True, timeout=1200,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stdout[-3000:] + out.stderr[-3000:]
