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
"""TPU_DSA_VERIFY_TOPK_SHARE: one indexer top-k per MTP verify request.

CPU only. The checks run against a NumPy model of the DCP indexer (exact
causal top-k per row, delivered as each rank's left-packed, `-1` padded local
indices). The shared path runs that model on each request's first row only
(`compact_inputs`) and `expand_rows_dcp` hands the rows back; the checks pin:

* the compact inputs and metadata (first rows, `seq_len - q_len + 1`, one
  query row per request, the pass the distribution picks);
* row 0 of every request keeps exactly its own top-k;
* row j gets row 0's set plus its own and the earlier draft positions, never
  a position past its own, on the rank that owns each one;
* with every position selectable (context <= k) the shared rows equal the
  per-row top-k; with identical rows they are a superset of it;
* padding rows are empty, lists stay left-packed, a full row gives up its tail.

The DCP checks run on 8 host devices in a subprocess (the device count has to
be set before JAX starts).
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

N_DEV = 8
K_SPEC = 3


# --------------------------------------------------------------------------- #
# NumPy model of the DCP indexer's output.
# --------------------------------------------------------------------------- #


def _owner_local(pos, dcp, il):
    pos = np.asarray(pos)
    return (pos // il) % dcp, (pos // (dcp * il)) * il + pos % il


def _ref_rows(scores, seq_lens, cu, num_tokens, k, dcp, il, width):
    """[dcp, num_tokens, width]: each row's causal top-k (stable on ties),
    split by owner rank into sorted local indices, -1 padded."""
    out = np.full((dcp, num_tokens, width), -1, np.int32)
    for i in range(len(seq_lens)):
        q_len = cu[i + 1] - cu[i]
        if q_len <= 0:
            continue
        p0 = seq_lens[i] - q_len
        for j in range(q_len):
            t = cu[i] + j
            pos = np.arange(p0 + j + 1)
            order = np.argsort(-scores[t, pos], kind="stable")[:k]
            sel = pos[order]
            owner, local = _owner_local(sel, dcp, il)
            for r in range(dcp):
                loc = np.sort(local[owner == r])
                out[r, t, : len(loc)] = loc
    return out


def _sets(rows):
    return [set(int(v) for v in row if v >= 0) for row in rows]


def _left_packed(rows):
    valid = rows >= 0
    count = valid.sum(axis=1)
    return bool(np.all(valid == (np.arange(rows.shape[1])[None, :] < count[:, None])))


def _batch(rng, q_lens, ctx_lo, ctx_hi, num_seqs, num_tokens):
    """seq_lens / cu for live requests with these q_lens, padded to num_seqs."""
    seq_lens = np.zeros(num_seqs, np.int32)
    cu = np.zeros(num_seqs + 1, np.int32)
    for i, q_len in enumerate(q_lens):
        seq_lens[i] = rng.integers(ctx_lo, ctx_hi) + q_len
        cu[i + 1] = cu[i] + q_len
    cu[len(q_lens) + 1 :] = cu[len(q_lens)]
    assert cu[-1] <= num_tokens
    return seq_lens, cu


# --------------------------------------------------------------------------- #
# Host-only checks (no devices needed).
# --------------------------------------------------------------------------- #


def test_shared_row_count_per_bucket():
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import verify_share as vs

    # cap 16 at DCP8: 64 rows -> 16; cap 20: 80 rows -> 24 (a2a needs % 8).
    assert vs.shared_row_count(64, 16, 8, 256) == 16
    assert vs.shared_row_count(80, 20, 8, 256) == 24
    assert vs.shared_row_count(96, 24, 8, 256) == 24
    assert vs.shared_row_count(48, 16, 8, 256) == 16
    # Buckets no larger than the request slots gain nothing.
    assert vs.shared_row_count(16, 16, 8, 256) is None
    assert vs.shared_row_count(8, 16, 8, 256) is None
    # Above the cap (prefill-sized) never shares.
    assert vs.shared_row_count(512, 16, 8, 256) is None
    assert vs.shared_row_count(64, 16, 1, 256) == 16
    assert vs.shared_row_count(64, 16, 8, 0) is None


def test_block_sizes_widen_only_the_decode_pass():
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as m

    sizes = ((2, 2, 16), (1, 128, 4))
    assert m._verify_share_block_sizes(sizes, None) == sizes
    assert m._verify_share_block_sizes(sizes, (1, 3, 256, 16)) == sizes
    assert m._verify_share_block_sizes(sizes, (2, 3, 256, 16)) == (
        (16, 2, 16),
        (1, 128, 4),
    )
    # Never narrower than what the SMEM budget forced.
    assert m._verify_share_block_sizes(((32, 2, 16), (1, 128, 4)), (2, 3, 256, 16))[
        0
    ] == (32, 2, 16)
    assert m._verify_share_block_sizes(sizes, (2, 3, 256, 0)) == sizes


def test_config_is_off_by_default_and_for_the_draft_layer(monkeypatch):
    import types

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as m

    cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=3),
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(num_hidden_layers=78)
        ),
    )
    monkeypatch.setattr(m, "get_current_vllm_config_or_none", lambda: cfg)
    target = "model.layers.5.self_attn.indexer.k_cache"
    draft = "model.layers.78.self_attn.indexer.k_cache"

    monkeypatch.delenv("TPU_DSA_VERIFY_TOPK_SHARE", raising=False)
    assert envs.TPU_DSA_VERIFY_TOPK_SHARE == 0
    assert m._verify_share_config(target) is None

    monkeypatch.setenv("TPU_DSA_VERIFY_TOPK_SHARE", "1")
    monkeypatch.setenv("TPU_DSA_VERIFY_TOPK_SHARE_MAX_TOKENS", "128")
    assert m._verify_share_config(target) == (1, 3, 128, 16)
    assert m._verify_share_config(draft) is None

    no_spec = types.SimpleNamespace(
        speculative_config=None, model_config=cfg.model_config
    )
    monkeypatch.setattr(m, "get_current_vllm_config_or_none", lambda: no_spec)
    assert m._verify_share_config(target) is None

    monkeypatch.setattr(m, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setenv("TPU_DSA_VERIFY_TOPK_SHARE", "3")
    with pytest.raises(ValueError, match="0, 1 or 2"):
        m._verify_share_config(target)


def test_compact_metadata_and_inputs():
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import verify_share as vs

    # 3 MTP requests (q_len 4), one fresh request (q_len 1), 4 padding slots.
    q_lens = [4, 4, 1, 4]
    seq_lens = np.array([100, 2000, 37, 5, 0, 0, 0, 0], np.int32)
    cu = np.concatenate([[0], np.cumsum(q_lens), [13] * 4]).astype(np.int32)
    T, C = 16, 8
    for mode, want_dist in ((vs.MODE_MIXED, [0, 0, 4]), (vs.MODE_DECODE, [4, 4, 4])):
        row_idx, sl_c, cu_c, dist_c = vs.compact_metadata(
            jnp.asarray(seq_lens), jnp.asarray(cu), T, C, mode
        )
        np.testing.assert_array_equal(np.asarray(row_idx), [0, 4, 8, 9, 0, 0, 0, 0])
        np.testing.assert_array_equal(np.asarray(sl_c), [97, 1997, 37, 2, 0, 0, 0, 0])
        np.testing.assert_array_equal(np.asarray(cu_c), [0, 1, 2, 3, 4, 4, 4, 4, 4])
        np.testing.assert_array_equal(np.asarray(dist_c), want_dist)

    q = jnp.arange(T, dtype=jnp.float32)[:, None, None] * jnp.ones((1, 2, 3))
    w = jnp.arange(T, dtype=jnp.float32)[:, None] * jnp.ones((1, 2))
    q_c, w_c, *_ = vs.compact_inputs(
        q, w, jnp.asarray(seq_lens), jnp.asarray(cu), C, vs.MODE_MIXED
    )
    assert q_c.shape == (C, 2, 3) and w_c.shape == (C, 2)
    np.testing.assert_array_equal(np.asarray(q_c[:, 0, 0]), [0, 4, 8, 9, 0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(w_c[:, 0]), [0, 4, 8, 9, 0, 0, 0, 0])


def test_jax_export_preserves_distribution_operand():
    """`pallas.jax_op` lowers via `jax.export.export(jax.jit(fn))` and passes
    all PyTorch tensor operands to `call_custom_kernel`; `distribution` must
    remain live in `@main` so MLIR inlining sees matching operand counts."""
    import jax
    import jax.numpy as jnp
    from jax import export as jexport

    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as m

    share = (1, K_SPEC, 256, 16)

    def fn(q, w, sl, cu, dist):
        _, qc, wc, slc, cuc, dc = m._verify_share_score_inputs(
            share, q, w, sl, cu, dist, N_DEV
        )
        return qc, wc, slc, cuc, dc

    exp = jexport.export(jax.jit(fn))(
        jax.ShapeDtypeStruct((96, 64, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((96, 64), jnp.float32),
        jax.ShapeDtypeStruct((24,), jnp.int32),
        jax.ShapeDtypeStruct((25,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )
    main_line = next(
        ln for ln in exp.mlir_module().splitlines() if "func.func public @main" in ln
    )
    for idx in range(5):
        assert f"%arg{idx}:" in main_line, main_line


def test_expand_rows_single_rank_semantics():
    """dcp_size 1: global positions; row j adds p0+1..p0+j, padding empty, a
    full row gives up its tail, a long row gets its own and K-1 earlier."""
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import verify_share as vs

    width = 8
    # Request 0: q_len 4 at p0 = 10; request 1: q_len 1 at p0 = 3;
    # request 2: q_len 6 (a prompt chunk) at p0 = 20.
    seq_lens = np.array([14, 4, 26, 0], np.int32)
    cu = np.array([0, 4, 5, 11, 11], np.int32)
    rows_c = np.full((4, width), -1, np.int32)
    rows_c[0, :3] = [1, 5, 9]
    rows_c[1, :2] = [0, 2]
    rows_c[2, :] = np.arange(8)  # full: new entries replace its tail
    out = np.asarray(
        vs.expand_rows(
            jnp.asarray(rows_c),
            jnp.asarray(seq_lens),
            jnp.asarray(cu),
            0,
            num_tokens=16,
            dcp_size=1,
            interleave_size=1,
            num_new=K_SPEC,
        )
    )
    s = _sets(out)
    assert s[0] == {1, 5, 9}
    assert s[1] == {1, 5, 9, 11}
    assert s[2] == {1, 5, 9, 11, 12}
    assert s[3] == {1, 5, 9, 11, 12, 13}
    assert s[4] == {0, 2}
    # Row 2 of request 2 (offset 5): own position 25 and the 2 before it.
    assert s[5] == set(range(8))
    assert out[10].tolist()[-3:] == [25, 24, 23] and len(s[10]) == width
    assert s[6] >= {21} and max(s[6]) == 21
    assert all(len(r) == 0 for r in s[11:])
    assert _left_packed(out)


# --------------------------------------------------------------------------- #
# DCP checks on 8 host devices.
# --------------------------------------------------------------------------- #


def _run_worker():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_DEV}",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def on_8_devices():
    return _run_worker()


CASES = ("dcp8_il4_rank_ids", "dcp8_il4_rank_data", "dcp8_il1_mixed_qlens")


@pytest.mark.parametrize("case", CASES)
def test_row0_keeps_its_own_topk(on_8_devices, case):
    got = on_8_devices[case]
    assert got["row0_exact"], got


@pytest.mark.parametrize("case", CASES)
def test_verify_rows_get_row0_plus_their_drafts(on_8_devices, case):
    got = on_8_devices[case]
    assert got["rows_are_row0_plus_new"] and got["causal"] and got["self"], got


@pytest.mark.parametrize("case", CASES)
def test_padding_rows_empty_and_lists_left_packed(on_8_devices, case):
    got = on_8_devices[case]
    assert got["padding_empty"] and got["left_packed"], got


@pytest.mark.parametrize("case", CASES)
def test_identical_rows_short_context_equal_per_row_topk(on_8_devices, case):
    got = on_8_devices[case]
    assert got["equal_when_all_selectable"], got


@pytest.mark.parametrize("case", CASES)
def test_identical_rows_long_context_superset_of_per_row_topk(on_8_devices, case):
    got = on_8_devices[case]
    assert got["superset_when_identical"], got


def test_helpers_compose_under_jit(on_8_devices):
    """`_verify_share_score_inputs` + a top-k + `_verify_share_expand_dcp`, as
    the indexer ops run them, under jit on the 8-device mesh."""
    got = on_8_devices["op_helpers"]
    assert got["ok"], got


def test_expand_rows_dcp_tpu7x_cost_analysis_no_scalar_spills():
    """Deviceless ``tpu7x:2x2x1`` compilation check ensuring ``expand_rows_dcp``
    stays vectorized (`bytes accessed < 20 MB` across `T = 64..128`, `k = 2048`)
    rather than scalarizing into per-element 4 KB HBM gathers."""
    script = """
import jax
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import verify_share as vs

topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
mesh = Mesh(topo.devices, ("dcp",))
sharded = NamedSharding(mesh, P("dcp"))
rep = NamedSharding(mesh, P())

for T, S in ((64, 16), (80, 20), (96, 24), (128, 32)):
    C = vs.shared_row_count(T, S, 8, 256)
    assert C is not None
    @jax.jit
    def fn(g, sl, cu, rid):
        return vs.expand_rows_dcp(
            g, sl, cu, mesh=mesh, axis_name="dcp",
            num_tokens=T, dcp_size=8, interleave_size=64, num_new=3, rank_ids=rid,
        )
    comp = fn.trace(
        jax.ShapeDtypeStruct((8 * C, 2048), jnp.int32, sharding=sharded),
        jax.ShapeDtypeStruct((S,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((S + 1,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((8,), jnp.int32, sharding=sharded),
    ).lower().compile()
    ca = comp.cost_analysis()
    d = ca[0] if isinstance(ca, list) else ca
    bytes_acc = float(d["bytes accessed"])
    assert bytes_acc < 20_000_000, f"T={T}: bytes accessed={bytes_acc} >= 20 MB"
"""
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


def _worker():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import verify_share as vs

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == N_DEV, devices
    axis = "dcp"
    mesh = Mesh(np.asarray(devices), (axis,))
    sharded = NamedSharding(mesh, P(axis))
    results = {}

    def expand(rows_c, seq_lens, cu, num_tokens, il, use_rank_ids):
        dcp = N_DEV
        glob = jax.device_put(
            jnp.asarray(rows_c.reshape(dcp * rows_c.shape[1], -1)), sharded
        )
        rank_ids = (
            jax.device_put(jnp.arange(dcp, dtype=jnp.int32), sharded)
            if use_rank_ids
            else None
        )

        @jax.jit
        def fn(g, sl, c, *rid):
            return vs.expand_rows_dcp(
                g,
                sl,
                c,
                mesh=mesh,
                axis_name=axis,
                num_tokens=num_tokens,
                dcp_size=dcp,
                interleave_size=il,
                num_new=K_SPEC,
                rank_ids=rid[0] if rid else None,
            )

        args = (glob, jnp.asarray(seq_lens), jnp.asarray(cu))
        if rank_ids is not None:
            args += (rank_ids,)
        return np.asarray(fn(*args)).reshape(dcp, num_tokens, -1)

    def shared_path(scores, seq_lens, cu, T, C, k, il, width, use_rank_ids):
        row_idx, sl_c, cu_c, _ = (
            np.asarray(a)
            for a in vs.compact_metadata(
                jnp.asarray(seq_lens), jnp.asarray(cu), T, C, vs.MODE_MIXED
            )
        )
        scores_c = scores[row_idx]
        rows_c = _ref_rows(scores_c, sl_c, cu_c, C, k, N_DEV, il, width)
        return expand(rows_c, seq_lens, cu, T, il, use_rank_ids)

    def check(name, q_lens, il, use_rank_ids, k, width, T, S, seed):
        rng = np.random.default_rng(seed)
        C = vs.shared_row_count(T, S, N_DEV, 256)
        assert C is not None
        res = {}
        # Long contexts, random per-row scores.
        seq_lens, cu = _batch(rng, q_lens, 3 * k, 6 * k, S, T)
        max_pos = int(seq_lens.max()) + 1
        scores = rng.standard_normal((T, max_pos)).astype(np.float32)
        full = _ref_rows(scores, seq_lens, cu, T, k, N_DEV, il, width)
        shared = shared_path(scores, seq_lens, cu, T, C, k, il, width, use_rank_ids)
        row0, plus_new, causal, self_ok, pad = True, True, True, True, True
        for r in range(N_DEV):
            fs, ss = _sets(full[r]), _sets(shared[r])
            for i, q_len in enumerate(q_lens):
                p0 = seq_lens[i] - q_len
                t0 = cu[i]
                row0 &= fs[t0] == ss[t0]
                for j in range(q_len):
                    new = [p0 + o for o in range(max(1, j - K_SPEC + 1), j + 1)]
                    own, loc = _owner_local(new, N_DEV, il)
                    want = fs[t0] | {int(x) for x, o in zip(loc, own) if o == r}
                    plus_new &= ss[t0 + j] == want
                    glob = {
                        int(x // il) * N_DEV * il + r * il + int(x % il)
                        for x in ss[t0 + j]
                    }
                    causal &= all(g <= p0 + j for g in glob)
                    o_self, l_self = _owner_local(p0 + j, N_DEV, il)
                    if j > 0 and o_self == r:
                        self_ok &= int(l_self) in ss[t0 + j]
            pad &= all(len(s) == 0 for s in ss[cu[-1] :])
        res.update(
            row0_exact=bool(row0),
            rows_are_row0_plus_new=bool(plus_new),
            causal=bool(causal),
            self=bool(self_ok),
            padding_empty=bool(pad),
            left_packed=all(_left_packed(shared[r]) for r in range(N_DEV)),
        )
        # Identical rows within each request.
        ident = scores.copy()
        for i, q_len in enumerate(q_lens):
            ident[cu[i] : cu[i] + q_len] = scores[cu[i]]
        # Only verify-shaped requests (at most K + 1 rows) are claimed exact;
        # a longer prompt chunk keeps just its K newest positions.
        verify_rows = [
            t
            for i, q_len in enumerate(q_lens)
            if q_len <= K_SPEC + 1
            for t in range(cu[i], cu[i] + q_len)
        ]
        # (a) every position selectable: shared == per-row top-k.
        short_lens, short_cu = _batch(rng, q_lens, 1, k - K_SPEC, S, T)
        f_short = _ref_rows(ident, short_lens, short_cu, T, k, N_DEV, il, width)
        s_short = shared_path(
            ident, short_lens, short_cu, T, C, k, il, width, use_rank_ids
        )
        res["equal_when_all_selectable"] = all(
            _sets(f_short[r][verify_rows]) == _sets(s_short[r][verify_rows])
            for r in range(N_DEV)
        )
        # (b) long contexts: per-row top-k is a subset of the shared rows.
        f_long = _ref_rows(ident, seq_lens, cu, T, k, N_DEV, il, width)
        s_long = shared_path(ident, seq_lens, cu, T, C, k, il, width, use_rank_ids)
        sup = True
        for r in range(N_DEV):
            for a, b in zip(
                _sets(f_long[r][verify_rows]), _sets(s_long[r][verify_rows])
            ):
                sup &= a <= b
        res["superset_when_identical"] = bool(sup)
        results[name] = res

    # Cap-16 steady state: 16 MTP requests, 64-row bucket, interleave 4.
    check("dcp8_il4_rank_ids", [4] * 16, 4, True, 64, 64, 64, 16, 1)
    check("dcp8_il4_rank_data", [4] * 15, 4, False, 64, 64, 64, 16, 2)
    # Cap-20 bucket with mixed q_lens (fresh requests, a 6-row chunk).
    check(
        "dcp8_il1_mixed_qlens", [4, 1, 4, 6, 1, 4, 4, 2, 4], 1, True, 32, 48, 80, 20, 3
    )

    # The op-side helpers, composed as the indexer ops run them.
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as m

    rng = np.random.default_rng(7)
    T, S, k, il, width = 64, 16, 64, 4, 64
    share = (1, K_SPEC, 256, 16)
    seq_lens, cu = _batch(rng, [4] * 14, 3 * k, 5 * k, S, T)
    max_pos = int(seq_lens.max()) + 1
    scores = rng.standard_normal((T, max_pos)).astype(np.float32)
    q = jnp.arange(T, dtype=jnp.float32)[:, None, None]
    w = jnp.ones((T, 1), jnp.float32)
    dist = jnp.asarray([0, 0, 14], jnp.int32)
    rows, q_c, _, sl_c, cu_c, dist_c = m._verify_share_score_inputs(
        share, q, w, jnp.asarray(seq_lens), jnp.asarray(cu), dist, N_DEV
    )
    off = m._verify_share_score_inputs(
        None, q, w, jnp.asarray(seq_lens), jnp.asarray(cu), dist, N_DEV
    )
    ok = rows == 16 and off[0] is None and off[1] is q
    row_idx = np.asarray(q_c[:, 0, 0]).astype(np.int32)
    rows_c = _ref_rows(
        scores[row_idx], np.asarray(sl_c), np.asarray(cu_c), rows, k, N_DEV, il, width
    )
    glob = jax.device_put(jnp.asarray(rows_c.reshape(N_DEV * rows, -1)), sharded)
    rank_ids = jax.device_put(jnp.arange(N_DEV, dtype=jnp.int32), sharded)
    got = jax.jit(
        lambda g, sl, c, rid: m._verify_share_expand_dcp(
            share,
            rows,
            g,
            sl,
            c,
            num_tokens=T,
            mesh=mesh,
            dcp_size=N_DEV,
            interleave_size=il,
            rank_ids=rid,
        )
    )(glob, jnp.asarray(seq_lens), jnp.asarray(cu), rank_ids)
    got = np.asarray(got).reshape(N_DEV, T, -1)
    want = shared_path(scores, seq_lens, cu, T, rows, k, il, width, True)
    ok &= bool(np.array_equal(got, want))
    ok &= np.asarray(dist_c).tolist() == [0, 0, 14]
    passthrough = m._verify_share_expand_dcp(
        share,
        None,
        glob,
        jnp.asarray(seq_lens),
        jnp.asarray(cu),
        num_tokens=T,
        mesh=mesh,
        dcp_size=N_DEV,
        interleave_size=il,
        rank_ids=rank_ids,
    )
    ok &= passthrough is glob
    results["op_helpers"] = {"ok": bool(ok)}

    print("RESULT " + json.dumps(results))


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
