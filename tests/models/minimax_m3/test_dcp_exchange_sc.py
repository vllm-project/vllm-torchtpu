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
"""TPU_MINIMAX_M3_DCP_EXCHANGE_SC: the asynchronous head-parallel MSA page
exchange issued by the SparseCore (`msa_exchange_sc`).

- (host devices, interpret; the SparseCore mesh built for a tpu7x abstract
  device) one scalar subcore fills the live slots of both outputs with the
  same bits as `exchange_head_pages` (forwarding, scale rows riding): both
  replicas, odd and even live counts, scale row offsets, nothing live;
  given the page list, or building it from the block table ("2e").
  Interpret mode keeps only the first SparseCore's remote writes (two
  cores: the second core's slots stay unset), so two cores are checked on
  TPU only.
- The flag is read at trace time and only when the exchange forwards with
  the scale rows riding.
- The 4-bit DCP4 op keeps its compiled region's placeholder lists with the
  flag off and on, and traces under ``torch.compile(fullgraph=True)`` with it
  on (the flag and its log live in the JAX body, which Dynamo never runs).
"""

import subprocess
import sys
import textwrap

import pytest
import torch

_RUN = textwrap.dedent(
    """
    import os, functools
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax._src.mesh import AbstractDevice, AbstractMesh
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_exchange_sc as X, msa_fp4
    dcp, R, D, S, pool, part = 4, 2, 128, 128, 40, 12
    heads = dcp // R
    # The SparseCore mesh reads the device's SparseCore info: tpu7x's.
    tpu = AbstractMesh((8,), ("x",), axis_types=(jax.sharding.AxisType.Auto,),
                       abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with jax.sharding.use_abstract_mesh(tpu):
        X._scalar_mesh(1)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]).reshape(2, 4), ("g", "d"))
    SP = P(("g", "d"))
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, SP))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    rng = np.random.default_rng(0)
    kv = put(rng.integers(0, 256, (8, pool, S // 8, 4, heads * 2 * D)).astype(np.uint8))
    sc = put(rng.uniform(0.01, 0.03, (8, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32))
    # The round's logical blocks: request 0's 9, request 1 none, request 2's 15
    # (block-table rows of width 16); buffer slot j * part + i = logical block
    # i * R + j (`round_pages`).
    logical = rng.permutation(pool)[: 2 * part].astype(np.int32)
    bt = np.zeros((3, 16), np.int32); bt[0, :9] = logical[:9]; bt[2, :15] = logical[9:]
    tables = (rep(bt), rep(np.array([0, 9, 9], np.int32)), rep(np.array([9, 0, 15], np.int32)))
    slot = np.arange(2 * part)
    pages = rep(logical[slot % part * R + slot // part])
    ranks = put(np.tile(np.arange(dcp, dtype=np.int32), 2)[:, None])
    def run(cores, live, row0, in_kernel=False):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(SP, SP, SP, P(), P(), P()),
                           out_specs=(SP, SP), check_vma=False)
        def f(rank, kv, sc, pages, live, tables):
            kw = dict(axis="d", dcp=dcp, replicas=R, head_width=2 * D)
            if cores == 0:
                o, s = H.exchange_head_pages(kv[0], pages, live, rank[0], scale_cache=sc[0],
                                             scale_row0=row0, direct=False, interpret=True, **kw)
            else:
                tk = dict(zip(("block_tables", "request_base", "request_blocks"), tables))
                o, s = X.exchange_head_pages_sc(kv[0], sc[0], pages, live, scale_row0=row0,
                                                num_cores=cores, interpret=True,
                                                **(tk if in_kernel else {}), **kw)
            return o[None], s[None]
        o, s = f(ranks, kv, sc, pages, rep(np.array([live], np.int32)), tables)
        m = np.zeros((R, part), bool)
        for j in range(R):
            m[j, : int(np.clip((live - j + R - 1) // R, 0, part))] = True
        o = np.asarray(o).transpose(0, 2, 1, 3, 4, 5, 6)[:, :, m]
        s = np.asarray(s).transpose(0, 2, 1, 3, 4, 5)[:, :, m][..., :2, :]
        return o, s
    for live, row0 in ((21, 0), (8, 2), (24, 0), (0, 0)):
        ref = run(0, live, row0)
        for in_kernel in (False, True):
            got = run(1, live, row0, in_kernel)
            assert all(np.array_equal(a, b) for a, b in zip(ref, got)), (live, row0, in_kernel)
    print("EXCHANGE_SC_OK")
    """
)


# The round's slots split into two calls (`sparse`, the second writing into
# the first's buffers): the same bytes in every live slot as one call.
_RUN_SPLIT = _RUN.split("    def run(cores")[0] + textwrap.dedent(
    """
    def run(live, row0, mask):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(SP, SP, P(), P(), P(), P()),
                           out_specs=(SP,) * 4, check_vma=False)
        def f(kv, sc, pages, first, second, live):
            kw = dict(axis="d", dcp=dcp, replicas=R, head_width=2 * D, scale_row0=row0,
                      num_cores=1, interpret=True)
            o, s = X.exchange_head_pages_sc(kv[0], sc[0], pages, live, **kw)
            a = X.exchange_head_pages_sc(kv[0], sc[0], first, live, sparse=True, **kw)
            o2, s2 = X.exchange_head_pages_sc(kv[0], sc[0], second, live, sparse=True,
                                              into=a, **kw)
            return o[None], s[None], o2[None], s2[None]
        p = np.asarray(pages)
        first, second = np.where(mask, -1, p), np.where(mask, p, -1)
        out = f(kv, sc, pages, rep(first), rep(second), rep(np.array([live], np.int32)))
        m = np.zeros((R, part), bool)
        for j in range(R):
            m[j, : int(np.clip((live - j + R - 1) // R, 0, part))] = True
        o, s, o2, s2 = (np.asarray(x) for x in out)
        rows = lambda o: o.transpose(0, 2, 1, 3, 4, 5, 6)[:, :, m]
        srows = lambda s: s.transpose(0, 2, 1, 3, 4, 5)[:, :, m][..., :2, :]
        return (rows(o), srows(s)), (rows(o2), srows(s2))
    logical_of_slot = slot % part * R + slot // part
    for live, row0 in ((21, 0), (8, 2), (24, 0)):
        for mask in (logical_of_slot >= live - 3, rng.random(2 * part) < 0.4,
                     np.zeros(2 * part, bool), np.ones(2 * part, bool)):
            ref, got = run(live, row0, mask)
            assert all(np.array_equal(a, b) for a, b in zip(ref, got)), (live, row0, mask)
    print("EXCHANGE_SPLIT_OK")
    """
)


def test_sparsecore_exchange_split_matches_one_call():
    out = subprocess.run(
        [sys.executable, "-c", _RUN_SPLIT], capture_output=True, text=True, timeout=5400
    )
    assert "EXCHANGE_SPLIT_OK" in out.stdout, out.stdout[-3000:] + out.stderr[-6000:]


def test_exchange_ahead_gating(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    big = 1 << 30
    for k, v in {
        "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
        "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
        "TPU_MINIMAX_M3_DCP_EXCHANGE_SC": "2",
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "0.5",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.delenv("TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD", raising=False)
    assert H.exchange_ahead(1024, big, 2) == 0  # off by default
    monkeypatch.setenv("TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD", "60")
    assert H.exchange_ahead(1024, big, 2) == 60
    assert H.exchange_ahead(3072, big, 2) == 60
    assert H.exchange_ahead(4096, big, 2) == 0  # AHEAD_BELOW_TOKENS (4096)
    assert H.exchange_ahead(1024, 1 << 20, 2) == 0  # a cache exchanged synchronously
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "2e")
    assert H.exchange_ahead(1024, big, 2) == 0  # no page list to split
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "2")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "2")
    assert H.exchange_ahead(1024, big, 2) == 0  # not every call page-major
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.5")
    monkeypatch.setenv("TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD", "101")
    with pytest.raises(ValueError):
        H.exchange_ahead(1024, big, 2)


def test_exchange_ahead_blocks_several_requests_on_large_steps():
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    # Pages of 128 tokens, DCP 8: logical blocks of 1024 tokens.
    seq_lens = jnp.array([20480 + 4096, 10240 + 4096, 0], jnp.int32)
    cu = jnp.array([0, 4096, 8192, 8192], jnp.int32)
    both = jnp.array([True, True, False])
    one = jnp.array([True, False, False])

    def blocks(num_tokens, hp_req):
        return np.asarray(H._ahead_blocks(seq_lens, cu, 128, 8, 50, num_tokens, hp_req))

    assert blocks(8192, both).tolist() == [10, 5, 0]
    assert blocks(8192, one).tolist() == [0, 0, 0]  # one request: no ahead
    assert blocks(2048, one).tolist() == [10, 5, 0]  # small steps keep it


def test_sparsecore_exchange_matches_exchange_with_scales():
    out = subprocess.run(
        [sys.executable, "-c", _RUN], capture_output=True, text=True, timeout=5400
    )
    assert "EXCHANGE_SC_OK" in out.stdout, out.stdout[-3000:] + out.stderr[-6000:]


def test_exchange_sc_gating(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    monkeypatch.delenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", raising=False)
    assert envs.TPU_MINIMAX_M3_DCP_EXCHANGE_SC == ""
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES", "1")
    assert H.exchange_sc(2, False) == 0  # off by default
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "2")
    assert H.exchange_sc(2, False) == 2
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "5")
    assert H.exchange_sc(2, False) == 2  # two SparseCores
    assert H.exchange_sc(2, True) == 0  # direct: no forwarding stage
    assert H.exchange_sc(1, False) == 0  # one replica: nothing to forward
    assert not H.exchange_sc_in_kernel_pages()
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "2e")
    assert H.exchange_sc(2, False) == 2 and H.exchange_sc_in_kernel_pages()
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "x")
    with pytest.raises(ValueError):
        H.exchange_sc(2, False)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "2")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES", "0")
    assert H.exchange_sc(2, False) == 0  # scales by XLA collectives


def test_sparsecore_exchange_rejects_unsupported():
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.kernels import msa_exchange_sc as X

    kv = jnp.zeros((8, 16, 4, 512), jnp.uint8)
    sc = jnp.zeros((8, 8, 128), jnp.float32)
    pages = jnp.zeros((4,), jnp.int32)
    one = jnp.zeros((1,), jnp.int32)
    kw = dict(axis="d", dcp=4, head_width=256)
    with pytest.raises(ValueError):
        X.exchange_head_pages_sc(kv, sc, pages, one, replicas=1, **kw)
    with pytest.raises(ValueError):
        X.exchange_head_pages_sc(kv.astype(jnp.bfloat16), sc, pages, one, replicas=2, **kw)
    with pytest.raises(ValueError):
        X.exchange_head_pages_sc(kv, sc[:, :2], pages, one, replicas=2, **kw)


# --- compiled-region checks of the DCP4 op (torch_tpu) ---

ENVS = {
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
}
NUM_TOKENS = (4096, 8192)  # head-parallel steps (>= HEAD_PARALLEL_MIN_TOKENS)


@pytest.fixture(scope="module")
def dcp_op():
    pytest.importorskip("torch_tpu")
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2)
    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    for k, v in ENVS.items():
        mp.setenv(k, v)
    dcp_mod.get_dcp_group = lambda: ft._Group(shape["dcp"])
    try:
        built = msa_ops.get_msa_dcp_op(
            ft.SCALE * 3.875, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
            fp4=True, decode_rows=4,
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    yield built, shape, ft
    mp.undo()
    msa_ops.get_msa_dcp_op.cache_clear()


def _op_call(dcp_op):
    built, shape, ft = dcp_op
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )

    def fn(q, k, v, iq, ik):
        return built(q, k, v, iq, ik, *caches, meta, **extra)

    def make_args(t):
        return [
            ft._empty((t, shape["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    return fn, make_args


def test_exchange_sc_keeps_placeholders(dcp_op, monkeypatch):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    fn, make_args = _op_call(dcp_op)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="TPU_MINIMAX_M3_DCP_EXCHANGE_SC",
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=("", "2e"),
    )


def test_exchange_sc_dynamo_fullgraph(dcp_op, monkeypatch):
    built, shape, ft = dcp_op
    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EXCHANGE_SC", "2e")
    fn, make_args = _op_call(dcp_op)
    num = NUM_TOKENS[0]
    torch._dynamo.reset()
    out = torch.compile(
        lambda *a: fn(*a) + 1, backend="eager", fullgraph=True
    )(*make_args(num))
    assert out.shape == (num, shape["heads"], ft.HEAD_DIM)


AHEAD_ENVS = {
    **ENVS,
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SC": "2",
    "TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD": "60",
    "TPU_MINIMAX_M3_DCP_HEAD_PARALLEL_MIN_TOKENS": "1024",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "0.5",
}


def _two_layers_ahead(monkeypatch, dcp=4, g=2):
    """Two layers of the DCP4 op with TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD: the
    first exchanges the second's cached pages (caches past the asynchronous
    exchange's size floor)."""
    pytest.importorskip("torch_tpu")
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    for k, v in AHEAD_ENVS.items():
        monkeypatch.setenv(k, v)
        # As envs parses it (the 2-core SparseCore spec stays a string).
        value = v if k.endswith("_SC") else float(v) if "." in v else int(v)
        monkeypatch.setattr(envs, k, value, raising=False)
    # The page-major kernel (which the exchange ahead is grouped with) runs.
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE_BF16_QUERIES", True)
    shape = dict(ft.SERVED["c64"], dcp=dcp, g=g, pages=4096)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: ft._Group(shape["dcp"]))
    msa_ops.get_msa_dcp_op.cache_clear()
    built = msa_ops.get_msa_dcp_op(
        ft.SCALE * 3.875, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
        fp4=True, decode_rows=4,
    )  # fmt: skip
    for layer in range(2):
        built.prepare_layer(layer, 2, 0)
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [
        tuple(c(shape).to("meta") for c in (ft._kv, ft._index, ft._scale))
        for _ in range(2)
    ]
    dcp_rank = ft._empty((1,), ft.I32).to("meta")
    hadamard = ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta")

    def fn(q, k, v, iq, ik):
        outs = []
        for layer, (kv, index, scales) in enumerate(caches):
            nxt = {"next_caches": caches[1][::2]} if layer == 0 else {}
            out, _ = built(
                q, k, v, iq, ik, kv, index, meta, dcp_rank=dcp_rank,
                scale_cache=scales, hadamard=hadamard, layer_id=layer,
                row_amax=True, **nxt,
            )  # fmt: skip
            outs.append(out)
        return outs[0] + outs[1]

    def make_args(t):
        return [
            ft._empty((t, shape["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    return fn, make_args, msa_ops


def test_exchange_ahead_keeps_placeholders_across_buckets(monkeypatch):
    """A bucket that exchanges ahead (1024 tokens) and one that does not
    (4096, the exclusive bound) give the region the same inputs in the same
    order, so shape_variants can hand buckets between their traces."""
    from tests.utils.placeholder_signature import assert_same_placeholders

    fn, make_args, msa_ops = _two_layers_ahead(monkeypatch)
    assert_same_placeholders({"ahead": fn}, make_args, num_tokens=(1024, 4096))
    assert not msa_ops._exchanged_ahead  # every buffer was taken by its layer


def test_exchange_ahead_dynamo_fullgraph(monkeypatch):
    """At 1024 tokens the first layer's op returns the second layer's buffers
    and the second layer's op takes them (the ahead ops are the ones traced)."""
    fn, make_args, msa_ops = _two_layers_ahead(monkeypatch)
    targets = []

    def backend(gm, example_inputs):
        targets.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm

    for num, ahead in ((1024, True), (4096, False)):
        targets.clear()
        torch._dynamo.reset()
        torch.compile(fn, backend=backend, fullgraph=True)(*make_args(num))
        names = [t for t in targets if "attend_ix" in t]
        assert len(names) == 2, names
        assert all(("_a60" in n or "_c60" in n) == ahead for n in names), names
        assert ("_a60" in names[0] and "_c60" in names[1]) == ahead, names
    assert not msa_ops._exchanged_ahead
