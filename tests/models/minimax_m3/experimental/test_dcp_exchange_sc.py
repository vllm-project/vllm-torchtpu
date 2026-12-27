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
"""dcp_exchange_sc: the asynchronous head-parallel MSA page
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

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

_RUN = textwrap.dedent(
    """
    import os, functools
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax._src.mesh import AbstractDevice, AbstractMesh
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H, msa_exchange_sc as X, msa_fp4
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


def test_sparsecore_exchange_matches_exchange_with_scales():
    out = subprocess.run(
        [sys.executable, "-c", _RUN], capture_output=True, text=True, timeout=5400
    )
    assert "EXCHANGE_SC_OK" in out.stdout, out.stdout[-3000:] + out.stderr[-6000:]


def test_exchange_sc_gating(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H

    model_plan.pin_value("dcp_exchange_sc", None, monkeypatch)
    assert model_plan.value("dcp_exchange_sc") == ""
    model_plan.pin_value("dcp_exchange_scales", "1", monkeypatch)
    assert H.exchange_sc(2, False) == 0  # off by default
    model_plan.pin_value("dcp_exchange_sc", "2", monkeypatch)
    assert H.exchange_sc(2, False) == 2
    model_plan.pin_value("dcp_exchange_sc", "5", monkeypatch)
    assert H.exchange_sc(2, False) == 2  # two SparseCores
    assert H.exchange_sc(2, True) == 0  # direct: no forwarding stage
    assert H.exchange_sc(1, False) == 0  # one replica: nothing to forward
    assert not H.exchange_sc_in_kernel_pages()
    model_plan.pin_value("dcp_exchange_sc", "2e", monkeypatch)
    assert H.exchange_sc(2, False) == 2 and H.exchange_sc_in_kernel_pages()
    model_plan.pin_value("dcp_exchange_sc", "x", monkeypatch)
    with pytest.raises(ValueError):
        H.exchange_sc(2, False)
    model_plan.pin_value("dcp_exchange_sc", "2", monkeypatch)
    model_plan.pin_value("dcp_exchange_scales", "0", monkeypatch)
    assert H.exchange_sc(2, False) == 0  # scales by XLA collectives


def test_sparsecore_exchange_rejects_unsupported():
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_exchange_sc as X,
    )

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
    "hp_exchange_overlap_indexer": "1",
    "dcp_exchange_async": "1",
    "dcp_exchange_scales": "1",
}
NUM_TOKENS = (4096, 8192)  # head-parallel steps (>= HEAD_PARALLEL_MIN_TOKENS)


@pytest.fixture(scope="module")
def dcp_op():
    pytest.importorskip("torch_tpu")
    from tests.models.minimax_m3.experimental import (
        test_msa_index_reuse_fake_tracing as ft,
    )
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2)
    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    for k, v in ENVS.items():
        model_plan.pin_value(k, v, mp)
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
        model_plan.pin_value(k, v, monkeypatch)
    fn, make_args = _op_call(dcp_op)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="dcp_exchange_sc",
        monkeypatch=monkeypatch,
        set_flag=lambda v: model_plan.pin_value("dcp_exchange_sc", v, monkeypatch),
        num_tokens=NUM_TOKENS,
        values=("", "2e"),
    )


def test_exchange_sc_dynamo_fullgraph(dcp_op, monkeypatch):
    built, shape, ft = dcp_op
    for k, v in ENVS.items():
        model_plan.pin_value(k, v, monkeypatch)
    model_plan.pin_value("dcp_exchange_sc", "2e", monkeypatch)
    fn, make_args = _op_call(dcp_op)
    num = NUM_TOKENS[0]
    torch._dynamo.reset()
    out = torch.compile(
        lambda *a: fn(*a) + 1, backend="eager", fullgraph=True
    )(*make_args(num))
    assert out.shape == (num, shape["heads"], ft.HEAD_DIM)
