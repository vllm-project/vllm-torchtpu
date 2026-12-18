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
"""TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX: head-parallel rounds whose longest
prefill request holds more tokens run the tile kernel whatever the union
inflation says.

- (host devices, interpret) `attend_and_merge` at DCP 4 with the page-major
  kernel on (a threshold every call clears): a limit below the step's
  contexts gives the tile kernel's bits (the run without the page-major
  kernel), within tolerance of the page-major run; a limit above them gives
  the page-major run's bits.
- The value is parsed at trace time (0 / unset = off).
- The 4-bit DCP4 op keeps its compiled region's placeholder lists with the
  flag off and on, and traces under ``torch.compile(fullgraph=True)`` with it
  on (the flag and its log live in the JAX body, which Dynamo never runs).
"""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

_SCRIPT = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from tests.models.minimax_m3 import test_msa_index_reuse as t
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as L
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4

    t.TOPK = 16  # the page-major kernel wants whole 1024-word pair copies (128 rows x 16)
    t.CTX_LENS = [1100, 1800, 0, 40]
    L.configure_max_free(10.0, enabled=True, mxu_mask=True)
    assert L.MAX_FREE_BF16_QUERIES
    dcp, R = 4, 2
    g = dcp // R
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=4, rs_out_precision=False, head_parallel_min_tokens=8,
                  interpret=True)
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep = P("d"), P()
    cat = lambda i, src: jnp.concatenate([c[i] for c in src])
    t.Q_LENS = [1, 130, 3, 1]
    rng, num_tokens, meta = t._setup(7, dcp)
    seq_lens = np.asarray(meta[0])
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

    # The page-major kernel now gives the tile kernel's bits on these
    # selections, so the gate runs tell the branches apart by a poisoned
    # page-major kernel (its output rows set to 7).
    from vllm_torchtpu.models.minimax_m3.kernels import msa_prefill_pairs as MP
    real = MP.msa_sparse_attention_lse_pairs

    def poisoned(*a, **k):
        o, l = real(*a, **k)
        return o * 0 + 7.0, l

    res = {}
    for name, pairs, limit in (("tiles", "", ""), ("pairs", "0.01", ""),
                               ("gate_on", "0.01", "1"), ("gate_off", "0.01", "1000000000")):
        MP.msa_sparse_attention_lse_pairs = poisoned if name.startswith("gate") else real
        os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS"] = pairs
        os.environ["TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX"] = limit
        jax.clear_caches()  # both flags are read when the program is traced
        res[name] = np.asarray(jax.jit(run)().astype(jnp.float32))
        print(name, flush=True)
    rows = sum(t.Q_LENS)
    a, p = res["tiles"][:rows], res["pairs"][:rows]
    assert np.all(np.isfinite(a)) and np.abs(a).sum() > 0
    rel = float(np.linalg.norm(a - p) / np.linalg.norm(a))
    print("tiles vs pairs rel", rel, flush=True)
    assert rel < 2e-2, rel
    # Below the limit the tile kernel runs (the poisoned page-major one does not).
    assert np.array_equal(res["gate_on"], res["tiles"]), float(np.abs(res["gate_on"] - res["tiles"]).max())
    # Above it the page-major kernel runs (its poisoned rows show).
    assert not np.array_equal(res["gate_off"], res["tiles"]), "the page-major kernel did not run"
    print("OK", int(seq_lens.max()))
    """
)


def test_pairs_max_ctx_tiles_and_tolerance():
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=2400,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_pairs_max_ctx_parse(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    monkeypatch.delenv("TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX", raising=False)
    assert H.hp_pairs_max_ctx() == 0
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX", "")
    assert H.hp_pairs_max_ctx() == 0
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX", "65536")
    assert H.hp_pairs_max_ctx() == 65536


# --- compiled-region checks of the DCP4 op (torch_tpu) ---

ENVS = {
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "3.5",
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
            ft.SCALE * 3.625, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
            fp4=True, decode_rows=8,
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


def test_pairs_max_ctx_keep_placeholders(dcp_op, monkeypatch):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    fn, make_args = _op_call(dcp_op)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX",
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=("", "65536"),
    )


def test_pairs_max_ctx_dynamo_fullgraph(dcp_op, monkeypatch):
    built, shape, ft = dcp_op
    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX", "65536")
    fn, make_args = _op_call(dcp_op)
    num = NUM_TOKENS[0]
    torch._dynamo.reset()
    out = torch.compile(
        lambda *a: fn(*a) + 1, backend="eager", fullgraph=True
    )(*make_args(num))
    assert out.shape == (num, shape["heads"], ft.HEAD_DIM)
