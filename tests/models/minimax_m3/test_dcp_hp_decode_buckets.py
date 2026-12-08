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
"""TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS: a head-parallel step attends its
decode rows in the smallest configured row count that holds them.

- (host devices, interpret) `attend_and_merge` and `attend_and_merge_indexed`
  at DCP 4 give the same output bits with the flag off and with a bucket that
  holds the step's decode rows (decode rows not first: the scatter merge),
  with a bucket too small for them (the full-size branch), and with the 0
  bucket ("0/8") on a step with and without decode rows (the skipped branch).
- The spec is parsed at trace time: multiples of 8 (0 included) below the
  static rows.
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
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4

    dcp, R = 4, 2
    g = dcp // R
    DECODE_ROWS = 4  # rows = MAX_SEQS * 4 = 16
    seen = []
    orig = H.hp_decode_buckets
    def spy(rows):
        out = orig(rows)
        seen.append((rows, out))
        return out
    H.hp_decode_buckets = spy
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=DECODE_ROWS, rs_out_precision=False, head_parallel_min_tokens=8,
                  interpret=True)
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep = P("d"), P()
    cat = lambda i, src: jnp.concatenate([c[i] for c in src])

    # (q_lens, overlap settings): 1 + 3 + 1 = 5 decode rows fit the 8-row
    # bucket; 4 + 3 + 4 = 11 do not (the full-size branch); no request of
    # <= DECODE_ROWS tokens: no decode rows (the 0 bucket).
    cases = (([1, 130, 3, 1], ("0", "1")), ([4, 130, 3, 4], ("0",)),
             ([9, 130, 12, 9], ("0", "1")))
    for q_lens, overlaps in cases:
        t.Q_LENS = q_lens
        rng, num_tokens, meta = t._setup(7, dcp)
        layer = t._layer(rng, num_tokens, dcp, g, "fp4")
        dist = jnp.asarray([0, 0, len(t.Q_LENS)], jnp.int32)
        caches, cands = t._full(layer, meta, dcp)
        writes = t._shared_writes(layer, meta, dcp)
        q = msa_fp4.rotate_queries(layer["q"])
        hl = q.shape[1] // dcp
        q_r = jnp.concatenate([q[:, r * hl:(r + 1) * hl] for r in range(dcp)])

        def base():
            f = lambda rank, q, kv, sc, cand, *m: H.attend_and_merge(
                rank, q, kv, sc, cand, *m, **common)
            return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 5 + (rep,) * 4,
                                 out_specs=sh, check_vma=False)(
                jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, caches), cat(2, caches),
                jnp.concatenate(list(cands)), *meta, dist)

        def indexed():
            f = lambda rank, q, kv, sc, iq, ic, *m: H.attend_and_merge_indexed(
                rank, q, kv, sc, iq, ic, *m, **common, **t.CONFIG)
            iq = jnp.concatenate([layer["iq"]] * dcp)
            return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 6 + (rep,) * 4,
                                 out_specs=sh, check_vma=False)(
                jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, writes), cat(2, writes),
                iq, cat(1, writes), *meta, dist)

        for overlap in overlaps:
            os.environ["TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER"] = overlap
            os.environ["TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES"] = overlap
            run = indexed if overlap == "1" else base
            res = {}
            for spec in ("", "8", "0/8"):
                os.environ["TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS"] = spec
                jax.clear_caches()  # the flag is read when the program is traced
                res[spec] = np.asarray(jax.jit(run)().astype(jnp.float32))
                print(q_lens, overlap, repr(spec), seen[-1], flush=True)
            assert [b for _, b in seen[-3:]] == [[], [8], [0, 8]], seen[-3:]
            a = res[""]
            assert np.all(np.isfinite(a[: sum(t.Q_LENS)])) and np.abs(a).sum() > 0
            for spec in ("8", "0/8"):
                assert np.array_equal(a, res[spec]), (
                    q_lens, overlap, spec, float(np.abs(a - res[spec]).max()))
    print("OK")
    """
)


def test_decode_buckets_same_bits():
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=2400,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_decode_buckets_parse(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    monkeypatch.delenv("TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS", raising=False)
    assert H.hp_decode_buckets(512) == []
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS", "256")
    assert H.hp_decode_buckets(512) == [256]
    assert H.hp_decode_buckets(256) == []
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS", "256/128,100,512,128")
    assert H.hp_decode_buckets(512) == [128, 256]
    assert H.hp_decode_buckets(384) == [128, 256]
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS", "0/8")
    assert H.hp_decode_buckets(256) == [0, 8]


# --- compiled-region checks of the DCP4 op (torch_tpu) ---

ENVS = {
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A": "1",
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


def test_decode_buckets_keep_placeholders(dcp_op, monkeypatch):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    fn, make_args = _op_call(dcp_op)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS",
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=("", "256", "128/256", "0/256"),
    )


def test_decode_buckets_dynamo_fullgraph(dcp_op, monkeypatch):
    built, shape, ft = dcp_op
    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS", "128/256")
    fn, make_args = _op_call(dcp_op)
    num = NUM_TOKENS[0]
    torch._dynamo.reset()
    out = torch.compile(
        lambda *a: fn(*a) + 1, backend="eager", fullgraph=True
    )(*make_args(num))
    assert out.shape == (num, shape["heads"], ft.HEAD_DIM)
