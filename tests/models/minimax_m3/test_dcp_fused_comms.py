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
"""TPU_MINIMAX_M3_DCP_FUSED_COMMS: DCP-attention decode steps in two DCP
collective calls a layer. In Pallas interpret mode on an 8-rank mesh of CPU
devices (a subprocess: the device count is fixed at JAX start-up), at the
served geometry (4 KV heads x 2 replicas, 3 query heads a rank, 4-bit
caches, the served decode envs): the query heads riding the K/V rows' gather
plus the head merge inside the attention call give the all-to-all merge's
bits (`dcp_fused_comms_spmd.py`), at 8..256 tokens (one and several grid
steps a KV head, padding rows, rows nobody attends, the candidate gather and
exchange, e4m3 riding heads), ahead of the recursive-halving merge; the
jaxpr of the new path holds no merge collective; the gates; deviceless
tpu7x compiles at served shapes."""

import os
import subprocess
import sys

import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcp_fused_comms_spmd.py")


def _run(*argv, timeout=3000):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=f"{ROOT}:{ROOT}/src",
    )
    res = subprocess.run(
        [sys.executable, _WORKER, *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]
    return res.stdout


def _ctx(n, start=1500, step=300):
    return ",".join(str(start + step * i) for i in range(n))


@pytest.mark.parametrize(
    "ctx,pad,modes",
    [
        ("5000", 0, "local"),  # T 8: one tile, bf16 heads
        ("5000,3000", 0, "count,e4m3"),  # T 16: qk8, e4m3 riding heads
        ("5000,3000,700", 0, "empty"),  # T 24: three grid steps a KV head
        (_ctx(8), 0, "count"),  # T 64: the candidate gather
        (_ctx(16), 0, "count,local,empty,e4m3"),  # T 128: the candidate exchange
        (_ctx(31), 8, ""),  # T 256 with a padding request
    ],
)
def test_fused_comms_matches_a2a_bitwise(ctx, pad, modes):
    out = _run(ctx, str(pad), modes)
    for line in out.splitlines():
        if line.startswith("COUNT"):
            # The new path: the rows' gather (carrying the heads) and the
            # candidates' call; no query gather, no merge collective.
            assert int(line.split("got=")[1].split()[0]) == 2, line


def test_spans_and_gate(monkeypatch):
    spans = msa_dcp_heads.fused_comms_spans
    assert spans("") == [] and spans("1-512") == [(1, 512)]
    assert spans("1-48, 128-512") == [(1, 48), (128, 512)]
    with pytest.raises(ValueError):
        spans("512-1")
    with pytest.raises(ValueError):
        spans("a-b")
    env = msa_dcp_heads.FUSED_COMMS_ENV
    monkeypatch.delenv(env, raising=False)
    assert not msa_dcp_heads.fused_comms_enabled() and not msa_dcp_heads.fused_comms(64)
    monkeypatch.setenv(env, "1-512")
    assert msa_dcp_heads.fused_comms_enabled()
    assert msa_dcp_heads.fused_comms(8) and msa_dcp_heads.fused_comms(512)
    assert not msa_dcp_heads.fused_comms(520)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL", "1")
    sc = object()  # any 4-bit scale cache
    applies = msa_dcp_heads.fused_merge_applies
    assert applies(64, 4, 8, 24, sc)
    assert not applies(64, 4, 8, 24, None)  # 8/16-bit caches
    assert not applies(64, 3, 8, 24, sc)  # replicas do not tile the group
    assert not applies(64, 1, 8, 24, sc)  # one KV head: no one-call decode
    assert not applies(520, 4, 8, 24, sc)  # outside the interval
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL", "0")
    assert not applies(64, 4, 8, 24, sc)


@pytest.mark.parametrize("tokens", [8, 64, 128, 512])
def test_compiles_for_tpu7x(tokens, monkeypatch):
    """Mosaic lowers the merging decode attention call (and the rest of the
    fused heads path) at served shapes: DCP 8 = 4 KV heads x 2 replicas, 3
    query heads a rank, top-16, 512-token pages, 4-bit caches, served envs."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dcp_fused_comms_spmd as worker

    for name, value in worker.SERVED.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(msa_dcp_heads.FUSED_COMMS_ENV, "1-512")
    msa_attention_lse.configure_max_free(60.0, enabled=True, mxu_mask=True)
    dcp, reps, hl, d, topk, pages, pps = 8, 2, 3, 128, 16, 2048, 64
    g = dcp // reps
    seqs = max(4, tokens // 8)
    mesh = Mesh(np.array(topo.devices[:dcp]), ("dcp",))
    sh, rep, hs = P("dcp"), P(), P(None, "dcp")

    def s(shape, dt, spec):
        return jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))

    args = [
        s((dcp,), jnp.int32, sh),
        s((tokens, dcp * hl, d), jnp.bfloat16, rep),  # the gathered heads
        s((dcp * pages, 64, 4, 2 * g * d), jnp.uint8, sh),
        s((dcp * pages, 8, 512), jnp.float32, sh),
        s((dcp * tokens, g * 2 * topk), jnp.float32, sh),
        s((seqs,), jnp.int32, rep),
        s((seqs * pps,), jnp.int32, rep),
        s((seqs + 1,), jnp.int32, rep),
        s((3,), jnp.int32, rep),
    ]
    f = jax.jit(
        jax.shard_map(
            lambda *a: msa_dcp_heads.attend_and_merge(
                *a, axis="dcp", dcp=dcp, kv_head_replicas=reps, sm_scale=d**-0.5,
                topk=topk, decode_rows=8, rs_out_precision=True, q_gathered=True,
            ),  # fmt: skip
            mesh=mesh,
            in_specs=(sh, rep, sh, sh, sh, rep, rep, rep, rep),
            out_specs=hs,
            check_vma=False,
        )
    )
    text = f.lower(*args).compile().as_text()
    assert "minimax_m3_msa_sparse_attention_lse" in text
    assert "all-to-all" not in text and "reduce-scatter" not in text
