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
"""The fused DCP-4 decode attention call (`msa_dcp_fused4`,
TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS) against
`msa_dcp_heads._dcp_attend(merge_a2a=True)`, in Pallas interpret mode on a
4-rank mesh of 8 CPU devices (a subprocess: the device count is fixed at JAX
start-up): bit for bit at 8/32/64/128/256 decode rows (2 KV heads per group,
8 query heads per rank, 4-bit caches; padding rows, rows no rank attends,
rows only one rank attends, a dropped rank's candidates, the gathered query
heads, a shared scale page); the flag's routing in `attend_and_merge`; a
mutation (the partials' bf16 rounding skipped) that the comparison catches; the
eligibility rule; and deviceless tpu7x compiles at the served shapes."""

import os
import subprocess
import sys

import pytest

from vllm_torchtpu.models.minimax_m3.experimental import settings
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_fused4

# The repository root (tests/models/minimax_m3/experimental/ is 4 levels down).
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcp4_fused_spmd.py")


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


def _ctx(n, start=1500, step=300):
    return ",".join(str(start + step * i) for i in range(n))


@pytest.mark.nightly
@pytest.mark.parametrize(
    "ctx,pad,modes",
    [
        ("5000", 0, "control,route"),  # T 8
        ("5000,3000,700", 8, "empty,control,mutate"),  # T 32: a padding tile
        (_ctx(8), 0, "empty,route"),  # T 64
        # The two widest steps need more host memory than the CPU CI pod has
        # (8 interpreted devices); they run on the TPU agent.
        pytest.param(
            _ctx(15), 8, "empty", marks=pytest.mark.tpu_test
        ),  # T 128 (transposed candidate merge)
        pytest.param(
            _ctx(32, 1500, 250), 0, "empty", marks=pytest.mark.tpu_test
        ),  # T 256: 32-page groups
    ],
)
def test_fused4_matches_a2a_bitwise(ctx, pad, modes):
    _run(ctx, str(pad), modes)


@pytest.mark.nightly
def test_fused4_gathered_queries_shared_scales():
    """`q_gathered` (TPU_MINIMAX_M3_DCP_EARLY_Q_GATHER) and the layer's
    scales on a shared scale page: still bit for bit."""
    _run("5000,3000,700", "8", "gathered,shared,route")


def test_eligible():
    e = msa_dcp_fused4.eligible
    assert e(8, 32, dcp=4)
    assert e(32, 32, dcp=4)
    assert not e(40, 32, dcp=4)  # over the switch
    assert not e(12, 32, dcp=4)  # not whole 8-row tiles
    assert not e(8, 0, dcp=4)  # off
    assert not e(8, 32, dcp=2)
    assert not e(8, 32, dcp=8)
    assert not e(264, 512, dcp=4)  # past MAX_TOKENS
    assert e(256, 512, dcp=4)


def test_eligible_decode_options(monkeypatch):
    monkeypatch.setitem(settings.ACTIVE, "TPU_MINIMAX_M3_MSA_DECODE_OPT", "pps=16")
    assert msa_dcp_fused4.eligible(128, 256, dcp=4)
    assert not msa_dcp_fused4.eligible(136, 256, dcp=4)
    monkeypatch.setitem(settings.ACTIVE, "TPU_MINIMAX_M3_MSA_DECODE_OPT", "pair")
    assert not msa_dcp_fused4.eligible(32, 256, dcp=4)


def test_vmem_estimate_fits():
    for tokens in (8, 32, 128, 256):
        assert msa_dcp_fused4.vmem_bytes(tokens) < msa_dcp_fused4._VMEM_LIMIT_BYTES


@pytest.mark.parametrize(
    "tokens", [8, 32, 128, pytest.param(256, marks=pytest.mark.nightly)]
)
def test_compiles_for_tpu7x(tokens):
    """Mosaic lowers the fused call at the served shapes (8 query heads per
    rank, 2 KV heads per DCP-4 group, top-16, 128-token blocks, 4-bit
    caches) within its 32 MiB VMEM limit."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    dcp, hl, g, d, topk, pages, seqs, pps = 4, 8, 2, 128, 16, 4096, 32, 1024
    mesh = Mesh(np.array(topo.devices[:dcp]), ("dcp",))
    sh, rep, hs = P("dcp"), P(), P(None, "dcp")

    def s(shape, dt, spec):
        return jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))

    args = [
        s((dcp,), jnp.int32, sh),
        s((tokens, dcp * hl, d), jnp.bfloat16, hs),
        s((dcp * pages, 16, 4, 2 * g * d), jnp.uint8, sh),
        s((dcp * pages, 8, 128), jnp.float32, sh),
        s((dcp * tokens, g * 2 * topk), jnp.float32, sh),
        s((seqs,), jnp.int32, rep),
        s((seqs * pps,), jnp.int32, rep),
        s((seqs + 1,), jnp.int32, rep),
    ]
    f = jax.jit(
        jax.shard_map(
            lambda *a: msa_dcp_fused4.fused_attend_and_merge(
                *a, axis="dcp", dcp=dcp, sm_scale=d**-0.5, topk=topk
            ),
            mesh=mesh,
            in_specs=(sh, hs, sh, sh, sh, rep, rep, rep),
            out_specs=hs,
            check_vma=False,
        )
    )
    assert "minimax_m3_msa_dcp4_fused_decode" in f.lower(*args).compile().as_text()
