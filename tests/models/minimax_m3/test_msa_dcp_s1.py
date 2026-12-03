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
"""S1 (TPU_MINIMAX_M3_S1_ATTN_FUSE): the one-program write + score + fused
DCP attention against the served score op + fused attention op, in Pallas
interpret mode on a 2-device CPU platform (a subprocess: the device count is
fixed at JAX start-up): bit for bit (output, KV / index caches, scale pages)
at the c4 / c16 decode buckets T 8..48 with the served options, a negative
control (a dropped candidate half must show), the eligibility rule, and
deviceless tpu7x compiles at the served shapes."""

import os
import subprocess
import sys

import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_s1

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcp_s1_spmd.py")


def _run(*argv, timeout=3000):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=2",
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


# (contexts, padding rows): 8 verify rows per request.
CELLS = {
    8: ("5000", 0),
    16: ("6000,2600", 0),
    24: ("5000,3000,700", 0),
    32: ("5000,3000,700", 8),  # a padding tile
    40: ("6000,2600,4100,900,1500", 0),
    48: ("6000,2600,4100,900,1500", 8),
}


@pytest.mark.parametrize("tokens", sorted(CELLS))
def test_s1_matches_served_path_bitwise(tokens):
    ctx, pad = CELLS[tokens]
    _run(ctx, str(pad), "served")


def test_s1_matches_default_options_bitwise():
    _run("6000,2600", "0")


@pytest.mark.parametrize(
    "tokens,mode",
    [(8, "split"), (16, "bf16"), (24, "split"), (32, "bf16"), (40, "split"), (48, "bf16")],
)
def test_s1_oproj_matches_served_path_bitwise(tokens, mode):
    """Rung 1 (TPU_MINIMAX_M3_S1_ATTN_OPROJ): the program's o_proj partial
    equals the two-op output through the served o_proj formula, bit for bit
    (caches and scale pages too)."""
    ctx, pad = CELLS[tokens]
    _run(ctx, str(pad), f"served,oproj={mode}")


def test_s1_oproj_fault_detected():
    """Negative control: rung 1 without the o_proj channel scale differs."""
    out = _run("6000,2600", "0", "served,oproj=split,faultscale")
    assert "fault detected" in out


def test_s1_fault_detected():
    """Negative control: the S1 program with half of its candidates dropped
    before the attention differs from the served path."""
    out = _run("6000,2600", "0", "served,fault")
    assert "fault detected" in out


@pytest.mark.parametrize("tokens", sorted(CELLS))
def test_s1k_indexer_matches_served_path_bitwise(tokens):
    """S1-K rung 2a (TPU_MINIMAX_M3_S1_ATTN_INDEXER): the slot top-k inside
    the fused call; output, caches and scale pages bitwise vs the served
    two-op path (slot depth 6 on both)."""
    ctx, pad = CELLS[tokens]
    _run(ctx, str(pad), "served,indexer")


def test_s1k_indexer_fault_detected():
    """Negative control: S1-K picking from negated scores differs."""
    out = _run("6000,2600", "0", "served,indexer,fault")
    assert "fault detected" in out


def test_eligible():
    e = msa_dcp_s1.eligible
    assert e(8, 48, 48) and e(48, 48, 48) and e(32, 32, 32)
    assert not e(40, 32, 48)  # over the S1 cap
    assert not e(40, 48, 32)  # over the fused call's cap
    assert not e(8, 0, 48)  # off
    assert not e(12, 48, 48)  # not whole 8-row tiles
    assert not e(8, 48, 0)  # fused call off


@pytest.mark.parametrize(
    "tokens,oproj,indexer",
    [(8, "", False), (32, "", False), (48, "", False), (8, "split", False),
     (48, "split", False), (48, "bf16", False),
     (8, "", True), (16, "", True), (24, "", True), (32, "", True), (40, "", True), (48, "", True),
     (48, "bf16", True), (8, "", 4096), (48, "", 4096)],
)  # fmt: skip
def test_compiles_for_tpu7x(tokens, oproj, indexer, monkeypatch):
    """`indexer` 4096: S1-K with the served c16 table width (4096 pages per
    sequence: 4 MiB of in-kernel top-k scratch)."""
    """Mosaic and XLA lower the S1 program at the served shapes (TP 8: 8
    query heads per rank, top-16, 4-bit caches, a shared scale page) for a
    tpu7x DCP pair, within the 32 MiB VMEM limit."""
    import functools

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
    os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] = "rows+mt"
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    mesh = Mesh(np.array(topo.devices[:2]), ("dcp",))
    hl, d, topk, pages, seqs, pps = 8, 128, 16, 4096, 32, 1024
    if indexer == 4096:
        pages, seqs, pps = 32768, 16, 4096
    sh, rep = P("dcp"), P()

    def s(shape, dt, spec):
        return jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))

    bf = jnp.bfloat16
    args = (
        s((2 * tokens, 1, d), bf, sh),
        s((2 * tokens, 1, d), bf, sh),
        s((2 * tokens, 1, d), bf, sh),
        s((2 * tokens, d), bf, sh),
        s((2 * pages, 16, 4, 2 * d), jnp.uint8, sh),
        s((2 * pages, 17, 4, d), jnp.uint8, sh),
        s((2 * pages, 8, 128), jnp.float32, sh),
        s((seqs,), jnp.int32, rep),
        s((seqs * pps,), jnp.int32, rep),
        s((seqs + 1,), jnp.int32, rep),
        s((3,), jnp.int32, rep),
        s((2,), jnp.int32, sh),
        s((2 * hl, tokens, d), bf, sh),
        s((d, d), bf, rep),
    )
    tail = ()
    if oproj:  # rung 1: this rank's e4m3 o_proj block [Hl * D, 6144] and scale
        tail = (s((2 * hl * d, 6144), jnp.float8_e4m3fn, sh), s((2 * 6144,), jnp.float32, sh))
    body = functools.partial(
        msa_dcp_s1.write_attend_merge,
        axis="dcp",
        dcp=2,
        sm_scale=d**-0.5,
        topk=topk,
        init_blocks=1,
        local_blocks=1,
        scale_row0=6,
        oproj=oproj,
        indexer=bool(indexer),
    )
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(sh,) * 7 + (rep,) * 4 + (sh,) * 2 + (rep,) + (sh,) * len(tail),
            out_specs=(sh,) * 4,
            check_vma=False,
        ),
        donate_argnums=(4, 5, 6),
    )
    fn.lower(*args, *tail).compile()
