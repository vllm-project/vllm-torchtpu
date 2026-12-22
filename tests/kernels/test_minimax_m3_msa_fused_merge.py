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
"""The DCP decode attention with the head merge in the attention call
(TPU_MINIMAX_M3_MSA_DECODE_FUSED_MERGE, `msa_attention_lse._attention_call`
`fused`) gives the bits of the attention call followed by
`msa_dcp_merge_rh.merge`, in interpret mode over 8 CPU devices
(XLA_FLAGS=--xla_force_host_platform_device_count=8), with the served 4-bit
decode levers."""

import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_dcp_merge_rh,
    msa_fp4,
)

N, G, HG, D, TOPK, ROWS = 8, 4, 16, 128, 16, 8


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _table():
    devs = [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)]
    return msa_dcp_merge_rh.layout_table(devs)


def test_fused_table_needs_sibling_blocks():
    assert msa_dcp_merge_rh.fused_table(_table(), G) is not None
    devs = [
        _Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2)
        for i in (0, 2, 4, 6, 1, 3, 5, 7)
    ]
    assert msa_dcp_merge_rh.fused_table(msa_dcp_merge_rh.layout_table(devs), G) is None
    assert msa_dcp_merge_rh.fused_table(_table(), 2) is None


@pytest.fixture
def served(monkeypatch):
    """The served 4-bit DCP decode levers (base-c384 plan)."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    monkeypatch.setattr(msa_attention_lse, "_FUSED_HEAD_PAIR_MIN_TOKENS", 0)
    for k, v in (
        (msa_attention_lse.K1_ENV, "split16+w56"),
        (msa_attention_lse.K16_ENV, "1"),
        (msa_attention_lse.ONE_CALL_ENV, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_ENV, "1"),
        (msa_attention_lse.DECODE_OPT_ENV, "pair+rows"),
        (msa_attention_lse.DECODE_QK8_ENV, "16"),
        (msa_attention_lse.FUSED_MERGE_ENV, "32"),
    ):
        monkeypatch.setenv(k, v)
    return monkeypatch


def _inputs(reqs, pool, seed):
    """``reqs`` 8-row requests at 64 logical blocks each (8 pages a rank);
    each request's rows pick 15 blocks from a pool of ``pool`` (+ its local
    block). Every rank has its own cache pages; tables and selections are
    the group's."""
    rng = np.random.default_rng(seed)
    nb, per = 64, 8
    seqs = max(reqs, 8)
    pages = seqs * per
    tokens = reqs * ROWS
    kv = rng.integers(0, 256, (N, pages, 16, 4, G * 2 * D), dtype=np.uint8)
    sc = (0.02 + 0.06 * rng.random((N, pages, 2 * G, 128))).astype(np.float32)
    table = rng.permutation(pages).astype(np.int32).reshape(seqs, per)
    seq_lens = np.zeros(seqs, np.int32)
    seq_lens[:reqs] = nb * 128 - rng.integers(0, 100, reqs)
    cu = np.minimum(np.arange(seqs + 1), reqs).astype(np.int32) * ROWS
    sel = np.full((tokens, G, TOPK), -1, np.int32)
    for b in range(reqs):
        for h in range(G):
            cand = rng.choice(nb - 1, size=pool, replace=False)
            for r in range(ROWS):
                sel[b * ROWS + r, h, 0] = nb - 1
                sel[b * ROWS + r, h, 1:] = np.sort(
                    rng.choice(cand, TOPK - 1, replace=False)
                )[::-1]
    q = (rng.standard_normal((tokens, G * HG, D)) * 0.5).astype(np.float32)
    return (
        jnp.asarray(q, jnp.float8_e4m3fn),
        jnp.asarray(kv),
        jnp.asarray(sc),
        jnp.asarray(sel),
        jnp.asarray(seq_lens),
        jnp.asarray(table.reshape(-1)),
        jnp.asarray(cu),
    )


def _merge_ref(out, lse, tab):
    """`msa_dcp_merge_rh.merge` of every rank's partials (8 CPU devices)."""
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def body(o, lse, rank):
        y = msa_dcp_merge_rh.merge(
            o[0], lse[0], rank, tab, "x", wire="bf16", interpret=True
        )
        return y.reshape(1, o.shape[2], -1)

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 3, out_specs=P("x"), check_vma=False
        )
    )
    return np.asarray(f(out, lse, jnp.arange(N, dtype=jnp.int32)).astype(jnp.float32))


def _fused_stub(out, lse, tab, ftab):
    """`FusedMerge` driven by a stand-in attention that copies KV head
    ``_F_HEAD[i]``'s partials into the step's output blocks (two, reused
    every other step, as the pipeline's), with the call's grid and scratch
    (8 CPU devices, the TPU interpreter)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    H, T, _ = out.shape[1:]
    lse_cols = -(-T // 128) * 128
    local = HG // 2
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    hadamard = jnp.asarray(msa_fp4.hadamard(D).T, jnp.bfloat16)

    def kernel(mref, o_hbm, l_hbm, had_ref, y_ref, parts, lses, *scratch):
        *mscratch, sem = scratch
        merge = msa_dcp_merge_rh.FusedMerge(
            mref,
            had_ref,
            y_ref,
            mscratch,
            local=local,
            num_tokens=T,
            head_dim=D,
            axis="x",
            interpret=True,
        )
        b = pl.program_id(0)
        pl.when(b == 0)(merge.signal)
        rows = pl.ds(merge.field(msa_dcp_merge_rh._F_HEAD, b) * HG, HG)
        o_blk, l_blk = parts.at[b % 2], lses.at[b % 2]
        for src, dst in ((o_hbm.at[rows], o_blk), (l_hbm.at[rows], l_blk)):
            c = pltpu.make_async_copy(src, dst, sem)
            c.start()
            c.wait()
        for i in range(4):
            pl.when(b == i)(lambda i=i: merge.boundary(i, o_blk, l_blk))

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(4,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2
            + [pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec((T, local * D), lambda b, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, HG, T, D), jnp.bfloat16),
                pltpu.VMEM((2, HG, lse_cols), jnp.float32),
                *msa_dcp_merge_rh.fused_scratch(local, T, D, lse_cols),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=pltpu.InterpretParams(),
    )

    def body(o, lse, rank):
        mref = jnp.concatenate([rank, jnp.asarray(ftab.reshape(-1))])
        lp = jnp.pad(lse[0], ((0, 0), (0, lse_cols - T)))
        return call(mref, o[0], lp, hadamard).reshape(1, T, -1)

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 3, out_specs=P("x"), check_vma=False
        )
    )
    return np.asarray(f(out, lse, jnp.arange(N, dtype=jnp.int32)).astype(jnp.float32))


@pytest.mark.parametrize("num_tokens", [32, 128, 192])
def test_fused_merge_schedule_same_bits(num_tokens):
    """The hops between the grid steps, in each rank's head order, give
    `merge`'s bits (dead rows: -inf LSE and zero partials, as the attention
    writes them)."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    rng = np.random.default_rng(num_tokens)
    H = G * HG
    o = rng.standard_normal((N, H, num_tokens, D)).astype(np.float32)
    lse = rng.uniform(-30.0, 30.0, (N, H, num_tokens)).astype(np.float32)
    dead = rng.random((N, H, num_tokens)) < 0.2
    lse[dead], o[dead] = -np.inf, 0.0
    lse[:, :, 5], o[:, :, 5] = -np.inf, 0.0
    out, lse = jnp.asarray(o, jnp.bfloat16), jnp.asarray(lse)
    tab = _table()
    ref = _merge_ref(out, lse, tab)
    got = _fused_stub(out, lse, tab, msa_dcp_merge_rh.fused_table(tab, G))
    assert np.abs(ref).max() > 0
    # The chained merges keep each merge's arithmetic, but XLA:CPU may
    # contract a chain's multiply-adds where the stored intermediate stopped
    # it (TPU has no f32 FMA; the on-device check compares bits): at most a
    # bf16 ulp before the unrotation, on a few elements here.
    off = ref != got
    assert off.mean() < 1e-4, off.mean()
    np.testing.assert_allclose(got, ref, rtol=0, atol=2**-8 * np.abs(ref).max())


def test_fused_merge_schedule_fault_detected():
    """A rank attending its KV heads out of its order (its first two heads
    swapped in its fields) changes the output: the schedule test sees it."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    rng = np.random.default_rng(7)
    o = rng.standard_normal((N, G * HG, 32, D)).astype(np.float32)
    lse = rng.uniform(-30.0, 30.0, (N, G * HG, 32)).astype(np.float32)
    out, lse = jnp.asarray(o, jnp.bfloat16), jnp.asarray(lse)
    tab = _table()
    ftab = msa_dcp_merge_rh.fused_table(tab, G).copy()
    h = msa_dcp_merge_rh._F_HEAD
    ftab[0, h], ftab[0, h + 1] = ftab[0, h + 1], ftab[0, h]
    assert not np.array_equal(
        _merge_ref(out, lse, tab), _fused_stub(out, lse, tab, ftab)
    )


class _Probe:
    """Stands in for `FusedMerge` in a single-device call: boundary `step`
    writes the step's partials of its KV head's first 8 query heads to the
    output, so the test sees which head a step attended and its values."""

    step = 0

    def __init__(self, mref, had_ref, y_ref, scratch, **kw):
        self.y, self.D = y_ref, kw["head_dim"]
        row = 1 + mref[0] * msa_dcp_merge_rh.FUSED_FIELDS
        self.field = lambda f, i=0: mref[row + f + i]

    def signal(self):
        pass

    def boundary(self, i, o_ref, l_ref):
        if i == self.step:
            for h in range(HG // 2):
                self.y[:, h * self.D : (h + 1) * self.D] = o_ref[h]


@pytest.mark.parametrize(
    "reqs,pool,rank", [(4, 20, 0), (8, 30, 5), (12, 30, 6), (16, 40, 3)]
)
def test_fused_attention_heads(served, reqs, pool, rank):
    """Grid step i of the fused call attends KV head `_F_HEAD[i]` of the
    rank's order into slot i: the bits of the separate call's head (one
    device, the merge replaced by `_Probe`)."""
    q, kv, sc, sel, seq_lens, table, cu = _inputs(reqs, pool, seed=reqs + 1)
    tab = _table()
    ftab = msa_dcp_merge_rh.fused_table(tab, G)
    attend = dict(
        sm_scale=D**-0.5, rank=jnp.int32(0), dcp=N, scale_cache=sc[0], interpret=True
    )
    jax.clear_caches()
    out, _ = msa_dcp.msa_attend_selected_dcp(
        q, kv[0], sel, seq_lens, table, cu, **attend
    )
    served.setattr(msa_dcp_merge_rh, "FusedMerge", _Probe)
    mref = jnp.concatenate(
        [jnp.full((1,), rank, jnp.int32), jnp.asarray(ftab.reshape(-1))]
    )
    hadamard = jnp.zeros((D, D), jnp.bfloat16)
    for step in range(4):
        served.setattr(_Probe, "step", step)
        jax.clear_caches()
        y = msa_dcp.msa_attend_selected_dcp(
            q, kv[0], sel, seq_lens, table, cu, fused=(mref, hadamard, "x"), **attend
        )
        head = int(ftab[rank, msa_dcp_merge_rh._F_HEAD + step])
        want = out[head * HG : head * HG + HG // 2].transpose(1, 0, 2).reshape(y.shape)
        np.testing.assert_array_equal(np.asarray(want), np.asarray(y))
