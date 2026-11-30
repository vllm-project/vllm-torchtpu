# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""K3_JOIN_FUSED: the one-kernel state read and the one-op import write the
bytes of the layer-by-layer import, the ring import, the DP2 ring conversion
and the fresh draft vector they replace (Kimi-K3.1's packed layout, Pallas
interpret mode)."""

import functools
import os
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.megakernel.kimi_k3 import pools
from vllm_torchtpu.megakernel.kimi_k3.layout import LAYOUT, cache_layout

pytestmark = pytest.mark.cpu_test

# Kimi-K3.1: each pool's third KDA state lives in its partners' blocks.
HELD = [k for k in range(pools.KDA_LAYERS) if k % 3 != 2]
SEGMENTS = pools.kda_state_segments(
    LAYOUT.state_layers, [(LAYOUT.state_layers[k], k // 3) for k in HELD]
)


@pytest.fixture
def interpret(monkeypatch):
    monkeypatch.setattr(
        pl, "pallas_call", functools.partial(pl.pallas_call, interpret=True)
    )


# Bytes that are normal and finite in every view (fp8, bf16, f32): XLA:CPU may
# flush denormals and quiet NaNs where it moves them, so random bits compare flakily.
NORMAL_BYTES = np.array([b for b in range(256) if b & 0x78 and b & 0x7F != 0x7F])


def _pools(rng, dtype, blocks):
    layout = cache_layout(dtype)
    jdt = jnp.float8_e4m3fn if dtype == "fp8" else jnp.bfloat16
    rows, packing, lanes = layout.block_shape
    raw = NORMAL_BYTES[
        rng.integers(
            0,
            len(NORMAL_BYTES),
            (24, blocks, rows, packing, lanes * jnp.dtype(jdt).itemsize),
        )
    ]
    return [jnp.asarray(r.astype(np.uint8)).view(jdt) for r in raw]


def _bits(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


@pytest.mark.parametrize("dtype", ["fp8", "auto"])
@pytest.mark.parametrize("case", ["groups", "null", "mixed"])
def test_read_kda_states_matches_the_layer_reads(interpret, dtype, case):
    rng = np.random.default_rng(len(case))
    raws = _pools(rng, dtype, 5)
    ids = {
        "groups": [3 if k % 3 == 0 else 1 for k in HELD],
        "null": [0 if k % 3 == 0 else 4 for k in HELD],
        "mixed": rng.integers(0, 5, len(HELD)),
    }[case]
    ids = jnp.asarray(np.asarray(ids, np.int32))
    importer = pools.KdaImporter(None)
    importer.segments = SEGMENTS

    def fused(raws, ids):
        recurrent, taps = pools.read_kda_states(raws, SEGMENTS, ids)
        return taps, recurrent

    want = jax.jit(
        lambda raws, ids: importer._read_layers(raws, ids, jnp.bfloat16, jnp.float32)
    )(raws, ids)
    taps, recurrent = jax.jit(fused)(raws, ids)
    conv = jnp.pad(
        taps.reshape(len(SEGMENTS), -1)[:, : 3 * 3 * 3 * 128].reshape(-1, 3, 3, 3, 128),
        ((0, 0), (0, 0), (0, 0), (0, 1), (0, 0)),
    )
    np.testing.assert_array_equal(_bits(conv), _bits(want[0]))
    np.testing.assert_array_equal(
        _bits(recurrent.reshape(-1, 3, 128, 128)), _bits(want[1])
    )
    stored = np.asarray([ids[s[0].column] != 0 for s in SEGMENTS])
    assert np.count_nonzero(_bits(want[1])[stored]) > 0
    assert not _bits(want[1])[~stored].any()


# ------------------------------------------------------------ the whole import
MAX_NUM_SEQS = 1  # 3 slots: one per DP group and the null slot
BLOCKS = 3


def _scatter_rows(pool, vals, ids, *, tok0, ntok, split=1):
    """pool_adapters.scatter_region for the ring's write: the inverse of the
    interpret-mode gather (its TPU ref bitcast: jax's own discharge rule)."""
    from jax._src.state.utils import bitcast

    rows = vals.reshape(ids.shape[0], ntok, -1, pool.shape[-1])
    return pool.at[ids, tok0 : tok0 + ntok].set(bitcast(rows, pool.dtype))


def _join_on_32_ranks():
    """(32 CPU devices) import_join against import_state, import_ring, the DP2
    ring op and DsparkDraft._vector: requests of either DP group, a cold one."""
    import torch
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels import pool_adapters
    from vllm_torchtpu.megakernel import bridge
    from vllm_torchtpu.megakernel.kimi_k3 import draft as draft_module
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark, dspark_dp2

    pl.pallas_call = functools.partial(pl.pallas_call, interpret=True)
    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    real_to = torch.Tensor.to
    torch.Tensor.to = lambda t, *a, **k: (
        t if a and a[0] == "tpu" else real_to(t, *a, **k)
    )

    def as_jax(t):
        if not isinstance(t, torch.Tensor):
            return t
        return jnp.asarray(t.numpy())

    def register_op(name, mesh, body, in_specs, out_specs, **_):
        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
            )
        )
        return lambda *args: fn(*map(as_jax, args))

    bridge.register_op = register_op
    rng = np.random.default_rng(7)
    raws = [
        jnp.concatenate(r)
        for r in zip(*[_pools(rng, "fp8", BLOCKS) for _ in range(32)], strict=True)
    ]
    rows = pools.index_cache_rows(512, "fp8")
    index = jnp.asarray(
        rng.integers(0, 256, (32 * BLOCKS, pools.MLA_LAYERS, rows, 128)).astype(
            np.uint8
        )
    )
    c = dspark.DraftConfig(
        aux_layers=(76, 80, 84, 88, 92), mask_token=163839, markov_rank=512
    )
    column_groups = [1 + k % 3 for k in HELD]

    def importer(fused):
        imp = pools.KdaImporter(mesh, None, 2, 2 * MAX_NUM_SEQS + 1, fused=fused)
        imp.raw_pools, imp.index = list(raws), index
        imp.kda_raw, imp.mla_raw = [k // 3 for k in HELD], list(range(24))
        imp.segments = SEGMENTS
        imp.ring_sites = pools.pool_ring_sites(
            imp.kda_raw, SEGMENTS, column_groups, imp.mla_raw, index, c
        )
        return imp

    base, fused = importer(False), importer(True)
    # The prefill's ring for 1000 tokens (from 600) at blocks (1, 2): rank r
    # holds half r % 2 of KV head r // 2's.
    length, blocks = 1000, np.array([1 if k % 3 == 0 else 2 for k in HELD], np.int32)
    rings = rng.standard_normal((16, 1, c.layers, c.window, 2 * c.head_dim))

    def write(raws, index, ring):
        parity = jax.lax.axis_index("tp") % 2
        packed = dspark.pack_ring(ring, jnp.asarray([[length, 600]]), parity)
        ids = jnp.asarray(blocks)
        return pools.write_ring(
            list(raws),
            index,
            base.ring_sites,
            packed.reshape(1, -1, dspark.RING_ROW_LANES),
            lambda column: ids[column : column + 1],
        )

    ring_in = jnp.asarray(
        np.repeat(rings, 2, axis=0).reshape(32, *rings.shape[2:]), jnp.bfloat16
    )
    pool_adapters.scatter_region = _scatter_rows  # (interpret mode cannot alias it)
    raws_out, index = jax.jit(
        jax.shard_map(
            write,
            mesh=mesh,
            in_specs=([P("tp")] * 24, P("tp"), P("tp")),
            out_specs=([P("tp")] * 24, P("tp")),
            check_vma=False,
        )
    )(raws, index, ring_in)
    for imp in (base, fused):
        imp.raw_pools, imp.index = list(raws_out), index
    ring_op = register_op(
        "ring", mesh, lambda a: (dspark_dp2.ring_to_dp2(a),), (P("tp"),), (P("tp"),)
    )
    vector = draft_module.DsparkDraft._vector(
        types.SimpleNamespace(dspark=dspark), torch.zeros(1, dtype=torch.int32)
    )

    slots = pools.group_slots(2 * MAX_NUM_SEQS + 1, 2) * 2
    state = (
        jnp.zeros((32, slots, pools.KDA_LAYERS, 3, 3, 4, 128), jnp.bfloat16),
        jnp.zeros((32, slots, pools.KDA_LAYERS, 3, 128, 128), jnp.float32),
    )
    want, got = list(state), list(state)
    del state
    # group 1's slot 2 at the ring's blocks (400 positions), group 0's slot 1 at
    # the blocks swapped, then a cold request (no state block, no ring) there
    for slot, kda, ring_positions in (
        (2, blocks, 400),
        (1, 3 - blocks, None),
        (1, 0 * blocks, 0),
    ):
        want = list(base.import_state(*want, torch.from_numpy(kda), slot))
        cache, positions = base.import_ring(c, torch.from_numpy(kda), length)
        (cache,) = ring_op(cache)
        *got, f_cache, f_positions, f_vector = fused.import_join(
            *got, c, kda, slot, length, (dspark.ROWS, dspark.OUT_BONUS), True
        )
        for name, w, g in (
            ("conv", want[0], got[0]),
            ("recurrent", want[1], got[1]),
            ("cache", cache, f_cache),
            ("positions", positions, f_positions),
            ("vector", vector.numpy(), f_vector),
        ):
            assert np.array_equal(_bits(w), _bits(g)), f"slot {slot}: {name} differs"
        held = int((np.asarray(positions) >= 0).sum())
        assert ring_positions in (None, held), (slot, held)
    assert np.count_nonzero(_bits(want[1])[:, 1:]) > 0  # requests' slots written
    print("join-fused: 3 imports bit-identical")


@pytest.mark.slow
def test_join_matches_the_ops_it_replaces(request):
    """``_join_on_32_ranks`` in a subprocess (the host device count is
    process-wide). Several minutes: it runs when ``-m`` selects ``slow``."""
    if "slow" not in (request.config.option.markexpr or ""):
        pytest.skip(
            "a 32-rank interpret run of several minutes: select it with -m slow"
        )
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3.test_join_fused import _join_on_32_ranks; "
        "_join_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


# ------------------------------------------------------------ the decoder
class _Importer:
    def __init__(self):
        self.calls = []

    def import_join(self, conv, recurrent, c, kda, slot, length, lanes, dp2):
        self.calls.append(("join", tuple(kda), slot, length, lanes, dp2))
        return "conv'", "recurrent'", "cache", "positions", "vector"

    def import_state(self, conv, recurrent, kda, slot):
        self.calls.append(("state", tuple(kda.tolist()), slot))
        return "conv'", "recurrent'"

    def import_ring(self, c, kda, length):
        self.calls.append(("ring", tuple(kda.tolist()), length))
        return "cache", "positions"


def _decoder(monkeypatch, groups, join):
    """A decoder over the fake importer, DSpark draft rings, and the from_ring
    calls it makes."""
    import torch

    from vllm_torchtpu.megakernel.kimi_k3 import decode

    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor, "to", lambda t, *a, **k: t if a == ("tpu",) else to(t, *a, **k)
    )
    rings = []
    draft = types.SimpleNamespace(
        config="config",
        dspark=types.SimpleNamespace(ROWS=8, OUT_BONUS=17),
        dp2=object() if groups > 1 else None,
        from_ring=lambda *a, **k: rings.append((a, k)) or "state",
        new_state=lambda anchor: "cold",
    )
    dec = object.__new__(decode.KimiDecoder)
    dec.groups, dec._num_blocks, dec.rank, dec._saw_request = groups, 100, 1, True
    dec._kda_groups = [(1 + k % 3, 512) for k in HELD]
    dec._group, dec._offered, dec._drafts = {"r": 1}, {}, {}
    dec._importer, dec.ops, dec.draft, dec._zero = (
        _Importer(),
        types.SimpleNamespace(slots=["conv", "recurrent"]),
        draft,
        "zero",
    )
    dec._ring, dec._ring_reports, dec._join = True, 0, join
    return dec, rings


@pytest.mark.parametrize("fused", [False, True])
def test_decoder_takes_a_join_through_one_op(monkeypatch, fused):
    """A join under DP2: one import_join call whose ring keeps the request's
    group layout and vector, else the three calls of before."""
    from vllm_torchtpu.megakernel.program import RequestInput

    dec, rings = _decoder(monkeypatch, groups=2, join=fused)
    tables = tuple(np.array([0, 7, 9], np.int32) + g for g in range(3))
    request = RequestInput("r", 600, 1, np.zeros(601, np.int32), 600, 600, tables)
    dec._admit(request, 3)
    kda = tuple(8 + k % 3 for k in HELD)  # block 1 of each group's table
    assert dec.ops.slots == ["conv'", "recurrent'"]
    assert dec._take_state("r") == "state"
    if fused:
        assert dec._importer.calls == [("join", kda, 3, 600, (8, 17), True)]
        assert rings == [
            (("cache", "positions", "zero"), {"vector": "vector", "layout": 1})
        ]
    else:
        assert dec._importer.calls == [("state", kda, 3), ("ring", kda, 600)]
        assert rings == [(("cache", "positions", "zero"), {})]


def test_a_cold_join_on_one_group_takes_the_warmed_op(monkeypatch):
    """Without attention DP a cold request still imports through import_join,
    the one import op the warmup compiles, and keeps its cold ring."""
    from vllm_torchtpu.megakernel.program import RequestInput

    dec, rings = _decoder(monkeypatch, groups=1, join=True)
    tables = tuple(np.array([0, 7, 9], np.int32) + g for g in range(3))
    request = RequestInput("r", 0, 600, np.zeros(600, np.int32), 600, 600, tables)
    dec._admit(request, 3)
    cold = (0,) * len(HELD)
    assert dec._importer.calls == [("join", cold, 3, 0, (8, 17), False)]
    assert dec.ops.slots == ["conv'", "recurrent'"]
    assert dec._take_state("r") == "cold"
    assert rings == []
