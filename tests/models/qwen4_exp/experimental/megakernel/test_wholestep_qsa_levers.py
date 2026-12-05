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
"""Whole-step QSA / indexer levers of the served c32 decode (default off).

Flag off must build exactly the current block; flag on must route, size and refuse
as specified. Kernel numerics are covered by the interpret-mode identity tests.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import logging
import sys
import types

try:
    import vllm.envs  # noqa: F401
except ImportError:  # CPU venv without vLLM: the modules the runtime imports
    _vllm = types.ModuleType("vllm")
    _venvs = types.ModuleType("vllm.envs")
    _venvs.VLLM_KV_CACHE_LAYOUT = "NHD"  # type: ignore[attr-defined]
    _vlogger = types.ModuleType("vllm.logger")

    def _init_logger(name):
        log = logging.getLogger(name)
        log.warning_once = log.info_once = log.debug_once = log.warning
        return log

    _vlogger.init_logger = _init_logger  # type: ignore[attr-defined]
    _vlogger._print_warning_once = functools.lru_cache(lambda *a, **k: None)  # type: ignore[attr-defined]
    _v1 = types.ModuleType("vllm.v1")
    _kvi = types.ModuleType("vllm.v1.kv_cache_interface")
    for _cls in (
        "AttentionSpec",
        "FullAttentionSpec",
        "KVCacheSpec",
        "MambaSpec",
        "MLAAttentionSpec",
    ):
        setattr(_kvi, _cls, object)
    _vllm.envs, _vllm.logger, _vllm.v1 = _venvs, _vlogger, _v1  # type: ignore[attr-defined]
    _v1.kv_cache_interface = _kvi  # type: ignore[attr-defined]
    sys.modules.update(
        {
            "vllm": _vllm,
            "vllm.envs": _venvs,
            "vllm.logger": _vlogger,
            "vllm.v1": _v1,
            "vllm.v1.kv_cache_interface": _kvi,
        }
    )

import pytest

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_twin as twin,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_idx import (  # noqa: E501
    QSAFullStepGroupIdxQxBlock,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (
    wholestep_spec,
)

_TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)
G4 = dataclasses.replace(qwen38.TINY, NH=24, NKV=1)  # 3 q heads per rank at R = 8

# The served c32 indexed options (DCP 4, D08 S1, L1-IDX, L1-QX, L1-SELLOOP).
SERVED = dict(
    max_groups=1024,
    pages_per_seq=64,
    carrier="bf16",
    chunk_pages=8,
    n_layers=1,
    hbm_tables=True,
    per_request_scores=True,
    bounded_chunks=True,
    shard_index=True,
    union_attn=True,
    loop_requests=True,
    dcp=4,
    union_bounded=True,
    union_lean=True,
    slot_batch=True,
    radix_bits=2,
    union_qsplit=1,
    table_prefetch=True,
    qx_early=True,
    select_owned=1,
)


def _qsa_block(indexed: dict, R: int = 8):
    spec = wholestep_spec(
        G4, R, L=4, first="qsa", qsa=dict(budget=64), step=True, indexed=indexed
    )
    return spec.layer_type.slots[0].branches[0].inner


def _wholestep_call(monkeypatch: pytest.MonkeyPatch):
    """`qwen38_wholestep_call`, with `pool_layout` stubbed where vLLM is absent."""
    name = "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
    if name not in sys.modules:
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.main_kv_dcp = lambda: 1  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, name, stub)
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep_call as wsc,
    )

    return wsc


# ----------------------------------------------------------------- HXIDX twin


def test_idx_twin_env_registered_hashed_and_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_MK_IDX_TWIN", raising=False)
    assert envs.VLLM_TPU_MK_IDX_TWIN == "0"
    assert "VLLM_TPU_MK_IDX_TWIN" in envs.compile_key_factors()["mk_env"]
    monkeypatch.setenv("VLLM_TPU_MK_IDX_TWIN", "2")
    with pytest.raises(ValueError):
        envs.VLLM_TPU_MK_IDX_TWIN  # noqa: B018


def test_idx_twin_indexed_option(monkeypatch):
    wsc = _wholestep_call(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_IDX_TWIN", "0")
    assert "twin_split" not in wsc.indexed_options()
    monkeypatch.setattr(envs, "VLLM_TPU_MK_IDX_TWIN", "1")
    assert wsc.indexed_options()["twin_split"] == 1


def test_idx_twin_off_builds_the_served_block():
    blk = _qsa_block(SERVED)
    assert type(blk) is QSAFullStepGroupIdxQxBlock
    assert twin.twin_step_block(SERVED, None) is None


def test_idx_twin_routes_and_engages_select_owned(caplog):
    blk = _qsa_block(dict(SERVED, twin_split=1))
    assert type(blk) is twin.QSAFullStepGroupTwinQxBlock
    assert blk.select_owned == 1 and blk.qx_early and blk.twin_split == 1
    noqx = {k: v for k, v in SERVED.items() if k != "qx_early"}
    assert type(_qsa_block(dict(noqx, twin_split=1))) is twin.QSAFullStepGroupTwinBlock


@pytest.mark.parametrize(
    ("drop", "set_", "why"),
    [
        ("select_owned", {}, "VLLM_TPU_MK_SELECT_OWNED"),
        (None, {"dcp": 2}, "main-KV DCP 4"),
        (None, {"union_qsplit": 2}, "VLLM_TPU_MK_UNION_QSPLIT=1"),
        ("union_lean", {}, "VLLM_TPU_MK_UNION_LEAN"),
        (None, {"compressed_dcp": True}, "no compressed-key DCP"),
    ],
)
def test_idx_twin_refusals(drop, set_, why):
    opts = {k: v for k, v in SERVED.items() if k != drop}
    opts.update(set_, twin_split=1)
    with pytest.raises(ValueError, match=why):
        twin.twin_step_block(opts, None)


@pytest.mark.parametrize(
    ("R", "B", "on"),
    [(8, 16, True), (8, 8, True), (8, 32, False), (4, 16, False)],
)
def test_idx_twin_on_at_most_half_the_ranks(R, B, on):
    blk = twin.twin_step_block(dict(SERVED, twin_split=1), dict(budget=64))
    ex = ExecSpec(R=R, B=B, T=4, ctx=128, interpret=True, tiles=_TILES)
    assert blk._twin_on(ex) is on
    assert blk._runs(ex) == (R // 2 if on else R)
    names = {s.name for s in blk.scratch(G4.inner(R, 4), ex, None)}
    assert ("qtw_recv" in names) is on


# ----------------------------------------------------------------- HXSCAN


def _scores(seed: int, n: int, S: int, nv: list[int], ties: bool):
    import jax.numpy as jnp
    import numpy as np

    rng = np.random.default_rng(seed)
    hi = 7 if ties else 1 << 30  # tie-heavy: few distinct score bit patterns
    bits = rng.integers(0, hi, size=(n, S, 128)).astype(np.int32)
    ids = np.arange(S * 128, dtype=np.int32).reshape(1, S, 128)
    nvv = np.asarray(nv, np.int32).reshape(n, 1, 1)
    bits = np.where(ids < nvv, bits, -1)
    return jnp.asarray(bits), jnp.asarray(np.broadcast_to(ids, bits.shape)), nvv


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize(
    "nv",
    [[5, 70, 64, 1], [8000, 8192, 1500, 300], [64, 65, 2000, 8191]],
)
def test_scan_bound_thresholds_identical(nv, ties):
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        qsa_full_idx as qi,
    )

    K, S = 64, 64  # G = 8192 groups: 8 classes of 8 sublane rows
    G = S * 128
    bits, ids, nvv = _scores(len(nv) + int(ties), len(nv), S, nv, ties)
    nvv = jnp.asarray(nvv)
    want = qi.thresholds_radix2(bits, ids, nvv, K, G)
    for got in (
        qi.thresholds_radix2_rolled(bits, ids, nvv, K, G),
        qi.thresholds_radix2_bounded(bits, ids, nvv, K, G),
    ):
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert qi.scan_rows(S) == 8 and qi.SCAN_TRACES[(len(nv), S, 8)] >= 1


def test_scan_bound_option_and_refusals(monkeypatch):
    wsc = _wholestep_call(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_INDEXER_FAST_THR", False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_SCAN_BOUND", "0")
    assert wsc.scan_bound_on({"radix_bits": 2}) is False
    monkeypatch.setattr(envs, "VLLM_TPU_MK_SCAN_BOUND", "1")
    assert wsc.scan_bound_on({"radix_bits": 2}) is True
    assert wsc._scan_options({"radix_bits": 2}) == {"scan_bound": 1}
    with pytest.raises(ValueError, match="VLLM_TPU_MK_SELECT_RADIX=2"):
        wsc.scan_bound_on({})
    monkeypatch.setattr(envs, "VLLM_TPU_MK_INDEXER_FAST_THR", True)
    with pytest.raises(ValueError, match="VLLM_TPU_MK_INDEXER_FAST_THR"):
        wsc.scan_bound_on({"radix_bits": 2})
    assert "VLLM_TPU_MK_SCAN_BOUND" in envs.compile_key_factors()["mk_env"]


def test_scan_bound_routes_to_the_bounded_thresholds(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        qsa_full_idx as qi,
    )

    off = _qsa_block(SERVED)
    assert off.scan_bound == 0
    blk = _qsa_block(dict(SERVED, scan_bound=1))
    assert type(blk) is QSAFullStepGroupIdxQxBlock and blk.scan_bound == 1
    calls = []
    monkeypatch.setattr(
        qi, "thresholds_radix2_bounded", lambda *a: calls.append(a) or (0, 0)
    )
    blk._idx_thresholds(None, None, None, 64, 1024)
    assert len(calls) == 1
    with pytest.raises(AssertionError, match="radix-2"):
        _qsa_block(dict(SERVED, scan_bound=1, radix_bits=1))


# ----------------------------------------------------------------- UAISSUE / UAUNPACK

UA_T, UA_NH, UA_PT, UA_NP, UA_K = (
    4,
    4,
    512,
    12,
    64,
)  # rows, heads, page tokens, pages, K
UA_PER_PAGE = UA_PT // 4
UA_MAX_GROUPS = 4096
UA_PPS = UA_MAX_GROUPS * 4 // 128
UA_KU = UA_T * UA_K
UA_SENTINEL = 0x5A  # ring bytes before the walk (a finite FP8 value)


def _ua_owned(rng, D: int, rk: int, n: int, lo: int = 0, hi: int = UA_MAX_GROUPS):
    import numpy as np

    pool = np.arange(lo, hi, dtype=np.int64)
    pool = pool[((pool // UA_PER_PAGE) % D) == rk]
    return np.sort(rng.choice(pool, n, replace=False)).astype(np.int32)


def _ua_requests(nreq: int, D: int, rk: int, seed: int, edges: tuple = ()):
    """Per request: this rank's owned union ids (ascending) with T-bit row codes.
    Edges: 'one' (last tile 1 live slot), 'full' (full last tile), 'idle' (empty),
    'top' (an id in the slab's last column)."""
    import jax.numpy as jnp
    import numpy as np

    rng = np.random.default_rng(seed)
    reqs = []
    for q in range(nreq):
        kind = edges[q] if q < len(edges) else ""
        if kind == "idle":
            ids = np.zeros(0, np.int32)
        elif kind in ("one", "full"):
            ids = _ua_owned(rng, D, rk, 64 * 2 + (kind == "one"))
        elif kind == "top":
            top = UA_MAX_GROUPS - UA_PER_PAGE * D + rk * UA_PER_PAGE + UA_PER_PAGE - 1
            ids = np.unique(np.append(_ua_owned(rng, D, rk, 90), top)).astype(np.int32)
        else:
            ids = _ua_owned(rng, D, rk, int(rng.integers(1, UA_KU)))
        reqs.append((ids, rng.integers(1, 1 << UA_T, len(ids)).astype(np.int32)))
    n = np.array([len(i) for i, _ in reqs], np.int32)
    uid = np.zeros((nreq, 1, UA_KU), np.int32)
    ucd = np.zeros((nreq, 1, UA_KU), np.int32)
    for q, (i, c) in enumerate(reqs):
        uid[q, 0, : len(i)], ucd[q, 0, : len(c)] = i, c
    mtab = rng.integers(0, UA_NP, (1, nreq, UA_PPS)).astype(np.int32)
    pool = (rng.standard_normal((UA_NP, UA_PT, 1, 4, 256)) * 2.0).astype(np.float32)
    q_ = (rng.standard_normal((nreq, UA_T, UA_NH, 256)) * 0.2).astype(np.float32)
    g_ = rng.standard_normal((nreq, UA_T, UA_NH, 256)).astype(np.float32)
    return dict(
        n=n,
        uid=uid,
        ucd=ucd,
        mtab=mtab,
        pool=jnp.asarray(pool, jnp.float8_e4m3fn),
        q=q_,
        g=g_,
    )


def _ua_walk(d: dict, arm: str, D: int, *, unpack: bool = False, fill: bool = False):
    """One rank's union attention over every request (`ua.attend_request` in a
    request loop): arm 'base' = table lookup per copy, 'a' = UAISSUE level 1 (slab +
    physical ids), 'ab' = level 2. Returns (attn, lse, ring bytes)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        union_attn as ua,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        union_issue as ui,
    )

    F8, F32, I32, slots = jnp.float8_e4m3fn, jnp.float32, jnp.int32, 3
    nreq, T, KU = d["n"].shape[0], UA_T, UA_KU
    W = ui.slab_width(UA_PPS, D)
    cols = ui.slab_cols(UA_MAX_GROUPS, UA_PER_PAGE, D, UA_PPS)

    def kernel(n_ref, mtab, pool, uid, ucd, qv, gv, o_ref, l_ref, r_ref, *scr):
        ring, sems, row, tabw, slab, pv, msem = scr
        if fill:
            ring[...] = jax.lax.bitcast_convert_type(
                jnp.full(ring.shape, UA_SENTINEL, jnp.uint8), F8
            )
        if arm == "base":
            cp = pltpu.make_async_copy(mtab.at[0], tabw, msem.at[0])
            cp.start()
            cp.wait()
        else:
            cp = ui.slab_copy(mtab, 0, cols, slab, msem.at[0])
            cp.start()
            cp.wait()
            ui.prep(
                nreq=nreq,
                union_ids=lambda q: uid.at[q],
                n_union=lambda q: n_ref[q],
                slab=slab,
                cols=cols,
                per_page=UA_PER_PAGE,
                dcp=D,
                pv=pv,
            )

        def req(q, carry):
            n_u = n_ref[q]
            src = uid.at[q] if arm == "base" else pv.at[pl.ds(q, 1)]
            cp = pltpu.make_async_copy(
                src, row.at[pl.ds(0, 1), pl.ds(0, KU)], msem.at[1]
            )
            cp.start()
            cp.wait()
            row[0, KU] = jnp.int32(0)
            ok = [jnp.zeros((1, 8), jnp.bool_) for _ in range(T)]
            res = ua.attend_request(
                T=T,
                nh=UA_NH,
                pool=pool,
                ring=ring,
                sems=sems,
                ids=row,
                codes=ucd.at[q],
                n_union=n_u,
                table=tabw,
                table_row=q,
                qs=[qv[q, t] for t in range(T)],
                gates=[gv[q, t] for t in range(T)],
                has=[n_u > 0 for _ in range(T)],
                off=0,
                scale_k=0.375,
                scale_v=2.5,
                sm_scale=256**-0.5,
                interpret=True,
                recent=(
                    jnp.zeros((8, 256), F32),
                    jnp.zeros((8, 256), F32),
                    ok,
                    jnp.zeros((8, 1), jnp.bool_),
                ),
                phys=arm != "base",
                dcp=D,
                fast=arm == "ab",
                unpack=unpack,
            )
            for t in range(T):
                if D > 1:
                    att, lse = res[t]
                    o_ref[q, t] = att
                    l_ref[q, t] = jnp.broadcast_to(lse, (UA_NH, 128))
                else:
                    o_ref[q, t] = res[t]
            return carry

        jax.lax.fori_loop(0, nreq, req, 0)
        r_ref[...] = ring[...]

    smem, vmem = pltpu.SMEM, pltpu.VMEM
    f = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((nreq, T, UA_NH, 256), F32),
            jax.ShapeDtypeStruct((nreq, T, UA_NH, 128), F32),
            jax.ShapeDtypeStruct((slots, ua.TILE, 1, 4, 256), F8),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=smem),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ]
        + [pl.BlockSpec(memory_space=vmem)] * 4,
        out_specs=tuple(pl.BlockSpec(memory_space=vmem) for _ in range(3)),
        scratch_shapes=[
            vmem((slots, ua.TILE, 1, 4, 256), F8),
            pltpu.SemaphoreType.DMA((slots,)),
            smem((1, KU + 128), I32),
            smem((nreq, UA_PPS), I32),
            vmem((nreq, W), I32),
            vmem((nreq, KU), I32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        interpret=pltpu.InterpretParams(),
    )
    o, lse, ring = f(
        jnp.asarray(d["n"]),
        jnp.asarray(d["mtab"]),
        d["pool"],
        jnp.asarray(d["uid"]),
        jnp.asarray(d["ucd"]),
        jnp.asarray(d["q"]),
        jnp.asarray(d["g"]),
    )
    ring_u8 = jax.lax.bitcast_convert_type(ring, jnp.uint8)
    return np.asarray(o), np.asarray(lse), np.asarray(ring_u8)


def _ua_same(run, base, tag: str) -> None:
    import numpy as np

    assert np.isfinite(base[0]).all() and np.isfinite(run[0]).all(), tag
    np.testing.assert_array_equal(run[0], base[0], err_msg=f"{tag}: attention")
    np.testing.assert_array_equal(run[1], base[1], err_msg=f"{tag}: lse")


@pytest.mark.parametrize(
    ("D", "rk", "edges"),
    [(4, 1, ("one", "full", "top", "idle")), (2, 1, ("top",)), (1, 0, ("one",))],
)
def test_uaissue_unpack_walk_bit_identical(D, rk, edges):
    d = _ua_requests(4, D, rk, seed=10 + D, edges=edges)
    base = _ua_walk(d, "base", D)
    for arm, unpack in (("a", False), ("ab", False), ("base", True), ("ab", True)):
        _ua_same(_ua_walk(d, arm, D, unpack=unpack), base, f"D{D} {arm} {unpack}")


def test_uaissue_last_tile_moves_no_padded_rows():
    import numpy as np

    d = _ua_requests(1, 4, 1, seed=7, edges=("one",))
    assert int(d["n"][0]) == 64 * 2 + 1
    got = {arm: _ua_walk(d, arm, 4, fill=True) for arm in ("base", "ab")}
    pad = got["ab"][2][2, 4:]  # tile 2 -> ring slot 2: 1 live micro page of 4 rows
    assert (pad == UA_SENTINEL).all(), "level 2 wrote a padded ring row"
    assert (got["base"][2][2, 4:] != UA_SENTINEL).any(axis=(1, 2, 3)).all()
    np.testing.assert_array_equal(got["ab"][0], got["base"][0])


def test_unpack_reader_bytes_identical():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.core.modules.qsa_attn import block as qblock
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        union_unpack as uu,
    )

    TILE = uu.TILE
    rng = np.random.default_rng(0)
    codes = np.broadcast_to(np.arange(256, dtype=np.uint8), (TILE, 256))
    ring = np.zeros((2, TILE, 1, 4, 256), np.uint8)
    for s in range(2):  # every code (NaN included) in both lane halves of K and V
        ring[s, :, 0, 0] = rng.permuted(codes, axis=1)
        ring[s, :, 0, 1] = rng.permuted(codes, axis=1)
        ring[s, :, 0, 2] = ring[s, :, 0, 0] ^ 0x55
        ring[s, :, 0, 3] = ring[s, :, 0, 1] ^ 0xAA
    readers = ((uu.unpack_kv, 0), (qblock._unpack_kv, 0))

    def kernel(s_ref, r, *outs):
        slot = r.at[s_ref[0]]
        for i, (fn, off) in enumerate(readers):
            k, v = fn(slot, off, True)
            outs[2 * i][...] = jax.lax.bitcast_convert_type(k, jnp.uint8)
            outs[2 * i + 1][...] = jax.lax.bitcast_convert_type(v, jnp.uint8)

    S = jax.ShapeDtypeStruct((TILE, 256), jnp.uint8)
    f = pl.pallas_call(
        kernel,
        out_shape=(S,) * 4,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=tuple(pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(4)),
        interpret=pltpu.InterpretParams(),
    )
    r8 = jax.lax.bitcast_convert_type(jnp.asarray(ring), jnp.float8_e4m3fn)
    for s in range(2):
        k1, v1, k0, v0 = (np.asarray(x) for x in f(jnp.asarray([s], jnp.int32), r8))
        np.testing.assert_array_equal(k0, ring[s, :, 0, 0])
        np.testing.assert_array_equal(v0, ring[s, :, 0, 1])
        np.testing.assert_array_equal(k1, k0)
        np.testing.assert_array_equal(v1, v0)
    uu.check_offset(0)
    for bad in (1, True, 0.0):
        with pytest.raises(AssertionError):
            uu.check_offset(bad)


def test_uaissue_slab_bounds():
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        union_issue as ui,
    )

    assert ui.slab_cols(65536, 128, 4, 2048) == 128 and ui.slab_width(2048, 4) == 512
    assert ui.slab_cols(65536, 128, 1, 2048) == 512
    for mg, pp, dcp, pps in ((65536, 128, 4, 2048), (32768, 32, 2, 1024)):
        cols, shift = (
            ui.slab_cols(mg, pp, dcp, pps),
            pp.bit_length() + dcp.bit_length() - 2,
        )
        assert ((mg - 1) >> shift) < cols <= min(pps, ui.slab_width(pps, dcp))
    with pytest.raises(AssertionError):  # a table narrower than max_groups needs
        ui.slab_cols(4096, 4, 4, 128)


def test_uaissue_unpack_block_selection_and_scratch():
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        qsa_full_lean as ql,
    )

    base = {
        k: v
        for k, v in SERVED.items()
        if k not in ("union_bounded", "union_lean", "slot_batch", "radix_bits")
        and k not in ("union_qsplit", "table_prefetch", "qx_early", "select_owned")
    }
    qsa = dict(budget=64)
    assert ql.lean_step_block(base, qsa) is None
    blk = ql.lean_step_block(dict(base, union_issue=2), qsa)
    assert type(blk) is ql.QSAFullStepGroupLeanBlock and blk.union_issue == 2
    blk = ql.lean_step_block(dict(base, union_unpack=True), qsa)
    assert blk.union_unpack and not blk.union_issue
    for bad in (dict(base, union_issue=3), dict(base, union_issue=1, union_phys=True)):
        with pytest.raises(AssertionError):
            ql.lean_step_block(bad, qsa)
    ex = ExecSpec(R=8, B=64, T=4, ctx=128, interpret=True, tiles=_TILES)
    blk = ql.lean_step_block(dict(base, union_issue=1), qsa)
    names = {s.name: s for s in blk.scratch(G4.inner(8, 4), ex, None)}
    assert (
        names["qx_slab"].spec.shape == (16, 64) and names["qx_pv"].spec.shape[0] == 16
    )
    served = _qsa_block(SERVED)
    assert not served.union_issue and not served.union_unpack
    full = _qsa_block(dict(SERVED, union_issue=2, union_unpack=True))
    assert full.union_issue == 2 and full.union_unpack


def test_uaissue_unpack_options_and_refusals(monkeypatch):
    wsc = _wholestep_call(monkeypatch)
    monkeypatch.setattr(wsc, "UNION_ATTN", True)
    monkeypatch.setattr(wsc, "UNION_PHYS", False)
    for e in ("VLLM_TPU_MK_UNION_BOUNDED", "VLLM_TPU_MK_UNION_LEAN"):
        monkeypatch.setattr(envs, e, False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_SLOT_BATCH", False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_UNION_ISSUE", "0")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_UNION_UNPACK", False)
    assert wsc._d08s1_options() == {}
    monkeypatch.setattr(envs, "VLLM_TPU_MK_UNION_ISSUE", "2")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_UNION_UNPACK", True)
    assert wsc._d08s1_options() == {"union_issue": 2, "union_unpack": True}
    monkeypatch.setattr(envs, "VLLM_TPU_MK_SLOT_BATCH", True)
    assert wsc._d08s1_options()["slot_batch"] is True
    assert wsc._uaunpack_slots([(-1, 0), (0, 1)]) == [(-1, 0), (0, 1)]
    with pytest.raises(ValueError, match="head pair 0"):
        wsc._uaunpack_slots([(0, 0), (1, 1)])
    monkeypatch.setattr(wsc, "UNION_PHYS", True)
    with pytest.raises(ValueError, match="wholephys off"):
        wsc.uaissue_level()
    monkeypatch.setattr(wsc, "UNION_ATTN", False)
    with pytest.raises(ValueError, match="wholeunion=1"):
        wsc.uaunpack_on()
    factors = envs.compile_key_factors()["mk_env"]
    assert (
        "VLLM_TPU_MK_UNION_ISSUE" in factors and "VLLM_TPU_MK_UNION_UNPACK" in factors
    )
