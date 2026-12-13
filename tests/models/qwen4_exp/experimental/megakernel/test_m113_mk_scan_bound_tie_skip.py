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
"""m113: Default-OFF VLLM_TPU_MK_SCAN_BOUND="2" (HXSCAN tie_skip=True) pure-CPU gate.

Verifies:
1. AUDIT #321 default-OFF gating (`VLLM_TPU_MK_SCAN_BOUND` default `"0"`, choices
   `["0", "1", "2"]`), `scan_bound_mode` / `scan_bound_on` / `_scan_options` refusal
   guards, and distinct `compile_key_factors()["mk_env"]` entries across `"0"`, `"1"`,
   and `"2"`.
2. Bit-exact `0-ULP` `(thr, tmax)` equivalence across `thresholds_radix2`,
   `thresholds_radix2_rolled(..., tie_skip=False/True)`, and
   `thresholds_radix2_bounded(..., tie_skip=False/True)` across:
   - `nv <= K` (`over == False`, including `nv == 0, 1, K`),
   - `nv > K` with no tie (`cnt(eq) == 1`) and exact-fit tie (`cnt(eq) == need`),
   - `nv > K` with truncated multi-way score ties (`cnt(eq) > need`) under both odd
     `nb` (`G = 8192`, `nb = 13`) and even `nb` (`G = 16384`, `nb = 14`),
   - mixed multi-row batches where non-tie and tie rows coexist in `[n, S, 128]`.
3. Runtime `jax.lax.cond` branch skip proof (tie loop is skipped when `max(trunc) == 0`
   and executed when `max(trunc) > 0`), routing under both `MK_IDX_TWIN="0"`
   (`QSAFullStepGroupIdxQxBlock`) and `MK_IDX_TWIN="1"` (`QSAFullStepGroupTwinQxBlock`),
   and deviceless TPU7x Mosaic MLIR lowering (`+NC` `scf.if` tie-skip branches, `0`
   extra VMEM).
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
except ImportError:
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_idx as qi,
)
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
_G4 = dataclasses.replace(qwen38.TINY, NH=24, NKV=1)

_SERVED = dict(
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


def _wholestep_call(monkeypatch: pytest.MonkeyPatch):
    name = "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
    if name not in sys.modules:
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.main_kv_dcp = lambda: 4  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, name, stub)
    return importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_wholestep_call"
    )


def _qsa_block(indexed: dict, R: int = 8):
    spec = wholestep_spec(
        _G4, R, L=4, first="qsa", qsa=dict(budget=64), step=True, indexed=indexed
    )
    return spec.layer_type.slots[0].branches[0].inner


def _make_bits(
    scores_f32: np.ndarray, nv_1d: list[int]
) -> tuple[jax.Array, jax.Array, jax.Array]:
    n, S, _ = scores_f32.shape
    assert len(nv_1d) == n
    fneg = np.maximum(scores_f32, np.float32(0.0))
    u32 = fneg.view(np.uint32) & np.uint32(0x7FFFFFFF)
    raw_i32 = u32.view(np.int32)
    ids = (
        np.arange(S, dtype=np.int32)[None, :, None] * 128
        + np.arange(128, dtype=np.int32)[None, None, :]
    )
    ids = np.broadcast_to(ids, (n, S, 128)).copy()
    nvv = np.asarray(nv_1d, dtype=np.int32).reshape(n, 1, 1)
    bits = np.where(ids < nvv, raw_i32, np.int32(-1))
    return jnp.asarray(bits), jnp.asarray(ids), jnp.asarray(nvv)


def _assert_all_0ulp(
    bits: jax.Array, ids: jax.Array, nv: jax.Array, K: int, G: int
) -> None:
    want_thr, want_tmax = qi.thresholds_radix2(bits, ids, nv, K, G)
    for fn in (
        lambda: qi.thresholds_radix2_rolled(bits, ids, nv, K, G, tie_skip=False),
        lambda: qi.thresholds_radix2_rolled(bits, ids, nv, K, G, tie_skip=True),
        lambda: qi.thresholds_radix2_bounded(bits, ids, nv, K, G, tie_skip=False),
        lambda: qi.thresholds_radix2_bounded(bits, ids, nv, K, G, tie_skip=True),
    ):
        got_thr, got_tmax = fn()
        np.testing.assert_array_equal(np.asarray(got_thr), np.asarray(want_thr))
        np.testing.assert_array_equal(np.asarray(got_tmax), np.asarray(want_tmax))


def test_m113_default_off_choices_and_compile_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_TPU_MK_SCAN_BOUND", raising=False)
    vars(mk_envs).pop("VLLM_TPU_MK_SCAN_BOUND", None)
    assert mk_envs.VLLM_TPU_MK_SCAN_BOUND == "0"
    k0 = mk_envs.compile_key_factors()["mk_env"]["VLLM_TPU_MK_SCAN_BOUND"]
    assert k0 == "0"

    for choice in ("1", "2"):
        monkeypatch.setenv("VLLM_TPU_MK_SCAN_BOUND", choice)
        vars(mk_envs).pop("VLLM_TPU_MK_SCAN_BOUND", None)
        got_val = mk_envs.VLLM_TPU_MK_SCAN_BOUND
        got_key = mk_envs.compile_key_factors()["mk_env"]["VLLM_TPU_MK_SCAN_BOUND"]
        assert got_val == choice
        assert got_key == choice

    assert len({"0", "1", "2"}) == 3

    monkeypatch.setenv("VLLM_TPU_MK_SCAN_BOUND", "3")
    vars(mk_envs).pop("VLLM_TPU_MK_SCAN_BOUND", None)
    with pytest.raises(ValueError, match="VLLM_TPU_MK_SCAN_BOUND"):
        _ = mk_envs.VLLM_TPU_MK_SCAN_BOUND
    vars(mk_envs).pop("VLLM_TPU_MK_SCAN_BOUND", None)


def test_m113_wholestep_call_options_and_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wsc = _wholestep_call(monkeypatch)
    monkeypatch.setattr(mk_envs, "VLLM_TPU_MK_INDEXER_FAST_THR", False)

    monkeypatch.setattr(mk_envs, "VLLM_TPU_MK_SCAN_BOUND", "0")
    assert wsc.scan_bound_mode({"radix_bits": 2}) == 0
    assert wsc.scan_bound_on({"radix_bits": 2}) is False
    assert wsc._scan_options({"radix_bits": 2}) == {}

    for mode_str, mode_int in (("1", 1), ("2", 2)):
        monkeypatch.setattr(mk_envs, "VLLM_TPU_MK_SCAN_BOUND", mode_str)
        monkeypatch.setattr(mk_envs, "VLLM_TPU_MK_INDEXER_FAST_THR", False)
        monkeypatch.setattr(wsc, "_SCAN_LOGGED", False)
        assert wsc.scan_bound_mode({"radix_bits": 2}) == mode_int
        assert wsc.scan_bound_on({"radix_bits": 2}) is True
        assert wsc._scan_options({"radix_bits": 2}) == {"scan_bound": mode_int}

        with pytest.raises(ValueError, match="VLLM_TPU_MK_SELECT_RADIX=2"):
            wsc.scan_bound_on({})
        with pytest.raises(ValueError, match="VLLM_TPU_MK_SELECT_RADIX=2"):
            wsc.scan_bound_on({"radix_bits": 1})

        monkeypatch.setattr(mk_envs, "VLLM_TPU_MK_INDEXER_FAST_THR", True)
        with pytest.raises(ValueError, match="VLLM_TPU_MK_INDEXER_FAST_THR"):
            wsc.scan_bound_on({"radix_bits": 2})


@pytest.mark.parametrize(
    "S",
    [
        64,   # G = 8192 -> nb = 13 (odd-bit tail in ties())
        128,  # G = 16384 -> nb = 14 (even-bit loop only in ties())
    ],
)
def test_m113_0ulp_equivalence_all_regimes_and_mixed_rows(S: int) -> None:
    K = 64
    G = S * 128
    rng = np.random.default_rng(11300 + S)

    # 1. Early / short context: nv <= K (including 0, 1, K-1, K).
    sc_short = rng.uniform(0.1, 10.0, size=(4, S, 128)).astype(np.float32)
    bits, ids, nv = _make_bits(sc_short, [0, 1, K - 1, K])
    _assert_all_0ulp(bits, ids, nv, K, G)
    _, tmax_short = qi.thresholds_radix2_bounded(bits, ids, nv, K, G, tie_skip=True)
    np.testing.assert_array_equal(np.asarray(tmax_short).reshape(-1), np.full((4,), G))

    # 2. Long context (nv > K) with unique scores (no tie at thr -> fast skip path).
    flat_unique = np.arange(1, 4 * G + 1, dtype=np.float32).reshape(4, S, 128) * 1e-4
    rng.shuffle(flat_unique, axis=2)
    bits, ids, nv = _make_bits(flat_unique, [K + 1, 1024, G // 2, G])
    _assert_all_0ulp(bits, ids, nv, K, G)
    _, tmax_notie = qi.thresholds_radix2_bounded(bits, ids, nv, K, G, tie_skip=True)
    np.testing.assert_array_equal(np.asarray(tmax_notie).reshape(-1), np.full((4,), G))

    # 3. Long context (nv > K) with multi-way ties straddling K (cnt(eq) > need ->
    #    ties() path), including odd-id boundary ties to exercise bit-0 `if nb % 2:`.
    sc_ties = (rng.integers(0, 12, size=(4, S, 128)).astype(np.float32)) * 0.25
    # Force an exact tie right at odd & even group ids straddling K on row 0:
    sc_ties[0] = 1.0
    sc_ties[0, 0, :30] = 5.0  # 30 strictly above thr=2.0 -> need = 34
    for gid in (5, 7, 19, 33, 65, 129, 257, 511, 513, 1023, 1025, 2047, 4095):
        if gid < G:
            sc_ties[0, gid // 128, gid % 128] = 2.0
    # Add 40 more tied candidates at 2.0 across scattered positions so cnt(eq) > need:
    extra_ids = np.linspace(100, G - 5, 45, dtype=np.int32)
    for gid in extra_ids:
        sc_ties[0, gid // 128, gid % 128] = 2.0
    bits, ids, nv = _make_bits(sc_ties, [G - 1, 2500, 4096, G])
    _assert_all_0ulp(bits, ids, nv, K, G)

    # 4. Mixed 4-row batch:
    #    row 0: nv <= K (over == False)
    #    row 1: nv > K, strictly unique scores (cnt(eq) == 1 -> trunc == False)
    #    row 2: nv > K, 8-way tie fitting inside K (cnt(eq) == need -> trunc == False)
    #    row 3: nv > K, 40-way tie straddling K (cnt(eq) > need -> trunc == True)
    sc_mixed = np.zeros((4, S, 128), dtype=np.float32)
    sc_mixed[0] = rng.uniform(0.5, 4.0, size=(S, 128)).astype(np.float32)
    sc_mixed[1] = (np.arange(1, G + 1, dtype=np.float32) * 1e-3).reshape(S, 128)
    sc_mixed[2] = 0.5
    sc_mixed[2, 0, : (K - 8)] = 9.0
    sc_mixed[2, 1, :8] = 3.0  # need=8 tied at thr=3.0 -> cnt(eq)==need -> tmax==G
    sc_mixed[3] = 0.25
    sc_mixed[3, 0, :20] = 8.0  # 20 > thr -> need = 44
    sc_mixed[3, 2, :90] = 4.0  # 90 == thr -> cnt(eq)=90 > 44 -> trunc == True!
    bits, ids, nv = _make_bits(sc_mixed, [K, 3000, 3000, 3000])
    _assert_all_0ulp(bits, ids, nv, K, G)
    _, got_tmax = qi.thresholds_radix2_bounded(bits, ids, nv, K, G, tie_skip=True)
    got_tmax_1d = np.asarray(got_tmax).reshape(-1)
    assert got_tmax_1d[0] == G
    assert got_tmax_1d[1] == G
    assert got_tmax_1d[2] == G
    assert got_tmax_1d[3] < G


def test_m113_runtime_cond_skips_tie_loop_when_untruncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `tie_skip=True` actually skips the tie `fori_loop` when `max(trunc) == 0`
    and executes it when `max(trunc) > 0`."""
    K, S = 64, 64
    G = S * 128
    orig_fori = jax.lax.fori_loop
    executed_uppers: list[int] = []

    def tracking_fori(lower, upper, body_fun, init_val, **kw):
        def wrapped_body(i, val):
            jax.debug.callback(
                lambda ii, u: executed_uppers.append(int(u))
                if int(ii) == 0
                else None,
                i,
                upper,
            )
            return body_fun(i, val)

        return orig_fori(lower, upper, wrapped_body, init_val, **kw)

    monkeypatch.setattr(jax.lax, "fori_loop", tracking_fori)

    # Case A: No tie straddling K -> value loop (15) runs, tie loop (6) SKIPPED!
    sc_notie = (np.arange(1, 2 * G + 1, dtype=np.float32) * 1e-4).reshape(2, S, 128)
    bits, ids, nv = _make_bits(sc_notie, [2048, 4096])
    executed_uppers.clear()
    _ = qi.thresholds_radix2_rolled(bits, ids, nv, K, G, tie_skip=True)
    assert executed_uppers == [15]

    # Compare with tie_skip=False on identical inputs -> both 15 and 6 run!
    executed_uppers.clear()
    _ = qi.thresholds_radix2_rolled(bits, ids, nv, K, G, tie_skip=False)
    assert executed_uppers == [15, 6]

    # Case B: Truncated tie at K -> tie_skip=True executes BOTH (15 and 6) loops!
    sc_tie = np.ones((2, S, 128), dtype=np.float32) * 2.0
    bits_t, ids_t, nv_t = _make_bits(sc_tie, [2048, 4096])
    executed_uppers.clear()
    _ = qi.thresholds_radix2_rolled(bits_t, ids_t, nv_t, K, G, tie_skip=True)
    assert executed_uppers == [15, 6]


def test_m113_routes_both_idx_and_twin_blocks_with_zero_extra_vmem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        qi,
        "thresholds_radix2_bounded",
        lambda *a, **k: calls.append((a, k)) or (0, 0),
    )

    # 1. Non-twin block (MK_IDX_TWIN=0, B=32..64)
    blk1 = _qsa_block(dict(_SERVED, scan_bound=1))
    blk2 = _qsa_block(dict(_SERVED, scan_bound=2))
    assert isinstance(blk1, QSAFullStepGroupIdxQxBlock) and blk1.scan_bound == 1
    assert isinstance(blk2, QSAFullStepGroupIdxQxBlock) and blk2.scan_bound == 2

    calls.clear()
    blk1._idx_thresholds("b", "i", "n", 64, 1024)
    assert calls == [(("b", "i", "n", 64, 1024), {})]

    calls.clear()
    blk2._idx_thresholds("b", "i", "n", 64, 1024)
    assert calls == [(("b", "i", "n", 64, 1024, True), {})]

    # 2. Twin block (MK_IDX_TWIN=1, B=4..16) inherits _idx_thresholds & scan_bound=2
    tblk1 = _qsa_block(dict(_SERVED, twin_split=1, scan_bound=1))
    tblk2 = _qsa_block(dict(_SERVED, twin_split=1, scan_bound=2))
    assert isinstance(tblk1, twin.QSAFullStepGroupTwinQxBlock) and tblk1.scan_bound == 1
    assert isinstance(tblk2, twin.QSAFullStepGroupTwinQxBlock) and tblk2.scan_bound == 2

    calls.clear()
    tblk2._idx_thresholds("b", "i", "n", 64, 1024)
    assert calls == [(("b", "i", "n", 64, 1024, True), {})]

    # 3. Invalid scan_bound value or missing radix_bits=2 rejected
    with pytest.raises(AssertionError):
        _qsa_block(dict(_SERVED, scan_bound=3))
    with pytest.raises(AssertionError, match="radix-2"):
        _qsa_block(dict(_SERVED, scan_bound=2, radix_bits=1))

    # 4. Zero extra VMEM scratch between scan_bound=1 and scan_bound=2 at B=8, 16, 64
    g_inner = _G4.inner(8, 4)
    for B in (8, 16, 64):
        ex = ExecSpec(R=8, B=B, T=4, ctx=128, interpret=True, tiles=_TILES)
        assert blk2.scratch(g_inner, ex, None) == blk1.scratch(g_inner, ex, None)
        assert tblk2.scratch(g_inner, ex, None) == tblk1.scratch(g_inner, ex, None)


def test_m113_deviceless_tpu7x_mosaic_mlir_lowering() -> None:
    from jax._src.pallas.mosaic import pallas_call_registration as pcr
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    tpu_mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    S, K = 64, 64
    G = S * 128
    NC = S // qi.scan_rows(S)

    for n_rows in (1, 4):
        if_counts: dict[bool, int] = {}
        for tie_skip in (False, True):

            def kern(sc_ref, nv_ref, out_ref, _n=n_rows, _ts=tie_skip):
                nv = jnp.zeros((_n, 1, 1), jnp.int32)
                rid = jax.lax.broadcasted_iota(jnp.int32, (_n, 1, 1), 0)
                for i in range(_n):
                    nv = jnp.where(rid == i, nv_ref[i], nv)
                ids = (
                    jax.lax.broadcasted_iota(jnp.int32, (_n, S, 128), 1) * 128
                    + jax.lax.broadcasted_iota(jnp.int32, (_n, S, 128), 2)
                )
                sc = sc_ref[...].reshape(_n, S, 128)
                bits = jnp.where(ids < nv, sc, -1)
                thr, tmax = qi.thresholds_radix2_bounded(
                    bits, ids, nv, K, G, tie_skip=_ts
                )
                out_ref[0, :_n] = thr.reshape(_n)
                out_ref[1, :_n] = tmax.reshape(_n)

            fn = pl.pallas_call(
                kern,
                out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            )
            captured: list[str] = []
            orig_low = pcr.mosaic.lower_module_to_custom_call

            def spy(*a, _cap=captured, _orig=orig_low, **kw):
                mod = kw.get("module") if "module" in kw else a[1]
                _cap.append(str(mod))
                return _orig(*a, **kw)

            pcr.mosaic.lower_module_to_custom_call = spy
            try:
                with use_abstract_mesh(tpu_mesh):
                    jax.jit(fn).lower(
                        jax.ShapeDtypeStruct((n_rows * S, 128), jnp.int32),
                        jax.ShapeDtypeStruct((4,), jnp.int32),
                    ).as_text()
            finally:
                pcr.mosaic.lower_module_to_custom_call = orig_low

            assert len(captured) == 1
            if_counts[tie_skip] = captured[0].count("scf.if")

        # Each of the NC bounded scan classes adds 1 scf.if around its tie fori_loop.
        assert if_counts[True] == if_counts[False] + NC
