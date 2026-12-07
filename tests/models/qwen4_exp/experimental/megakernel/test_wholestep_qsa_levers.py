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
