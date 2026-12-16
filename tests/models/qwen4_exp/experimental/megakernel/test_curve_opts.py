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
"""Verification of active target-curve Qwen3.8 megakernel optimizations (PR #4050).

Covers:
- env registration, compile-key hashing, and removal of dead debug/ablation flags;
- `wholestep_spec` routing for lean / idx / qx / group blocks and `HC_MOE_FUSED`;
- CPU-interpret bit-exactness of lean / idx / qx-early / select-owned / fast-thr
  whole-step blocks against the baseline stage-C block;
- `QSADraftAttnBlock` and `QSADraftAttnGroupBlock` construction;
- `gdn_blocks_shared` / `expand_gdn_meta` (`VLLM_TPU_MK_GDN_META_DEDUP`);
- E7 collectives, `RING_S1`, `GDN_INK`, `GDN_VEC_REC`, `XLAYER_PREFETCH` wiring
  across both base `vllm_torchtpu.megakernel.core` and #4030 core extensions.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import sys
import types

try:
    import vllm.envs  # noqa: F401
except ImportError:
    _vllm = types.ModuleType("vllm")
    _venvs = types.ModuleType("vllm.envs")
    _venvs.VLLM_KV_CACHE_LAYOUT = "NHD"
    _vlogger = types.ModuleType("vllm.logger")

    def _init_logger(name):
        log = logging.getLogger(name)
        log.warning_once = log.info_once = log.debug_once = log.warning
        return log

    _vlogger.init_logger = _init_logger
    _vlogger._print_warning_once = functools.lru_cache(lambda *a, **k: None)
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
    _vllm.envs, _vllm.logger, _vllm.v1 = _venvs, _vlogger, _v1
    _v1.kv_cache_interface = _kvi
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
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.core import kernel
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.modules.gdn.params import GDNTunables
from vllm_torchtpu.megakernel.core.modules.hc import RESIDUAL_OUT
from vllm_torchtpu.megakernel.core.modules.moe.params import MoETunables
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
    _core_compat as compat,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_pack import (
    shard_step_inputs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_segment_call as sc,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    inputs as wi,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_draft import (
    QSADraftAttnBlock,
    QSADraftAttnGroupBlock,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_c import (  # noqa: E501
    CK_NEW,
    RING_NEW,
    QSAFullStepGroupBlock,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_idx import (  # noqa: E501
    QSAFullStepGroupIdxQxBlock,
    QSAFullStepIdxBlock,
    QSAFullStepIdxQxBlock,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_lean import (  # noqa: E501
    QSAFullStepLeanBlock,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (
    wholestep_spec,
)

_TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)
G = qwen38.TINY


ACTIVE_CURVE_ENVS = (
    # QSA whole-step lean/idx/write-all
    "VLLM_TPU_MK_DCP_QX_EARLY",
    "VLLM_TPU_MK_QSA_WRITE_ALL",
    "VLLM_TPU_MK_QSA_WRITE_KVAL",
    "VLLM_TPU_MK_SCORE_CHUNK",
    "VLLM_TPU_MK_SCORE_LANES",
    "VLLM_TPU_MK_SCORE_MP",
    "VLLM_TPU_MK_SELECT_OWNED",
    "VLLM_TPU_MK_SELECT_RADIX",
    "VLLM_TPU_MK_SLOT_BATCH",
    "VLLM_TPU_MK_TABLE_SLIM",
    "VLLM_TPU_MK_UNION_BOUNDED",
    "VLLM_TPU_MK_UNION_LEAN",
    "VLLM_TPU_MK_UNION_QSPLIT",
    "VLLM_TPU_MK_INDEXER_FAST_THR",
    # GDN/HC/MoE/ring/draft
    "VLLM_TPU_MK_GDN_INK",
    "VLLM_TPU_MK_GDN_META_DEDUP",
    "VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS",
    "VLLM_TPU_MK_GDN_VEC_REC",
    "VLLM_TPU_MK_HC_MOE_FUSED",
    "VLLM_TPU_MK_MOE_AR2D",
    "VLLM_TPU_MK_MOE_AR2D_ANY16",
    "VLLM_TPU_MK_MOE_E7",
    "VLLM_TPU_MK_MOE_DIRECT_STORE",
    "VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC",
    "VLLM_TPU_MK_MOE_TOPK_LANES",
    "VLLM_TPU_MK_MOE_EXACT_WIDTH",
    "VLLM_TPU_MK_MOE_LOCAL_WN",
    "VLLM_TPU_MK_MOE_SKIP_PAD",
    "VLLM_TPU_MK_RING_S1",
    "VLLM_TPU_MK_XLAYER_PREFETCH",
    "VLLM_TPU_MK_DRAFT_ATTN",
    "VLLM_TPU_MK_DRAFT_CLEAN_OPERANDS",
)

REMOVED_ABLATION_ENVS = (
    "VLLM_TPU_MK_ROW_BUCKET",
    "VLLM_TPU_MK_QSA_SELECT_NVIS",
    "VLLM_TPU_MK_QSA_UNION_SPLIT",
    "VLLM_TPU_MK_QSA_EARLY_LOADS",
    "VLLM_TPU_MK_QSA_PAIR_SCORE",
)

# Re-ported default-off from dongruizi/qwen3.8-flash-next-r10-setup (the reference
# serve recipes set them): registered, but out of the compile key while off.
PORTED_R10_ENVS = (
    "VLLM_TPU_MK_BUCKET_TUNE",
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE",
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE",
    "VLLM_TPU_MK_QSEL_ASYNC",
    "VLLM_TPU_MK_QSA_XMERGE",
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH",
    "VLLM_TPU_MK_QSA_THR_FAST",
    "VLLM_TPU_MK_EXPERT_COPIES",
)


def test_active_curve_envs_registered_and_dead_flags_removed():
    factors = dict(envs.compile_key_factors()["mk_env"])
    for name in ACTIVE_CURVE_ENVS:
        assert name in envs.environment_variables, name
        assert name in factors, name
        getattr(envs, name)
    for name in REMOVED_ABLATION_ENVS:
        assert name not in envs.environment_variables, name
        assert name not in factors, name


def test_wholestep_spec_routes_lean_idx_qx_group_and_hc_moe_fused():
    base = dict(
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
        dcp=2,
    )

    def _qsa_inner(
        indexed: dict, *, R: int = 2, hc_fp8: bool = False, fused: bool = False
    ):
        spec = wholestep_spec(
            G,
            R,
            L=4,
            qsa=dict(budget=64),
            step=True,
            indexed=indexed,
            hc_fp8=hc_fp8,
            hc_moe_fused=fused,
        )
        mixer, moe = spec.layer_type.slots
        qsa_hc = mixer.branches[1]
        return qsa_hc.inner, moe

    blk, _ = _qsa_inner(
        {**base, "union_bounded": True, "union_lean": True, "slot_batch": True}
    )
    assert isinstance(blk, QSAFullStepLeanBlock)

    blk, _ = _qsa_inner(
        {
            **base,
            "slot_batch": True,
            "radix_bits": 2,
            "union_qsplit": 1,
            "table_prefetch": True,
        }
    )
    assert isinstance(blk, QSAFullStepIdxBlock)

    blk, _ = _qsa_inner(
        {
            **base,
            "slot_batch": True,
            "radix_bits": 2,
            "union_qsplit": 1,
            "table_prefetch": True,
            "qx_early": True,
            "select_owned": 1,
            "fast_thr": True,
        }
    )
    assert isinstance(blk, QSAFullStepIdxQxBlock)
    assert blk.select_owned == 1
    assert blk.fast_thr is True

    geom4 = dataclasses.replace(G, NH=8, NKV=1)
    spec4 = wholestep_spec(
        geom4,
        4,
        L=4,
        qsa=dict(budget=64),
        step=True,
        indexed={**base, "dcp": 4},
    )
    assert isinstance(
        spec4.layer_type.slots[0].branches[1].inner, QSAFullStepGroupBlock
    )

    spec4_qx = wholestep_spec(
        geom4,
        4,
        L=4,
        qsa=dict(budget=64),
        step=True,
        indexed={
            **base,
            "dcp": 4,
            "slot_batch": True,
            "radix_bits": 2,
            "union_qsplit": 1,
            "table_prefetch": True,
            "qx_early": True,
            "select_owned": 1,
        },
        hc_fp8=True,
        hc_moe_fused=True,
    )
    assert isinstance(
        spec4_qx.layer_type.slots[0].branches[1].inner, QSAFullStepGroupIdxQxBlock
    )
    moe_hc = spec4_qx.layer_type.slots[1]
    ex = ExecSpec(R=4, B=8, T=4, ctx=128, interpret=True, tiles=_TILES)
    # On #4030 core, HCSublayer exposes paired FP8 up-projections; on base core it
    # degrades cleanly.
    if compat._HC_HAS_FUSED_UP:
        assert compat.hc_paired_fp8_up(moe_hc, ex) is True
        w_names = {w.name for w in moe_hc.weights(spec4_qx.config, ex)}
        assert "moe_hup_p0" in w_names and "moe_hup_p1" in w_names
    else:
        assert compat.hc_paired_fp8_up(moe_hc, ex) is False


@pytest.mark.parametrize(
    "opts",
    [
        dict(union_bounded=True, union_lean=True, slot_batch=True),
        dict(
            union_bounded=True,
            union_lean=True,
            slot_batch=True,
            radix_bits=2,
            table_prefetch=True,
            fast_thr=True,
        ),
        dict(
            union_bounded=True,
            union_lean=True,
            slot_batch=True,
            radix_bits=2,
            table_prefetch=True,
            select_owned=1,
            qx_early=True,
            fast_thr=True,
        ),
    ],
)
def test_lean_idx_qx_wholestep_bit_identical_to_stage_c(monkeypatch, opts):
    """Active curve QSA whole-step lean/idx/qx blocks produce bit-identical residual,
    compressed keys, and ring rows to the baseline stage-C DCP-2 union block."""
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    R, T, L, budget, max_groups = 2, 4, 4, 64, 1024
    ctx = [3001, 100]
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        41, G, ex, L, budget=budget, n_pages=8, identical_experts=True
    )
    d = wi.add_indexer_inputs(41, G, ex, d, L, max_groups=max_groups, ctx=ctx)
    d = wi.add_step_inputs(41, G, ex, d, L, ctx=ctx)
    d = wi.add_per_layer(41, G, ex, d, L)
    d = wi.add_carrier(41, d)
    d["hbm_tables"] = True
    kv = 2 * G.HD
    d["qkvg"] = (
        d["qkvg"]
        .at[1:, ..., -kv:]
        .set(jnp.broadcast_to(d["qkvg"][:1, ..., -kv:], d["qkvg"][1:, ..., -kv:].shape))
    )
    d["pool"] = jnp.broadcast_to(d["pool"][:1], d["pool"].shape)
    # Main-KV DCP-2 split (matches test_wholestep._dcp_split).
    pool = np.array(d["pool"])
    mtab = np.asarray(d["mtab"])
    even, odd = mtab[..., 0::2], mtab[..., 1::2]
    for e, o in zip(even[..., : odd.shape[-1]].ravel(), odd.ravel(), strict=False):
        pool[1, e] = pool[0, o]
    d["pool"] = jnp.asarray(pool)
    pad = np.zeros_like(mtab[..., : mtab.shape[-1] - even.shape[-1]])
    d["mtab"] = jnp.asarray(np.concatenate([even, pad], axis=-1))
    pps = d["mtab"].shape[-1]
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))

    def _run(extra_idx: dict):
        idx = dict(
            max_groups=max_groups,
            pages_per_seq=pps,
            carrier="bf16",
            chunk_pages=8,
            n_layers=L // G.att_every,
            hbm_tables=True,
            per_request_scores=True,
            bounded_chunks=True,
            shard_index=True,
            union_attn=True,
            loop_requests=True,
            dcp=2,
            **extra_idx,
        )
        spec = wholestep_spec(
            G, R, L=L, qsa=dict(budget=budget), step=True, indexed=idx
        )
        w_mk, states = wi.pack_wholestep(spec, G, ex, d, L)
        pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
            mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
        )
        step, _ = kernel.make_step(mesh, spec, ex)
        _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
        return (
            np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, : ex.B], np.float32),
            np.asarray(outs[CK_NEW], np.float32),
            np.asarray(outs[RING_NEW], np.float32),
        )

    base = _run({})
    got = _run(opts)
    for name, a, b in zip(("residual", "ck_new", "ring_new"), got, base):
        assert np.isfinite(a).all(), name
        np.testing.assert_array_equal(a, b, err_msg=f"{name} {opts}")


def test_qsa_draft_blocks_construct_cleanly():
    common = dict(
        max_groups=1024,
        pages_per_seq=64,
        budget=64,
        per_request_scores=True,
        union_attn=True,
        hbm_tables=True,
        loop_requests=True,
    )
    ex2 = ExecSpec(R=2, B=8, T=1, ctx=128, interpret=True, tiles=_TILES)
    blk2 = QSADraftAttnBlock(dcp=2, **common)
    gi2 = G.inner(2, 1)
    assert [s.name for s in blk2.outputs(gi2, ex2)]
    assert [w.name for w in blk2.weights(gi2, ex2)]

    geom4 = dataclasses.replace(G, NH=8, NKV=1)
    ex4 = ExecSpec(R=4, B=8, T=1, ctx=128, interpret=True, tiles=_TILES)
    blk4 = QSADraftAttnGroupBlock(dcp=4, **common)
    assert [s.name for s in blk4.outputs(geom4.inner(4, 1), ex4)]
    assert [w.name for w in blk4.weights(geom4.inner(4, 1), ex4)]


def test_gdn_blocks_shared_matches_gdn_blocks():
    rng = np.random.default_rng(11)
    n, ns, slots, layers = 4, 4, 9, 6
    off = jnp.asarray(rng.integers(0, 5, size=slots), jnp.int32)
    qsl = jnp.asarray([0, 4, 4, 8, 12], jnp.int32)
    seq = jnp.asarray(rng.integers(0, 9, size=n), jnp.int32)
    meta, sts, cks = [], [], []
    for _ in range(layers):
        si = jnp.asarray(rng.integers(-1, slots, size=n), jnp.int32)
        ck = jnp.asarray(rng.integers(-3, 64, size=(n, 5)), jnp.int32)
        meta += [si, off, ck, qsl, seq]
        sts.append(si)
        cks.append(ck)
    for write in (True, False):
        want = sc.gdn_blocks(meta, ns, write, 50)
        got = sc.gdn_blocks_shared(off, qsl, seq, sts, cks, ns, write, 50)
        for a, b in zip(want, got, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_moe_e7_hier_segment_tiles_and_safe_valid_rows(monkeypatch):
    # `_safe_valid_rows` clamps active rows and handles empty query_start_loc.
    np.testing.assert_array_equal(
        np.asarray(sc._safe_valid_rows(jnp.asarray([0, 4, 12], jnp.int32), 16)), [12]
    )
    np.testing.assert_array_equal(
        np.asarray(sc._safe_valid_rows(jnp.asarray([0, 32], jnp.int32), 16)), [16]
    )
    np.testing.assert_array_equal(
        np.asarray(sc._safe_valid_rows(jnp.zeros((0,), jnp.int32), 16)), [16]
    )

    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_E7", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_AR2D", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_AR2D_MIN_TOKENS", 32)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_AR2D_ANY16", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_DIRECT_STORE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_TOPK_LANES", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_LOCAL_WN", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_GDN_VEC_REC", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_XLAYER_PREFETCH", True)

    t48 = sc.segment_tiles(48)
    t16 = sc.segment_tiles(16)
    moe48 = t48.module("moe", MoETunables)
    gdn48 = t48.module("gdn", GDNTunables)
    assert moe48.r2_direct_store is True
    assert moe48.topk_lanes is True
    if compat.HIER_AR2D is not None:
        assert t48.hier == compat.HIER_AR2D == 6
    if compat.HIER_EXACT_WIDTH is not None:
        assert t16.hier == compat.HIER_EXACT_WIDTH == 5
    if "skip_pad" in compat._MOE_FIELDS:
        assert moe48.skip_pad is True
        assert moe48.exact_width is True
        assert moe48.local_wn is True
    if "vec_rec" in compat._GDN_FIELDS:
        assert gdn48.vec_rec is True
    if "xlayer_prefetch" in compat._TILES_FIELDS:
        assert t48.xlayer_prefetch is True
        assert t48.ar2d_any16 is True


def test_parse_ring_s1_and_wholestep_tiles_wiring(monkeypatch):
    # Stub `pool_layout` if `vllm` isn't installed so `qwen38_wholestep_call` can be
    # tested without pulling in `vllm.distributed`.
    pl_name = "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
    if pl_name not in sys.modules:
        try:
            __import__(pl_name)
        except ImportError:
            pl_mod = types.ModuleType(pl_name)
            pl_mod.main_kv_dcp = lambda: 1
            monkeypatch.setitem(sys.modules, pl_name, pl_mod)

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep_call as wsc,
    )

    assert wsc.parse_ring_s1("4=12:10+16=8:8,64=6:4") == {
        4: "12:10",
        16: "8:8",
        64: "6:4",
    }
    with pytest.raises(ValueError):
        wsc.parse_ring_s1("")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_GDN_META_DEDUP", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS", 16)
    assert wsc.gdn_meta_shared(8) is False
    assert wsc.gdn_meta_shared(16) is True

    monkeypatch.setattr(wsc, "main_kv_dcp", lambda: 4)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_UNION_BOUNDED", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_UNION_LEAN", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_SLOT_BATCH", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_RING_S1", "16=7:9")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_GDN_INK", "2")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_AR_HIER_SMALL", True)
    t16 = wsc.wholestep_tiles(16)
    assert (t16.nbe, t16.nbd) == (7, 9)
    assert t16.rel_fetch is True
    if "dedup_vec" in compat._MOE_FIELDS:
        assert t16.module("moe", MoETunables).dedup_vec is True
    t8 = wsc.wholestep_tiles(8)
    assert t8.hier == 1


def test_ported_r10_envs_off_by_default_and_out_of_compile_key(monkeypatch):
    """Knobs ported from dongruizi/qwen3.8-flash-next-r10-setup: registered, off by
    default, and absent from the compile key while off (default-off cache parity)."""
    for name in PORTED_R10_ENVS:
        monkeypatch.delenv(name, raising=False)
    factors = dict(envs.compile_key_factors()["mk_env"])
    for name in PORTED_R10_ENVS:
        assert name in envs.environment_variables, name
        assert not getattr(envs, name), name
        assert name not in factors, name


def test_bucket_tune_tiles(monkeypatch):
    """VLLM_TPU_MK_BUCKET_TUNE: rel_fetch at b4..b32 and MoE topk_lanes at b4..b48;
    VLLM_TPU_MK_BUCKET_TUNE_WIDE adds rel_fetch at b48 / b64; off leaves the tiles."""
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE", False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE_WIDE", True)
    t16 = sc.segment_tiles(16)
    assert sc.bucket_tune(t16, 16) is t16
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE_WIDE", False)
    for B, rel, lanes in (
        (4, True, True),
        (16, True, True),
        (32, True, True),
        (48, False, True),
        (64, False, False),
    ):
        t = sc.bucket_tune(sc.segment_tiles(B), B)
        assert t.rel_fetch is rel, B
        assert t.module("moe", MoETunables).topk_lanes is lanes, B
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE_WIDE", True)
    for B in (48, 64):
        assert sc.bucket_tune(sc.segment_tiles(B), B).rel_fetch is True, B
