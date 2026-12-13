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
"""Pure-CPU 8-device 0-ULP verification for m110 B=96 multi-block QSA & whole-step.

Covers:
1. 8-device (R=8, DCP=4) B=96 (nreq=24, npr=3) 4-chunk 512-token-block QSA
   (`QSAFullStepGroupL47FTwinQxBlock` full LB2 served stack + `+96=3:2` ring +
   `l47_sink` + `l47fold.sink_rows` TP all-gather expansion) 0-ULP bitwise parity
   against Base D08-S1 Lean and against B=64 (npr=2) on reqs[0..15] & reqs[8..23],
   including multi-chunk boundaries and idle padded request slots.
2. `_SegmentKind._chunked` B=96 (64 + 32) partial-batch `query_start_loc`
   zero-basing and monotonic edge-padding across `gdn_shared` True/False and
   `head` True/False (`_safe_valid_rows`, `live_rows_from_qsl`, `gdn_blocks`).
3. `wholestep_tiles(B)` pure-FP8 `VLLM_TPU_MK_HIER=1` VMEM spill protection at
   `B >= 48` (`48, 64, 96`) even when `VLLM_TPU_MK_VMEM_CUTS` includes `vmem64`.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import logging
import pathlib
import sys
import types
from typing import Any

try:
    import vllm.envs  # noqa: F401
except ImportError:
    _vllm = types.ModuleType("vllm")
    _venvs = types.ModuleType("vllm.envs")
    _venvs.VLLM_KV_CACHE_LAYOUT = "NHD"  # type: ignore[attr-defined]
    _vlogger = types.ModuleType("vllm.logger")

    def _init_logger(name: str):
        log = logging.getLogger(name)
        for _fn in ("warning_once", "info_once", "debug_once"):
            setattr(log, _fn, log.warning)
        return log

    _vlogger.init_logger = _init_logger  # type: ignore[attr-defined]
    _pw_once = functools.lru_cache(lambda *a, **k: None)
    _vlogger._print_warning_once = _pw_once  # type: ignore[attr-defined]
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
    _vllm.envs = _venvs  # type: ignore[attr-defined]
    _vllm.logger = _vlogger  # type: ignore[attr-defined]
    _vllm.v1 = _v1  # type: ignore[attr-defined]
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
import torch
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core import kernel
from vllm_torchtpu.megakernel.core.dma.vmem import build_scratch
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.live_rows import live_rows_from_qsl
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38 import (
    Qwen38Geometry,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_pack import (
    shard_step_inputs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    inputs as wi,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_c as qfc,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_l47f as l47f,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_twin as twin,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full import (
    KV_NEW,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (
    wholestep_spec,
)

G8 = dataclasses.replace(qwen38.TINY, NH=16, NKV=2, KH=8, VH=24, E=128, TOPK=2)
TILES_3_2 = Tiles(bank=1 << 20, nbd=2, nbe=3, ebank=512 << 10, vmem_mib=64)


def _ensure_runtime_stubs(monkeypatch: pytest.MonkeyPatch, dcp: int = 4) -> None:
    pl_name = "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
    if pl_name not in sys.modules:
        try:
            importlib.import_module(pl_name)
        except ImportError:
            stub = types.ModuleType(pl_name)
            stub.main_kv_dcp = lambda: dcp  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pl_name, stub)


def _raw_bits(arr: Any) -> np.ndarray:
    x = jnp.asarray(arr)
    if x.dtype == jnp.float8_e4m3fn:
        return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))
    if x.dtype == jnp.bfloat16:
        return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))
    return np.asarray(x)


def _build_512tok_dcp4_qsa_inputs(
    seed: int,
    g: Qwen38Geometry,
    ex: ExecSpec,
    budget: int,
    max_groups: int,
    ctx_list: list[int],
    live_reqs: int,
    dcp: int = 4,
) -> dict[str, Any]:
    """Fast (<1s) 8-device DCP-4 QSA inputs with 512-token pool pages (gpp=128)."""
    rng = np.random.default_rng(seed)
    r_ranks, b_rows, t_tok = ex.R, ex.B, ex.T
    nreq = ex.MB // t_tok
    idx_dim = 128
    d = wi.random_wholestep_inputs(
        seed,
        g,
        ex,
        1,
        budget=budget,
        n_pages=2,
        identical_experts=True,
        first="qsa",
    )
    kv = 2 * g.HD
    qkvg = np.array(d["qkvg"])
    for g0 in range(0, r_ranks, dcp):
        qkvg[g0 + 1 : g0 + dcp, ..., -kv:] = qkvg[g0 : g0 + 1, ..., -kv:]
    d["qkvg"] = jnp.asarray(qkvg)

    idx_w = (rng.standard_normal((1, g.H, 5 * idx_dim)) * 0.06).astype(np.float32)
    iqn = (rng.standard_normal((1, idx_dim)) * 0.05).astype(np.float32)
    ck = (rng.standard_normal((1, nreq, max_groups, idx_dim)) * 0.5).astype(np.float32)

    lens = np.zeros((ex.MB,), np.int32)
    eff_ctx = [ctx_list[q] if q < live_reqs else 0 for q in range(nreq)]
    for q in range(min(nreq, live_reqs)):
        for t in range(t_tok):
            if q * t_tok + t < b_rows:
                lens[q * t_tok + t] = eff_ctx[q] + t + 1

    pps = max_groups // 128
    n_cols = pps // dcp
    total_dcp_pages = nreq * n_cols + 1
    mtab_dcp = (
        (rng.permutation(nreq * n_cols) + 1).reshape(1, nreq, n_cols).astype(np.int32)
    )
    pad = np.zeros((1, nreq, pps - n_cols), dtype=np.int32)
    mtab = np.concatenate([mtab_dcp, pad], axis=-1)

    raw_u8 = rng.integers(
        0, 120, size=(r_ranks // dcp, nreq, pps, 512, 1, 4, g.HD), dtype=np.uint8
    )
    dcp_u8 = np.zeros((r_ranks, total_dcp_pages, 512, 1, 4, g.HD), dtype=np.uint8)
    for g_idx in range(r_ranks // dcp):
        g0 = g_idx * dcp
        for q in range(nreq):
            for c in range(n_cols):
                p = mtab_dcp[0, q, c]
                for rk in range(dcp):
                    dcp_u8[g0 + rk, p] = raw_u8[g_idx, q, c * dcp + rk]

    d.update(
        {
            "idx_w": jnp.asarray(idx_w, jnp.bfloat16),
            "iqn": jnp.asarray(iqn, jnp.float32),
            "ck": jnp.asarray(ck, jnp.bfloat16),
            "mtab": jnp.asarray(mtab),
            "pool": jax.lax.bitcast_convert_type(
                jnp.asarray(dcp_u8), jnp.float8_e4m3fn
            ),
            "nvis": jnp.asarray(lens // 4),
            "tail": jnp.asarray(lens % 4),
            "max_groups": max_groups,
            "per_layer": True,
            "off": jnp.asarray([0], jnp.int32),
            "hbm_tables": True,
        }
    )
    d = wi.add_step_inputs(seed, g, ex, d, 1, ctx=eff_ctx)
    ring_np = np.array(d["ring"], dtype=np.float32)
    ring_np[live_reqs:] = 0.0
    d["ring"] = jnp.asarray(ring_np, jnp.bfloat16)[None]
    d = wi.add_carrier(seed, d, mp=4)
    return d


def _slice_d_for_b64(d: dict[str, Any], q0: int, t_tok: int = 4) -> dict[str, Any]:
    r0, r1 = q0 * t_tok, (q0 + 16) * t_tok
    q1 = q0 + 16
    inp96 = d["inp"]
    inp64 = dataclasses.replace(inp96, pos=inp96.pos[r0:r1], x=inp96.x[r0:r1])
    return {
        **d,
        "inp": inp64,
        "pages": d["pages"][r0:r1],
        "kv_len": d["kv_len"][r0:r1],
        "rope": d["rope"][r0:r1],
        "nvis": d["nvis"][r0:r1],
        "tail": d["tail"][r0:r1],
        "ctxq": d["ctxq"][q0:q1],
        "rope_ck": d["rope_ck"][q0:q1],
        "ck": d["ck"][:, q0:q1],
        "mtab": d["mtab"][:, q0:q1],
        "ring": d["ring"][:, q0:q1],
        "cktab": d["cktab"][:, q0:q1],
    }


def test_m110_b96_dcp4_multichunk_lb2_qsa_and_l47_sink_0ulp(monkeypatch):
    """8-device DCP-4 B=96 (npr=3) 4-chunk LB2 QSA + L47 sink is 0-ULP exact."""
    if len(jax.devices()) < 8:
        pytest.skip("requires 8 CPU devices (--xla_force_host_platform_device_count=8)")
    _ensure_runtime_stubs(monkeypatch, dcp=4)
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "4")

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_l47fold as l47_rt,
    )

    r_ranks, t_tok, budget, max_groups = 8, 4, 16, 1024
    live_reqs = 20
    ctx24 = [
        3800,
        2900,
        1950,
        900,
        1025,
        2049,
        3073,
        4001,
        1024,
        2048,
        3072,
        63,
        3555,
        2444,
        1333,
        513,
        3999,
        2777,
        1665,
        17,
        0,
        0,
        0,
        0,
    ]
    ex96 = ExecSpec(
        R=r_ranks, B=96, T=t_tok, ctx=512, interpret=True, tiles=TILES_3_2
    )
    d96 = _build_512tok_dcp4_qsa_inputs(
        41, G8, ex96, budget, max_groups, ctx24, live_reqs=live_reqs, dcp=4
    )
    pps = int(d96["mtab"].shape[-1])
    mesh = Mesh(np.array(jax.devices()[:r_ranks]), ("tp",))

    def _run_qsa_only(ex: ExecSpec, d: dict[str, Any], extra_idx: dict[str, Any]):
        idx = dict(
            max_groups=max_groups,
            pages_per_seq=pps,
            carrier="bf16",
            chunk_pages=8,
            manager_pages=4,
            ck_lanes=128,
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
        )
        idx.update(extra_idx)
        full_spec = wholestep_spec(
            G8,
            r_ranks,
            L=1,
            first="qsa",
            qsa=dict(budget=budget),
            step=True,
            indexed=idx,
        )
        qsa_slot = full_spec.layer_type.slots[0]
        blk = (
            qsa_slot.branches[0].inner
            if hasattr(qsa_slot, "branches")
            else qsa_slot.inner
        )
        spec = dataclasses.replace(
            full_spec,
            layer_type=dataclasses.replace(full_spec.layer_type, slots=(qsa_slot,)),
        )
        w_mk, states = wi.pack_wholestep(spec, G8, ex, d, 1)
        pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
            mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
        )
        step, _ = kernel.make_step(mesh, spec, ex)
        extras = list(wi.extras_c(d, mesh, r_ranks))
        ext_names = [x.name for x in kernel.extra_inputs(spec, ex)]
        if "qsa_dcp_rank" in ext_names:
            dcp_rk = jax.device_put(
                jnp.arange(r_ranks, dtype=jnp.int32).reshape(r_ranks, 1) % 4,
                NamedSharding(mesh, P("tp")),
            )
            extras.append(dcp_rk)
        hid, outs = step(pos_mk, hid_mk, w_mk, st_mk, *extras)
        nreq = ex.B // t_tok
        res = _raw_bits(hid.reshape(r_ranks, ex.M, -1)[:, : ex.B])
        ck = _raw_bits(outs[qfc.CK_NEW].reshape(r_ranks, 1, nreq, 1, 128)[0, 0])
        ring = _raw_bits(outs[qfc.RING_NEW].reshape(r_ranks, 1, nreq, 8, 128)[0, 0])
        kv_new = _raw_bits(outs[KV_NEW].reshape(r_ranks, 1, ex.M, -1)[:, 0, : ex.B])
        kr_new = _raw_bits(outs[qfc.KR_NEW].reshape(r_ranks, 1, ex.M, -1)[:, 0, : ex.B])
        ir_new = _raw_bits(outs[qfc.IR_NEW].reshape(r_ranks, 1, ex.M, -1)[:, 0, : ex.B])
        sink_ids = np.asarray(outs[l47f.SINK_IDS], np.int32).reshape(ex.B, budget)
        return blk, (res, ck, ring, kv_new, kr_new, ir_new, sink_ids)

    lb2_flags = dict(
        union_qsplit=1,
        table_prefetch=True,
        qx_early=True,
        select_owned=1,
        twin_split=1,
        l47_sink=True,
        union_issue=2,
        union_unpack=True,
        select_opt=True,
        small_batch=True,
        scan_bound=1,
    )
    blk_lb2_96, lb2_96 = _run_qsa_only(ex96, d96, lb2_flags)
    assert type(blk_lb2_96) is twin.QSAFullStepGroupL47FTwinQxBlock
    assert blk_lb2_96.n_chunks == 4
    assert blk_lb2_96._shard_rows(ex96)[0] == 3
    assert blk_lb2_96.sink_rows(ex96) == 12

    _, base_96 = _run_qsa_only(ex96, d96, dict(l47_sink=True, select_opt=True))

    ex64 = ExecSpec(
        R=r_ranks, B=64, T=t_tok, ctx=512, interpret=True, tiles=TILES_3_2
    )
    blk_lb2_64, lb2_64_lo = _run_qsa_only(ex64, _slice_d_for_b64(d96, 0), lb2_flags)
    _, lb2_64_hi = _run_qsa_only(ex64, _slice_d_for_b64(d96, 8), lb2_flags)
    assert blk_lb2_64._shard_rows(ex64)[0] == 2
    assert blk_lb2_64.sink_rows(ex64) == 8

    names = ("residual", "ck_new", "ring_new", "kv_new", "kr_new", "ir_new", "sink_ids")
    for name, got, ref in zip(names, lb2_96, base_96, strict=True):
        np.testing.assert_array_equal(got, ref, err_msg=f"B=96 LB2 vs Base {name}")

    for name, got96, got64 in zip(names, lb2_96, lb2_64_lo, strict=True):
        if name in ("residual", "kv_new", "kr_new", "ir_new"):
            sl = got96[:, :64]
        elif name in ("ck_new", "ring_new"):
            sl = got96[:16]
        else:
            sl = got96[:64]
        np.testing.assert_array_equal(sl, got64, err_msg=f"B=96 vs B=64 [0:16] {name}")

    for name, got96, got64 in zip(names, lb2_96, lb2_64_hi, strict=True):
        if name in ("residual", "kv_new", "kr_new", "ir_new"):
            sl = got96[:, 32:96]
        elif name in ("ck_new", "ring_new"):
            sl = got96[8:24]
        else:
            sl = got96[32:96]
        np.testing.assert_array_equal(sl, got64, err_msg=f"B=96 vs B=64 [8:24] {name}")

    # Verify l47fold.sink_rows expansion matches 0-ULP across B=96 and B=64 slices
    qsl96 = np.array(
        [min(q, live_reqs) * t_tok for q in range(25)], dtype=np.int32
    )
    ctx_arr96 = np.array(
        [ctx24[q] if q < live_reqs else 0 for q in range(24)], dtype=np.int32
    )
    exp96 = np.asarray(
        l47_rt.sink_rows(
            jnp.asarray(lb2_96[-1]),
            jnp.asarray(qsl96),
            jnp.asarray(ctx_arr96),
            B=96,
            budget=budget,
        )
    )
    qsl64_hi = np.array(
        [min(max(q - 8, 0), live_reqs - 8) * t_tok for q in range(8, 25)],
        dtype=np.int32,
    )
    exp64_hi = np.asarray(
        l47_rt.sink_rows(
            jnp.asarray(lb2_64_hi[-1]),
            jnp.asarray(qsl64_hi),
            jnp.asarray(ctx_arr96[8:24]),
            B=64,
            budget=budget,
        )
    )
    np.testing.assert_array_equal(exp96[32:96], exp64_hi)


@pytest.mark.parametrize("gdn_shared", [False, True])
@pytest.mark.parametrize("head", [True, False])
def test_m110_segment_chunked_b96_partial_qsl_zero_based_and_padded(
    monkeypatch, gdn_shared: bool, head: bool
):
    """`_SegmentKind._chunked` zero-bases and edge-pads `qsl` per chunk at B=96."""
    _ensure_runtime_stubs(monkeypatch, dcp=4)
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_segment_call as qseg,
    )

    drv_path = (
        pathlib.Path(qseg.__file__).resolve().parent / "qwen38_driver.py"
    )
    drv_tree = ast.parse(drv_path.read_text(encoding="utf-8"))
    chunked_node = None
    for node in drv_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_SegmentKind":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_chunked":
                    chunked_node = item
                    break
    assert chunked_node is not None
    mod_ast = ast.Module(body=[chunked_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns_drv: dict[str, Any] = {
        "Any": Any,
        "envs": mk_envs,
        "torch": torch,
        "KERNEL_ROWS": 64,
        "T_VERIFY": qseg.T_VERIFY,
        "GDN_META": qseg.GDN_META,
        "GDN_SHARED": qseg.GDN_SHARED,
    }
    exec(compile(mod_ast, str(drv_path), "exec"), ns_drv)
    chunked_fn = ns_drv["_chunked"]

    captured: list[tuple[int, list[torch.Tensor]]] = []

    def _fake_callable_for(b_chunk: int):
        def _fn(*args: Any):
            n_pre = 1 if head else 2
            io_args = list(args[n_pre:])
            captured.append((b_chunk, io_args))
            return [args[0], io_args[0]]

        return _fn

    sk = types.SimpleNamespace(
        has_gdn=True,
        gdn_shared=gdn_shared,
        n_gdn=2,
        head=head,
        defer_scatter=False,
        callable_for=_fake_callable_for,
    )
    sk._chunked = lambda *a: chunked_fn(sk, *a)

    hidden = torch.zeros((96, 16), dtype=torch.bfloat16)
    attn = torch.zeros((96, 16), dtype=torch.bfloat16)
    pool = torch.zeros((4, 8), dtype=torch.uint8)
    off = torch.zeros((64,), dtype=torch.int32)
    st_full = torch.arange(64, dtype=torch.int32)
    ck_full = torch.arange(64 * 4, dtype=torch.int32).reshape(64, 4) + 1

    def _build_gdn_io(qsl_t: torch.Tensor, seq_t: torch.Tensor) -> list[torch.Tensor]:
        if gdn_shared:
            return [pool, off, qsl_t, seq_t, st_full, st_full, ck_full, ck_full]
        meta_l: list[torch.Tensor] = []
        for _ in range(sk.n_gdn):
            meta_l.extend([st_full, off, ck_full, qsl_t, seq_t])
        return [pool, *meta_l]

    def _extract_qsl_per_layer(io_args: list[torch.Tensor]) -> list[torch.Tensor]:
        if gdn_shared:
            return [io_args[2]]
        return [io_args[1 + i * qseg.GDN_META + 3] for i in range(sk.n_gdn)]

    # Case 1: 18 active requests (72 active rows: 64 in chunk 0 + 8 in chunk 1),
    # tested with BOTH padded 65-entry qsl and short 19-entry qsl.
    qsl_18_short = torch.arange(0, 19 * 4, 4, dtype=torch.int32)
    qsl_18_pad = torch.cat(
        [qsl_18_short, torch.full((65 - 19,), 72, dtype=torch.int32)]
    )
    seq_18 = torch.cat(
        [
            torch.full((18,), 512, dtype=torch.int32),
            torch.zeros((46,), dtype=torch.int32),
        ]
    )

    # Default-OFF check (B96_FAST=0, B128_HC_DECODE_SAFE=0): exact v41_ro slice
    for flag_off in (
        "VLLM_TPU_MK_WHOLESTEP_B96_FAST",
        "VLLM_TPU_B128_HC_DECODE_SAFE",
    ):
        monkeypatch.delenv(flag_off, raising=False)
        monkeypatch.delitem(vars(mk_envs), flag_off, raising=False)
    captured.clear()
    sk._chunked(hidden, attn, [], _build_gdn_io(qsl_18_pad, seq_18), 96)
    for q1_raw in _extract_qsl_per_layer(captured[1][1]):
        np.testing.assert_array_equal(
            q1_raw.numpy(), qsl_18_pad[16:25].numpy()
        )

    monkeypatch.setenv("VLLM_TPU_MK_WHOLESTEP_B96_FAST", "1")
    monkeypatch.delitem(
        vars(mk_envs), "VLLM_TPU_MK_WHOLESTEP_B96_FAST", raising=False
    )

    for qsl_in in (qsl_18_pad, qsl_18_short):
        captured.clear()
        sk._chunked(hidden, attn, [], _build_gdn_io(qsl_in, seq_18), 96)
        assert [c[0] for c in captured] == [64, 32]
        for q0 in _extract_qsl_per_layer(captured[0][1]):
            q0_j = jnp.asarray(q0.numpy())
            np.testing.assert_array_equal(
                q0.numpy(), np.arange(0, 17 * 4, 4, dtype=np.int32)
            )
            np.testing.assert_array_equal(
                np.asarray(qseg._safe_valid_rows(q0_j, 64)),
                np.array([64], dtype=np.int32),
            )
            np.testing.assert_array_equal(
                np.asarray(live_rows_from_qsl(q0_j, 16, 4)),
                np.ones((64,), dtype=np.int32),
            )
        want_c1 = np.array([0, 4, 8, 8, 8, 8, 8, 8, 8], dtype=np.int32)
        for q1 in _extract_qsl_per_layer(captured[1][1]):
            q1_j = jnp.asarray(q1.numpy())
            np.testing.assert_array_equal(q1.numpy(), want_c1)
            np.testing.assert_array_equal(
                np.asarray(qseg._safe_valid_rows(q1_j, 32)),
                np.array([8], dtype=np.int32),
            )
            np.testing.assert_array_equal(
                np.asarray(live_rows_from_qsl(q1_j, 8, 4)),
                np.array([1] * 8 + [0] * 24, dtype=np.int32),
            )

    # Case 2: 15 active requests (60 active rows: 60 in chunk 0 + 0 in chunk 1),
    # including short 16-entry qsl where raw `qsl[16:25]` was empty `(0,)`.
    qsl_15_short = torch.arange(0, 16 * 4, 4, dtype=torch.int32)
    qsl_15_pad = torch.cat(
        [qsl_15_short, torch.full((65 - 16,), 60, dtype=torch.int32)]
    )
    seq_15 = torch.cat(
        [
            torch.full((15,), 512, dtype=torch.int32),
            torch.zeros((49,), dtype=torch.int32),
        ]
    )

    for qsl_in in (qsl_15_pad, qsl_15_short):
        captured.clear()
        sk._chunked(hidden, attn, [], _build_gdn_io(qsl_in, seq_15), 96)
        assert [c[0] for c in captured] == [64, 32]
        want_c0 = np.array([*range(0, 16 * 4, 4), 60], dtype=np.int32)
        for q0 in _extract_qsl_per_layer(captured[0][1]):
            q0_j = jnp.asarray(q0.numpy())
            np.testing.assert_array_equal(q0.numpy(), want_c0)
            np.testing.assert_array_equal(
                np.asarray(qseg._safe_valid_rows(q0_j, 64)),
                np.array([60], dtype=np.int32),
            )
            np.testing.assert_array_equal(
                np.asarray(live_rows_from_qsl(q0_j, 16, 4)),
                np.array([1] * 60 + [0] * 4, dtype=np.int32),
            )
        for q1 in _extract_qsl_per_layer(captured[1][1]):
            q1_j = jnp.asarray(q1.numpy())
            np.testing.assert_array_equal(q1.numpy(), np.zeros((9,), dtype=np.int32))
            np.testing.assert_array_equal(
                np.asarray(qseg._safe_valid_rows(q1_j, 32)),
                np.array([0], dtype=np.int32),
            )
            np.testing.assert_array_equal(
                np.asarray(live_rows_from_qsl(q1_j, 8, 4)),
                np.zeros((32,), dtype=np.int32),
            )


def test_m110_wholestep_tiles_pure_fp8_protects_b48_to_b96_under_vmem64(monkeypatch):
    """`wholestep_tiles(B)` keeps E7 `hier != 1` for B >= 48 on pure FP8 with vmem64."""
    _ensure_runtime_stubs(monkeypatch, dcp=4)
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep_call as wsc,
    )

    monkeypatch.setattr(wsc, "main_kv_dcp", lambda: 4)
    monkeypatch.setattr(wsc, "UNION_ATTN", True)
    monkeypatch.setattr(wsc, "UNION_PHYS", False)
    monkeypatch.setattr(wsc, "SHARD_INDEX", True)
    monkeypatch.setattr(wsc, "LOOP_REQUESTS", True)
    monkeypatch.setattr(
        wsc, "moe_weight_dtypes", lambda: {"e13": "fp8", "e2": "fp8"}
    )

    for k, v in (
        ("VLLM_TPU_MK_HIER", "1"),
        ("VLLM_TPU_MK_MOE_E7", "1"),
        ("VLLM_TPU_MK_VMEM_CUTS", "alias,vmem64"),
        ("VLLM_TPU_MK_VMEM_CUT_ROWS", "48"),
        ("VLLM_TPU_MK_HC_FP8", "1"),
        ("VLLM_TPU_MK_HC_MOE_FUSED", "1"),
        ("VLLM_TPU_MK_HC_MIXER_FUSED", "1"),
        ("VLLM_TPU_MK_UNION_BOUNDED", "1"),
        ("VLLM_TPU_MK_UNION_LEAN", "1"),
        ("VLLM_TPU_MK_SLOT_BATCH", "1"),
        ("VLLM_TPU_MK_SELECT_RADIX", "2"),
        ("VLLM_TPU_MK_UNION_QSPLIT", "1"),
        ("VLLM_TPU_MK_TABLE_SLIM", "1"),
        ("VLLM_TPU_MK_SCORE_CHUNK", "128"),
        ("VLLM_TPU_MK_SCORE_LANES", "128"),
        ("VLLM_TPU_MK_SCORE_MP", "4"),
        ("VLLM_TPU_MK_TABLE_PREFETCH", "1"),
        ("VLLM_TPU_MK_QX_EARLY", "1"),
        ("VLLM_TPU_MK_SELECT_OWNED", "1"),
        ("VLLM_TPU_MK_UNION_ISSUE", "2"),
        ("VLLM_TPU_MK_UNION_UNPACK", "1"),
        ("VLLM_TPU_MK_QSA_SELECT_OPT", "1"),
        ("VLLM_TPU_MK_SCAN_BOUND", "1"),
        ("VLLM_TPU_MK_IDX_TWIN", "1"),
        (
            "VLLM_TPU_MK_RING_S1",
            "4=9:9+8=9:9+16=9:9+32=6:6+48=6:4+64=6:3+96=3:2",
        ),
    ):
        monkeypatch.setenv(k, v)
        monkeypatch.delitem(vars(mk_envs), k, raising=False)

    max_groups = 65536
    # Default-OFF check (B96_FAST=0, B128_HC_DECODE_SAFE=0): exact v41_ro behavior
    for flag_off in (
        "VLLM_TPU_MK_WHOLESTEP_B96_FAST",
        "VLLM_TPU_B128_HC_DECODE_SAFE",
    ):
        monkeypatch.delenv(flag_off, raising=False)
        monkeypatch.delitem(vars(mk_envs), flag_off, raising=False)
    assert wsc.wholestep_tiles(64, max_groups=max_groups).hier == 1

    monkeypatch.setenv("VLLM_TPU_MK_WHOLESTEP_B96_FAST", "1")
    monkeypatch.delitem(
        vars(mk_envs), "VLLM_TPU_MK_WHOLESTEP_B96_FAST", raising=False
    )
    for b_rows in (4, 8, 16, 32, 48, 64, 96):
        tiles_b = wsc.wholestep_tiles(b_rows, max_groups=max_groups)
        if b_rows >= 48:
            assert tiles_b.vmem_mib == 64
            assert tiles_b.hier != 1, (b_rows, tiles_b.hier)
        else:
            assert tiles_b.hier == 1, (b_rows, tiles_b.hier)

    g_full = Qwen38Geometry()
    pps = max_groups * 4 // (512 * 4)
    for b_rows in (64, 96):
        opts_b = wsc.indexed_options(b_rows)
        tiles_b = dataclasses.replace(
            wsc.wholestep_tiles(b_rows, max_groups=max_groups), ebank=2 << 20
        )
        sp_b = wholestep_spec(
            g_full,
            8,
            L=45,
            first="qsa",
            pool_gdn=True,
            qsa=dict(budget=512),
            step=True,
            indexed=dict(
                max_groups=max_groups,
                pages_per_seq=pps,
                carrier="fp8",
                n_layers=12,
                l47_sink=True,
                **opts_b,
            ),
            hc_fp8=True,
            hc_moe_fused=True,
            hc_mixer_fused=True,
        )
        ex_b = ExecSpec(R=8, B=b_rows, T=4, ctx=128, interpret=False, tiles=tiles_b)
        cp_b, _ = build_scratch(sp_b, ex_b)
        assert cp_b.vmem_bytes <= 64 * (1 << 20), (b_rows, cp_b.vmem_bytes)

    # Verify MXFP4 still honors explicit VLLM_TPU_MK_HIER=1 when requested
    monkeypatch.setattr(
        wsc, "moe_weight_dtypes", lambda: {"e13": "fp4", "e2": "fp4"}
    )
    assert wsc.wholestep_tiles(64, max_groups=max_groups).hier == 1
