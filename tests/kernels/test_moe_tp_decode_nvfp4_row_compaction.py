# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Row-compaction levers of the NVFP4 W4A8 decode MoE op (CPU only).

Covers the compact schedule (``compact``, ``TPU_MOE_TP_DECODE_NVFP4_COMPACT``):
``_kernel`` executed on CPU with fake refs and DMAs (as
``test_cpu_kernel_fast_vs_slow_bitwise_and_dma_invariants``) against the dense
schedule at every row bucket up to 192 rows, checking the owner accumulator
and the output bit for bit. An MXU dot row depends on its own LHS row only;
XLA:CPU's FP8 dot does not honour that across row counts (it splits K
differently for 8..48 rows), so the bitwise checks run the kernels' matmuls
exactly (f64 products and sums of FP8 values are exact) or as 8-row XLA:CPU
dots. Lanes are EP2xTP4-, EP4xTP4- and EP16-style, with uniform / sparse /
hot-expert / clustered / tail / remote-only / padded / tied routing plus
"warm" ones (slab rows past the straight-line ones; experts routed more than
32 rows, which take the dense pass); also its slot table, its TPU 7x
lowering, the op body's dispatch and the env flags.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from tests.kernels.test_moe_tp_decode_nvfp4 import (
    BF16,
    F32,
    FP4,
    FP8,
    N_RANKS,
    ROUTED_SCALE,
    _load_precedence_modules,
    _tpu7x,
)
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel_impl,
)


def _patch_tpu7x(monkeypatch):
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info

    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", lambda: info)


def _dispatch_harness(monkeypatch, inter: int = 256):
    """The NVFP4 op body with spies on its three paths (as
    ``test_m80_m96_tpu7x_lowering_and_pad_rows_dispatch``). ``run.compact``
    holds whether the last kernel call asked for the compact schedule. inter:
    the rank's intermediate size (512: one expert per ring slot, as the compact
    schedule needs)."""
    pm = _load_precedence_modules(monkeypatch)
    _patch_tpu7x(monkeypatch)
    calls: list[tuple[str, int]] = []
    schedule_calls: list[bool] = []

    def _spy_decode(x_in, _sc, _b, n_valid, *_rest, **_kw):
        m = int(x_in.shape[0])
        calls.append(("decode", m))
        schedule_calls.append(bool(_kw.get("compact", False)))
        rows_iota = jnp.arange(m, dtype=jnp.int32)[:, None]
        vals = jnp.where(
            rows_iota < n_valid, (rows_iota + 1).astype(BF16), jnp.zeros((m, 1), BF16)
        )
        return jnp.broadcast_to(vals, x_in.shape)

    def _spy_tp_chain(x_in, *_a, **_k):
        calls.append(("tp_chain", int(x_in.shape[0])))
        return jnp.full_like(x_in, 2.0)

    def _spy_prefill(x_in, *_a, **_k):
        calls.append(("prefill", int(x_in.shape[0])))
        return jnp.full_like(x_in, 9.0)

    monkeypatch.setattr(pm.adapter.kernel, "moe_tp_decode_nvfp4", _spy_decode)
    monkeypatch.setattr(pm.fp8_decode, "_tp_chain", _spy_tp_chain)
    monkeypatch.setattr(pm.adapter, "_prefill_chain", _spy_prefill)
    weights = (
        jnp.zeros((16, 2048, 2 * inter), FP4),
        jnp.zeros((16, inter, 2048), FP4),
        jnp.ones((16, 4, 1, 2 * inter), F32),
        jnp.ones((16, 1, 1, 2048), F32),
        jnp.zeros((2048, 256), FP8),
        jnp.ones((256,), F32),
        jnp.zeros((128, 2048), FP8),
        jnp.ones((2048,), F32),
    )

    def run(
        n_tok: int,
        *,
        pad_rows: bool = False,
        rows_above_64: bool = False,
        pad_tail: int = 0,
        compact: bool = False,
        compact_min_rows: int = 64,
    ):
        body = pm.adapter._op_body(
            pm.adapter._OpStatics(
                topk=4,
                routed_scale=ROUTED_SCALE,
                activation="silu",
                use_sparse_core=False,
                onehot_threshold=0,
                pad_rows=pad_rows,
                prefill_above=envs.bucket_gate_edge(512),
                prefill_act_mode="w4a8",
                rows_above_64=rows_above_64,
                compact=compact,
                compact_min_rows=compact_min_rows,
            ),
            n_ranks=N_RANKS,
            axis="d",
        )
        pmask = np.zeros((max(n_tok, 128),), dtype=bool)
        if pad_tail:
            pmask[n_tok - pad_tail : n_tok] = True
        ops = (
            jnp.zeros((n_tok, 2048), BF16),
            jnp.zeros((n_tok, 16), F32),
            jnp.zeros((16,), F32),
            jnp.asarray(pmask),
            *weights,
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((1, 1), jnp.int32),
        )
        calls.clear()
        schedule_calls.clear()
        out = jax.vmap(body, axis_name="d")(*(jnp.stack([a, a]) for a in ops))
        assert out.shape == (2, n_tok, 2048)
        assert len(calls) == 1
        run.compact = schedule_calls[-1] if schedule_calls else False
        return calls[0], np.asarray(out[0], dtype=np.float32)

    run.compact = False
    return run


# ---------------------------------------------------------------------------
# _kernel on CPU, bit for bit against the dense schedule
# ---------------------------------------------------------------------------

_E_PAD = 128
_FS = 128


def _pack_fp4_u32(arr: np.ndarray) -> np.ndarray:
    """FP4 ``[..., K, N]`` -> uint32 ``[..., K / 8, N]`` (8 K-rows per word,
    the kernel's HBM view of its routed weights)."""
    a = jnp.asarray(arr, FP4)
    *lead, rows, cols = a.shape
    return np.asarray(
        lax.bitcast_convert_type(
            a.reshape(*lead, rows // 8, 8, cols).swapaxes(-2, -1), jnp.uint32
        )
    )


def _unpack_u32_fp4(u32: Any) -> jax.Array:
    u = jnp.asarray(u32, jnp.uint32)
    rows, cols = u.shape
    return lax.bitcast_convert_type(u, FP4).swapaxes(-2, -1).reshape(rows * 8, cols)


def _norm_idx(idx: Any) -> Any:
    if idx is Ellipsis:
        return slice(None)
    if not isinstance(idx, tuple):
        idx = (idx,)
    out: list[Any] = []
    for it in idx:
        if isinstance(it, pl.Slice):
            start = int(np.asarray(it.start))
            out.append(slice(start, start + int(np.asarray(it.size))))
        elif isinstance(it, slice) or it is Ellipsis:
            out.append(it)
        else:
            out.append(int(np.asarray(it)))
    return tuple(out)


class _FakeRef:
    """A numpy-backed kernel ref; ``.at`` views share the buffer."""

    def __init__(self, buf: np.ndarray):
        self._buf = buf

    @property
    def shape(self) -> tuple[int, ...]:
        return self._buf.shape

    @property
    def dtype(self) -> Any:
        return self._buf.dtype

    @property
    def at(self) -> Any:
        parent = self

        class _At:
            def __getitem__(self, sub: Any) -> "_FakeRef":
                return _FakeRef(parent._buf[_norm_idx(sub)])

        return _At()

    def __getitem__(self, sub: Any) -> jax.Array:
        return jnp.asarray(self._buf[_norm_idx(sub)])

    def __setitem__(self, sub: Any, val: Any) -> None:
        self._buf[_norm_idx(sub)] = np.asarray(val, dtype=self.dtype)

    def bitcast(self, target_dtype: Any) -> "_FakeRef":
        assert target_dtype == jnp.uint32
        return _FakeRef(_pack_fp4_u32(self._buf))


class _FakeSem:
    def __init__(self, shape: tuple[int, ...]):
        self.pending: dict[tuple[Any, ...], list[Any]] = {}
        self.shape = shape
        self.routed_dmas = 0

    @property
    def at(self) -> Any:
        parent = self

        class _At:
            def __getitem__(self, sub: Any) -> tuple["_FakeSem", tuple[Any, ...]]:
                return parent, _norm_idx(sub)

        return _At()


class _FakeCopy:
    def __init__(self, src: _FakeRef, dst: _FakeRef, sem_slot: Any):
        self.src, self.dst = src, dst
        self.sem, self.key = sem_slot

    def start(self) -> None:
        queue = self.sem.pending.setdefault(self.key, [])
        assert not queue, f"double start on busy semaphore {self.key}"
        queue.append((self.dst._buf, np.array(self.src._buf, copy=True)))
        if len(self.sem.shape) == 2:
            self.sem.routed_dmas += 1

    def wait(self) -> None:
        queue = self.sem.pending.get(self.key, [])
        assert len(queue) == 1, f"wait on unstarted semaphore {self.key}"
        dst, payload = queue.pop(0)
        dst[...] = payload


def _fake_fori_loop(lo: Any, hi: Any, body: Any, init: Any) -> Any:
    carry = init
    for step in range(int(np.asarray(lo)), int(np.asarray(hi))):
        carry = body(jnp.int32(step), carry)
    return carry


def _fake_epilogue(spec, rank, n_valid, partial, out_ref, scr) -> None:
    del spec, rank, scr
    arr = np.array(partial.astype(BF16), copy=True)
    arr[int(np.asarray(n_valid)) :] = 0
    out_ref[...] = arr


def _fake_epilogue_staged(spec, rank, n_valid, out_ref, scr) -> None:
    """The compact schedule stages its partial in out_ref itself (rows >=
    n_valid +0), which is what _fake_epilogue writes: nothing left to do."""
    del spec, rank, n_valid, out_ref, scr


class _JnpWithMatmul:
    """``jax.numpy`` for the kernel module, with its matmul replaced and every
    matmul's ``(rows, K, N)`` logged."""

    def __init__(self, matmul: Any, log: list[tuple[int, int, int]]):
        self._matmul, self._log = matmul, log

    def __getattr__(self, name: str) -> Any:
        return getattr(jnp, name)

    def matmul(self, a, b, preferred_element_type=None):
        assert preferred_element_type == jnp.float32
        self._log.append((int(a.shape[0]), int(a.shape[1]), int(b.shape[1])))
        return self._matmul(a, b)


def _exact_matmul(a, b):
    """FP8 x FP8 -> f32 with one rounding: every FP8 value is k * 2^-9 with
    |k| < 2^18, so the f64 products and their sums over K <= 512 are exact
    in any order, and each output element depends on its own LHS row only."""
    a64 = np.asarray(a.astype(jnp.float32), np.float64)
    b64 = np.asarray(b.astype(jnp.float32), np.float64)
    return jnp.asarray((a64 @ b64).astype(np.float32))


def _row_chunked_matmul(a, b):
    """XLA:CPU's FP8 dot, run on 8 rows at a time (its rounding depends on
    the row count, not on the rows)."""
    return jnp.concatenate(
        [
            jnp.matmul(a[r : r + 8], b, preferred_element_type=jnp.float32)
            for r in range(0, a.shape[0], 8)
        ],
        axis=0,
    )


@pytest.fixture
def cpu_kernel(monkeypatch):
    """Patch Pallas/TPU primitives so ``_kernel`` runs eagerly on CPU with
    fake refs and DMAs; returns ``use_matmul(fn) -> log``."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    orig_bitcast = pltpu.bitcast
    monkeypatch.setattr(
        pl, "when", lambda cond: lambda fn: fn() if bool(np.asarray(cond)) else None
    )
    monkeypatch.setattr(lax, "fori_loop", _fake_fori_loop)
    monkeypatch.setattr(
        pltpu, "make_async_copy", lambda src, dst, sem: _FakeCopy(src, dst, sem)
    )
    monkeypatch.setattr(
        pltpu,
        "bitcast",
        lambda x, dt: _unpack_u32_fp4(x) if dt == FP4 else orig_bitcast(x, dt),
    )
    monkeypatch.setattr(all_reduce, "prologue", lambda spec: None)
    monkeypatch.setattr(all_reduce, "epilogue", _fake_epilogue)
    monkeypatch.setattr(all_reduce, "epilogue_staged", _fake_epilogue_staged)

    def use_matmul(fn: Any) -> list[tuple[int, int, int]]:
        log: list[tuple[int, int, int]] = []
        monkeypatch.setattr(nvfp4_kernel_impl, "jnp", _JnpWithMatmul(fn, log))
        return log

    return use_matmul


# TP8-style lanes (I = 256, two experts per ring slot) and EP2xTP4-style lanes
# (I = 512, one expert per slot, half the routed experts on the other group).
# 128 experts with top-4 give each expert ~M / 32 routed rows, as GLM-5.2's
# 256 experts with top-8 do, and every row 4 additions per owner element, so
# a change in their order changes the bits.
_RG_CFGS = {
    "tp8": dict(h=512, i=256, el=128, e=128, e0=0, b2=1, topk=4),
    "ep2tp4": dict(h=512, i=512, el=64, e=128, e0=64, b2=1, topk=4),
    "ep2tp4_b256": dict(h=1024, i=512, el=64, e=128, e0=0, b2=2, topk=4),
    "tp8_h1024": dict(h=1024, i=256, el=128, e=128, e0=0, b2=1, topk=4),
    # compact (one expert per slot): EP4xTP4-style (a quarter of the routed
    # experts local, at a middle offset) and EP16-style (I = 1024, 8 local
    # experts at the top of the range, two w2 blocks).
    "ep4tp4": dict(h=1024, i=512, el=32, e=128, e0=64, b2=1, topk=4),
    "ep16": dict(h=1024, i=1024, el=8, e=128, e0=120, b2=2, topk=4),
}


def _rg_weights(cfg: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    h, i, el, b2 = cfg["h"], cfg["i"], cfg["el"], cfg["b2"]
    b13 = h // 512

    def fp(shape, dtype, scale):
        arr = rng.standard_normal(shape).astype(np.float32) * scale
        return np.array(jnp.asarray(arr, dtype), copy=True)

    def pos(shape, scale):
        return (np.abs(rng.standard_normal(shape)) * scale + 0.01).astype(np.float32)

    return dict(
        w1=fp((el, h, 2 * i), FP4, 2.0),
        w2=fp((el, i, h), FP4, 2.0),
        s1=pos((el, b13, 1, 2 * i), 0.02),
        s2=pos((el, b2, 1, h), 0.02),
        sw13=fp((h, 2 * _FS), FP8, 0.3),
        ss13=pos((1, 2 * _FS), 0.05),
        sw2=fp((_FS, h), FP8, 0.3),
        ss2=pos((1, h), 0.05),
    )


def _rg_routing(cfg: dict, m: int, mode: str, nv: int, seed: int):
    """``(x bf16 [m, h], scores [m, e_pad], bias [1, e_pad])``; rows >= nv
    carry NaN activations and scores (padding)."""
    rng = np.random.default_rng(seed)
    h, e, el, e0, topk = cfg["h"], cfg["e"], cfg["el"], cfg["e0"], cfg["topk"]
    local = np.arange(e0, e0 + el)
    remote = np.setdiff1d(np.arange(e), local)
    scores = np.full((m, e), 0.01, np.float32)
    bias = np.zeros((e,), np.float32)
    hi = np.linspace(0.95, 0.75, topk, dtype=np.float32)

    def pick(r: int, cols: Any) -> None:
        scores[r, np.asarray(cols)] = hi[: len(cols)]

    if mode == "uniform":
        scores = (1.0 / (1.0 + np.exp(-rng.standard_normal((m, e))))).astype(np.float32)
        bias = rng.uniform(-0.05, 0.05, e).astype(np.float32)
    elif mode == "hot":
        # One local expert takes every valid row: its rows span every group.
        rest = np.setdiff1d(np.arange(e), [local[3]])
        for r in range(nv):
            pick(r, [local[3], *rng.choice(rest, topk - 1, replace=False)])
    elif mode == "clustered":
        # Each local expert's rows sit in one 8-row group.
        for r in range(nv):
            pick(r, local[(topk * (r // 8) + np.arange(topk)) % el])
    elif mode == "adjacent":
        # Each row picks topk consecutive local experts: with every expert
        # active, both lanes of a ring slot share its rows.
        for r in range(nv):
            pick(r, local[(topk * (r % (el // topk)) + np.arange(topk)) % el])
    elif mode == "tail":
        # Five active local experts (an odd count: a tail lane at g = 2).
        pool = local[[1, 4, 9, 16, 25]]
        for r in range(nv):
            pick(r, np.roll(pool, r)[:topk])
    elif mode == "remote_only":
        for r in range(nv):
            pick(r, rng.choice(remote, topk, replace=False))
    elif mode == "ties":
        scores = (rng.integers(0, 4, size=(m, e)) / 4.0).astype(np.float32)
    elif mode == "warm":
        # Three local experts take a third of the valid rows each (~m / 3
        # rows: compact slab rows past the straight-line ones, or more than
        # the slab holds), the rest random.
        rest = np.setdiff1d(np.arange(e), local[:3])
        for r in range(nv):
            pick(r, [local[r % 3], *rng.choice(rest, topk - 1, replace=False)])
    else:
        raise ValueError(mode)
    x = rng.standard_normal((m, h)).astype(np.float32)
    x[nv:] = np.nan
    scores[nv:] = np.nan
    x_bf16 = np.array(jnp.asarray(x, BF16), copy=True)
    scores_pad = np.pad(scores, ((0, 0), (0, _E_PAD - e)))
    bias_pad = np.pad(bias, (0, _E_PAD - e), constant_values=-np.inf).reshape(1, _E_PAD)
    return x_bf16, scores_pad, bias_pad


def _run_cpu_kernel(
    cfg,
    weights,
    routing,
    m,
    nv,
    *,
    fast,
    w2_n_chunk,
    compact=False,
    compact_rows=nvfp4_kernel_impl._COMPACT_ROWS,
):
    """One rank's ``_kernel`` on CPU: (out bf16, owner f32 [m, h], routed DMAs).
    Scratch the kernel must overwrite before reading starts as NaN (or -7)."""
    h, i, el, b2, topk = cfg["h"], cfg["i"], cfg["el"], cfg["b2"], cfg["topk"]
    b13 = h // 512
    g = kernel.group_size(i, el)
    nb = nvfp4_kernel_impl._NUM_BUFFERS
    rows = m + 8 if compact else m
    owner_rows = (
        m + nvfp4_kernel_impl.compact_fixed_rows(m, compact_rows) if compact else rows
    )
    x_bf16, scores_pad, bias_pad = routing
    out = np.array(jnp.full((m, h), -1.0, dtype=BF16), copy=True)
    owner = np.full((owner_rows, h), np.nan, np.float32)
    ring_sem = _FakeSem((nb, 4 * g))
    shared_sem, hit_sem = _FakeSem((4,)), _FakeSem((1,))
    hit_rows = 4 if fast else 1
    sched = []
    sched_sem = _FakeSem((1,))
    if compact:
        r_slab = compact_rows
        tab_slots = nvfp4_kernel_impl._COMPACT_ROWS
        tab = (tab_slots + 1, nvfp4_kernel_impl._compact_table_width(el, 128))
        sched = [
            _FakeRef(np.array(jnp.zeros((m, h), FP8), copy=True)),
            _FakeRef(np.full(tab, -7, np.int32)),
            _FakeRef(np.full(tab, -7, np.int32)),
            sched_sem,
            _FakeRef(np.full((r_slab, h), np.nan, np.float32)),
            _FakeRef(np.full((r_slab, 128), np.nan, np.float32)),
            _FakeRef(np.full((r_slab, _E_PAD), np.nan, np.float32)),
            _FakeRef(np.full((r_slab, h), np.nan, np.float32)),
        ]
        xq = np.full((rows, h), np.nan, np.float32)
        xs = np.full((rows, 128), np.nan, np.float32)
    else:
        xq = np.array(jnp.zeros((m, h), FP8), copy=True)
        xs = np.full((b13, rows, 128), np.nan, np.float32)
    nvfp4_kernel_impl._kernel(
        _FakeRef(np.array([nv, 0, cfg["e0"]], np.int32)),
        _FakeRef(x_bf16),
        _FakeRef(scores_pad),
        _FakeRef(bias_pad),
        _FakeRef(weights["w1"]),
        _FakeRef(weights["w2"]),
        _FakeRef(weights["s1"]),
        _FakeRef(weights["s2"]),
        _FakeRef(weights["sw13"]),
        _FakeRef(weights["ss13"]),
        _FakeRef(weights["sw2"]),
        _FakeRef(weights["ss2"]),
        _FakeRef(out),
        _FakeRef(np.zeros((nb, h // 8, g * 2 * i), np.uint32)),
        _FakeRef(np.zeros((nb, g, i // 8, h), np.uint32)),
        _FakeRef(np.zeros((nb, b13, 1, g * 2 * i), np.float32)),
        _FakeRef(np.zeros((nb, g, b2, 1, h), np.float32)),
        _FakeRef(np.array(jnp.zeros((h, 2 * _FS), FP8), copy=True)),
        _FakeRef(np.zeros((1, 2 * _FS), np.float32)),
        _FakeRef(np.array(jnp.zeros((_FS, h), FP8), copy=True)),
        _FakeRef(np.zeros((1, h), np.float32)),
        _FakeRef(xq),
        _FakeRef(xs),
        _FakeRef(owner),
        _FakeRef(np.zeros((m, h), np.float32)),
        _FakeRef(np.full((rows, _E_PAD), np.nan, np.float32)),
        _FakeRef(np.zeros((hit_rows, _E_PAD), np.int32)),
        _FakeRef(np.zeros((hit_rows, _E_PAD), np.int32)),
        _FakeRef(np.zeros((max(1, ((el + g - 1) // g) * g),), np.int32)),
        ring_sem,
        shared_sem,
        hit_sem,
        *sched,
        local_experts=el,
        group=g,
        bk2=i // b2,
        topk=topk,
        routed_scale=ROUTED_SCALE,
        ar_spec=all_reduce.make_spec(2, m, h),  # the all-reduce is faked
        fast=fast,
        w2_n_chunk=w2_n_chunk,
        compact=compact,
    )
    for sem in (ring_sem, shared_sem, hit_sem, sched_sem):
        for key, queue in sem.pending.items():
            assert not queue, f"unwaited DMA on {key}"
    return out, owner[:m], ring_sem.routed_dmas


def _cp_parity(
    cpu_kernel,
    cfg_name,
    m,
    mode,
    *,
    nv=None,
    fast=True,
    w2_n_chunk=256,
    compact_rows=nvfp4_kernel_impl._COMPACT_ROWS,
    matmul=_exact_matmul,
    seed=0,
):
    """Dense vs compact on one case: identical owner and output bits and ring
    DMAs; returns the two matmul logs."""
    cfg = _RG_CFGS[cfg_name]
    nv = m - 3 if nv is None else nv
    weights = _rg_weights(cfg, seed)
    routing = _rg_routing(cfg, m, mode, nv, seed + 1)
    logs, results = [], []
    for compact in (False, True):
        logs.append(cpu_kernel(matmul))
        results.append(
            _run_cpu_kernel(
                cfg,
                weights,
                routing,
                m,
                nv,
                fast=fast,
                w2_n_chunk=w2_n_chunk,
                compact=compact,
                compact_rows=compact_rows,
            )
        )
    (out_d, own_d, dma_d), (out_c, own_c, dma_c) = results
    assert dma_d == dma_c
    assert not np.isnan(own_d).any()
    np.testing.assert_array_equal(own_c.view(np.uint32), own_d.view(np.uint32))
    np.testing.assert_array_equal(out_c.view(np.uint16), out_d.view(np.uint16))
    assert np.all(out_d[nv:].view(np.uint16) == 0)
    return logs


def _lhs_rows(log: list[tuple[int, int, int]]) -> int:
    """Rows x K x N summed over the matmuls (MXU work in multiply-adds)."""
    return sum(r * k * n for r, k, n in log)


GLM52_TP8 = dict(h=6144, e=256, i=256, fs=256, topk=8, b13=512, b2=256, ep=1)
GLM52_EP2TP4 = dict(h=6144, e=256, i=512, fs=256, topk=8, b13=512, b2=512, ep=2)


def _glm_shapes(m: int, cfg: dict):
    sds = jax.ShapeDtypeStruct
    h, i, fs, e = cfg["h"], cfg["i"], cfg["fs"], cfg["e"]
    el = e // cfg["ep"]
    return (
        sds((m, h), BF16),
        sds((m, e), F32),
        sds((e,), F32),
        sds((el, h, 2 * i), FP4),
        sds((el, i, h), FP4),
        sds((el, h // cfg["b13"], 1, 2 * i), F32),
        sds((el, i // cfg["b2"], 1, h), F32),
        sds((h, 2 * fs), FP8),
        sds((2 * fs,), F32),
        sds((fs, h), FP8),
        sds((h,), F32),
    )


# ---------------------------------------------------------------------------
# Compact schedule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [16, 32, 48, 64, 96, 128, 160, 192])
@pytest.mark.parametrize("cfg_name", ["ep2tp4", "ep4tp4", "ep16"])
def test_compact_bitwise_vs_dense_every_bucket(cpu_kernel, cfg_name, m):
    """Uniform routing with 3 NaN padded rows at every row bucket up to 192:
    same owner and output bits; every slab matmul is 32 rows,
    one gate_up and one down chain per active expert (as the dense schedule),
    and from 64 rows strictly less matmul work than the dense schedule."""
    log_d, log_c = _cp_parity(cpu_kernel, cfg_name, m, "uniform", seed=m)
    assert {r for r, _, _ in log_c} <= {nvfp4_kernel_impl._COMPACT_ROWS}
    assert len(log_c) == len(log_d)
    if m >= 64:
        assert _lhs_rows(log_c) < _lhs_rows(log_d)


@pytest.mark.parametrize(
    "cfg_name, m, mode",
    [
        ("ep2tp4", 48, "hot"),
        ("ep4tp4", 192, "hot"),
        ("ep2tp4", 64, "warm"),
        ("ep4tp4", 96, "warm"),
        ("ep4tp4", 128, "warm"),
        ("ep16", 192, "warm"),
        ("ep2tp4", 96, "clustered"),
        ("ep4tp4", 160, "adjacent"),
        ("ep4tp4", 80, "tail"),
        ("ep2tp4", 96, "remote_only"),
        ("ep4tp4", 64, "ties"),
        ("ep2tp4_b256", 80, "uniform"),
        ("ep16", 112, "hot"),
    ],
)
def test_compact_bitwise_vs_dense_skewed_routing(cpu_kernel, cfg_name, m, mode):
    """An expert routed more rows than the slab holds (its dense pass), slab
    rows past the straight-line ones (the gather and scatter loops), experts
    confined to one group, an odd active count, no local expert at all, tied
    scores, b2 = 2: same bits."""
    _cp_parity(cpu_kernel, cfg_name, m, mode, seed=7 * m)


@pytest.mark.parametrize("nv", [0, 1, 96])
def test_compact_bitwise_vs_dense_valid_rows(cpu_kernel, nv):
    """No valid row, one valid row, and every row valid."""
    _cp_parity(cpu_kernel, "ep4tp4", 96, "uniform", nv=nv, seed=nv)


def test_compact_bitwise_vs_dense_slow_schedule_and_chunks(cpu_kernel):
    """fast=False (conditional refills), with and without slab tails, and
    w2_n_chunk = h (one output chunk)."""
    _cp_parity(cpu_kernel, "ep4tp4", 96, "uniform", fast=False, seed=3)
    _cp_parity(cpu_kernel, "ep2tp4", 64, "warm", fast=False, seed=4)
    _cp_parity(cpu_kernel, "ep4tp4", 128, "warm", w2_n_chunk=1024, seed=5)


@pytest.mark.parametrize("cfg_name, m", [("ep2tp4", 64), ("ep4tp4", 192)])
def test_compact_bitwise_vs_dense_xla_cpu_dots(cpu_kernel, cfg_name, m):
    """XLA:CPU's own FP8 dot, run 8 rows at a time in both schedules."""
    _cp_parity(cpu_kernel, cfg_name, m, "uniform", matmul=_row_chunked_matmul, seed=5)


def test_compact_dense_pass_geometry(cpu_kernel):
    """A hot expert (routed more rows than the slab holds) gets one dense
    pass over all m rows beside its empty slab pass; the other experts keep
    32-row slabs."""
    log_d, log_c = _cp_parity(cpu_kernel, "ep4tp4", 64, "hot", seed=22)
    cfg = _RG_CFGS["ep4tp4"]
    per_expert = cfg["h"] // 512 + cfg["b2"] * (cfg["h"] // 256)
    assert {r for r, _, _ in log_c} == {nvfp4_kernel_impl._COMPACT_ROWS, 64}
    assert sum(r == 64 for r, _, _ in log_c) == per_expert
    assert len(log_c) == len(log_d) + per_expert


def test_compact_slot_table():
    """_store_slot_table against a numpy reference: every local expert's
    routed rows (NaN weights count) ascending, the dummy row m after them,
    the full count (also above the slab's 32 rows) in the last row, nothing
    for lanes past the local experts."""
    rng = np.random.default_rng(0)
    r = nvfp4_kernel_impl._COMPACT_ROWS
    for m, e_pad, local, e0 in (
        (16, 128, 32, 64),
        (192, 256, 64, 128),
        (48, 128, 8, 120),
    ):
        wtab = np.where(
            rng.random((m, e_pad)) < 0.1, rng.random((m, e_pad)), 0.0
        ).astype(np.float32)
        wtab[3, e0 + 1] = np.nan
        wtab[:, e0 + 2] = 0.5
        w = nvfp4_kernel_impl._compact_table_width(local, 128)
        tab = _FakeRef(np.full((r + 1, w), -7, np.int32))
        nvfp4_kernel_impl._store_slot_table(
            jnp.asarray(wtab), jnp.int32(e0), local, tab
        )
        got = np.asarray(tab[...])
        for e in range(w):
            hit = (wtab[:, e0 + e] != 0) if e < local else np.zeros(m, bool)
            rows = np.nonzero(hit)[0]
            assert got[r, e] == len(rows), (m, e)
            want = [*rows[:r].tolist(), *[m] * (r - min(len(rows), r))]
            assert got[:r, e].tolist() == want, (m, e)


def test_compact_tpu7x_lowering(monkeypatch):
    """The compact kernel lowers for TPU 7x at GLM-5.2 EP2xTP4 shapes, named
    -cp, and refuses layers with two experts per ring slot."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    P = jax.sharding.PartitionSpec
    specs = (P("d"), P("d"), P(), P("d"), P("d"), P("d")) + (P("d"),) * 8
    for m in (64, 128):
        shapes = _glm_shapes(m, GLM52_EP2TP4)
        args = (
            *shapes[:3],
            sds((1,), jnp.int32),
            sds((1, 1), jnp.int32),
            sds((1, 1), jnp.int32),
            *shapes[3:],
        )

        def body(x, s, b, nv, r, e0, *ws):
            return kernel.moe_tp_decode_nvfp4(
                x,
                s,
                b,
                nv[0],
                r.reshape(()),
                *ws,
                e0.reshape(()),
                routed_scale=ROUTED_SCALE,
                topk=8,
                n_ranks=N_RANKS,
                fast=True,
                hbm_operands=True,
                compact=True,
            )

        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
        assert "tpu_custom_call" in hlo
        assert f"-m_{m}-" in hlo and "-fast-cp" in hlo
    with pytest.raises(ValueError, match="one expert per ring slot"):
        jax.eval_shape(
            functools.partial(
                kernel.moe_tp_decode_nvfp4,
                routed_scale=ROUTED_SCALE,
                topk=8,
                n_ranks=N_RANKS,
                compact=True,
            ),
            *_glm_shapes(64, GLM52_TP8)[:3],
            sds((), jnp.int32),
            sds((), jnp.int32),
            *_glm_shapes(64, GLM52_TP8)[3:],
        )


def test_compact_op_body_dispatch(monkeypatch):
    """With one expert per slot the op body asks for the compact schedule from
    its minimum row count (padded counts included), and for the dense one below
    it or with it off."""
    run = _dispatch_harness(monkeypatch, inter=512)
    for n_tok, cp in ((16, False), (48, False), (64, True)):
        assert run(n_tok, compact=True)[0] == ("decode", n_tok)
        assert run.compact is cp, n_tok
    run(96, compact=True)
    assert run.compact
    run(96, compact=False)
    assert not run.compact
    run(48, compact=True, compact_min_rows=48)
    assert run.compact
    assert run(40, pad_rows=True, compact=True, compact_min_rows=48)[0] == (
        "decode",
        48,
    )
    assert run.compact


def test_compact_op_body_two_experts_per_slot(monkeypatch):
    """Two experts per ring slot (I = 256): never compact."""
    run = _dispatch_harness(monkeypatch, inter=256)
    run(64, compact=True)
    assert not run.compact


@pytest.mark.parametrize(
    "flag, min_rows, want",
    [("", "", (False, 64)), ("1", "", (True, 64)), ("1", "96", (True, 96))],
)
def test_compact_env(monkeypatch, flag, min_rows, want):
    """Env parsing."""
    env: Any = envs
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT", flag)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", min_rows)
    parsed = (
        env.TPU_MOE_TP_DECODE_NVFP4_COMPACT,
        env.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS,
    )
    assert parsed == want
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", "-1")
    with pytest.raises(ValueError, match="COMPACT_MIN_ROWS"):
        _ = env.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS


@pytest.mark.parametrize(
    "cfg_name, m, mode, fast, w2_n_chunk",
    [
        ("ep2tp4", 64, "uniform", True, 256),
        ("ep2tp4", 64, "warm", True, 256),
        ("ep4tp4", 96, "warm", True, 256),
        ("ep2tp4", 112, "uniform", True, 256),
        ("ep4tp4", 112, "hot", True, 256),
        ("ep2tp4", 96, "warm", True, 1024),
        ("ep4tp4", 64, "warm", False, 256),
        ("ep2tp4", 96, "remote_only", True, 256),
    ],
)
def test_compact16_bitwise_vs_dense(cpu_kernel, cfg_name, m, mode, fast, w2_n_chunk):
    """compact_rows=16 matches the dense schedule bit for bit across cold
    (<= 16 rows), warm (17..32 rows -> second_slab_pass), hot (> 32 rows ->
    dense_pass), m=112 (fixed_rows=8), w2_n_chunk=1024, and fast=False."""
    _cp_parity(
        cpu_kernel,
        cfg_name,
        m,
        mode,
        fast=fast,
        w2_n_chunk=w2_n_chunk,
        compact_rows=16,
        seed=13 * m + (1 if fast else 2),
    )


def test_compact16_second_slab_and_dense_pass_geometry(cpu_kernel):
    """Under compact_rows=16:
    - warm routing at m=96 (3 experts with 31 rows each, 17..32) triggers
      second_slab_pass (16-row matmuls) and zero m-row dense passes;
    - hot routing at m=64 (1 expert with 61 > 32 rows) triggers one m-row
      dense pass beside 16-row slabs."""
    log_d_w, log_c_w = _cp_parity(
        cpu_kernel, "ep4tp4", 96, "warm", compact_rows=16, seed=31
    )
    cfg = _RG_CFGS["ep4tp4"]
    per_expert = cfg["h"] // 512 + cfg["b2"] * (cfg["h"] // 256)
    assert {r for r, _, _ in log_c_w} == {16}
    assert len(log_c_w) == len(log_d_w) + 3 * per_expert

    log_d_h, log_c_h = _cp_parity(
        cpu_kernel, "ep4tp4", 64, "hot", compact_rows=16, seed=22
    )
    assert {r for r, _, _ in log_c_h} == {16, 64}
    assert sum(r == 64 for r, _, _ in log_c_h) == per_expert
    assert len(log_c_h) == len(log_d_h) + per_expert
