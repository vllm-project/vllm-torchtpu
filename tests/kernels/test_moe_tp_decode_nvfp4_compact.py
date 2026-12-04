# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""The compact schedule of moe_tp_decode_nvfp4 (CPU only).

``_kernel`` runs on CPU with fake refs and DMAs (as
``test_cpu_kernel_fast_vs_slow_bitwise_and_dma_invariants``) against the dense
schedule at every row bucket, checking the owner accumulator and the output
bit for bit. An MXU dot row depends on its own LHS row only; XLA:CPU's FP8 dot
does not honour that across row counts, so the bitwise checks run the kernels'
matmuls exactly (f64 products and sums of FP8 values are exact) or as 8-row
XLA:CPU dots. Also its slot table, its TPU 7x lowering, the op body's dispatch
and the env flag.
"""

import contextlib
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
    GLM52_EP2TP4,
    GLM52_TP8,
    N_RANKS,
    ROUTED_SCALE,
    _load_precedence_modules,
    _shapes,
    _tpu7x,
)
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode.kernel import (
    _compact_vector as fp8_compact_vector,
)
from vllm_torchtpu.kernels.experimental.moe_tp_decode.kernel import (
    _route as fp8_route,
)
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel_impl,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

_E_PAD = 128
_FS = 128
_R = nvfp4_kernel_impl._COMPACT_ROWS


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


def _fake_epilogue_staged(
    spec,
    rank,
    n_valid,
    out_ref,
    scr,
    *,
    stage_all=None,
    stage_chunk=None,
    stage_piece=None,
) -> None:
    """The compact schedule stages its partial in out_ref itself (rows >=
    n_valid +0), which is what _fake_epilogue writes: stage it, at once or
    (_STAGE_BY) one column chunk or piece at a time, as a chip-paired path
    does."""
    del rank, scr
    cw = spec.h // spec.n
    if _STAGE_BY[0] == "chunk":
        for t in range(spec.n):
            stage_chunk(jnp.int32(t), spec.m, n_valid)
    elif _STAGE_BY[0] == "piece":
        for t in range(spec.n):
            stage_piece(jnp.int32(t), 0, 256, spec.m, n_valid)
            stage_piece(jnp.int32(t), 256, cw - 256, spec.m, n_valid)
    elif _STAGE_BY[0] == "piece_128":
        # Pieces at 128-column offsets, as fp_pieces = 2 cuts a 768-column chunk.
        for t in range(spec.n):
            stage_piece(jnp.int32(t), 0, 384, spec.m, n_valid)
            stage_piece(jnp.int32(t), 384, cw - 384, spec.m, n_valid)
    else:
        stage_all()


_STAGE_BY = [""]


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


# EP2xTP4-style lanes (I = 512, one expert per ring slot, half the routed
# experts on the other group) and an EP4xTP4-style quarter of them at a middle
# offset. 128 experts with top-4 give each expert ~M / 32 routed rows, as
# GLM-5.2's 256 experts with top-8 do, and every row 4 additions per owner
# element, so a change in their order changes the bits.
_CFGS = {
    "ep2tp4": dict(h=512, i=512, el=64, e=128, e0=64, b2=1, topk=4),
    "ep2tp4_b256": dict(h=1024, i=512, el=64, e=128, e0=0, b2=2, topk=4),
    "ep4tp4": dict(h=1024, i=512, el=32, e=128, e0=64, b2=1, topk=4),
    # Two experts per ring slot (TP8-style, I = 256): dense schedule only.
    "tp8": dict(h=512, i=256, el=128, e=128, e0=0, b2=1, topk=4),
}


def _weights(cfg: dict, seed: int) -> dict:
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


def _routing(cfg: dict, m: int, mode: str, nv: int, seed: int):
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
    elif mode == "warm":
        # Three local experts take every sixth valid row each (m / 6 rows:
        # slab rows past the straight-line ones, or more than the slab holds).
        rest = np.setdiff1d(np.arange(e), local[:3])
        for r in range(nv):
            first = [local[r % 6]] if r % 6 < 3 else []
            pick(r, [*first, *rng.choice(rest, topk - len(first), replace=False)])
    elif mode == "clustered":
        # Each local expert's rows sit in one 8-row group.
        for r in range(nv):
            pick(r, local[(topk * (r // 8) + np.arange(topk)) % el])
    elif mode == "tail":
        # Five active local experts.
        pool = local[[1, 4, 9, 16, 25]]
        for r in range(nv):
            pick(r, np.roll(pool, r)[:topk])
    elif mode == "remote_only":
        for r in range(nv):
            pick(r, rng.choice(remote, topk, replace=False))
    elif mode == "ties":
        scores = (rng.integers(0, 4, size=(m, e)) / 4.0).astype(np.float32)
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
    cfg, weights, routing, m, nv, *, fast, w2_n_chunk, compact, opt=False
):
    """One rank's ``_kernel`` on CPU: (out bf16, owner f32 [m, h], routed DMAs).
    Scratch the kernel must overwrite before reading starts as NaN (or -7)."""
    h, i, el, b2, topk = cfg["h"], cfg["i"], cfg["el"], cfg["b2"], cfg["topk"]
    b13 = h // 512
    g = kernel.group_size(i, el)
    nb = nvfp4_kernel_impl._NUM_BUFFERS
    rows = m + 8 if compact else m
    owner_rows = m + nvfp4_kernel_impl._COMPACT_FIXED_ROWS if compact else m
    x_bf16, scores_pad, bias_pad = routing
    out = np.array(jnp.full((m, h), -1.0, dtype=BF16), copy=True)
    owner = np.full((owner_rows, h), np.nan, np.float32)
    ring_sem = _FakeSem((nb, 4 * g))
    shared_sem, hit_sem, tab_sem = _FakeSem((4,)), _FakeSem((1,)), _FakeSem((1,))
    hit_rows = 4 if fast else 1
    w_loc = nvfp4_kernel_impl._compact_table_width(el, 128)
    wtab_w = w_loc if opt else _E_PAD
    sched = []
    if compact:
        tab = (_R + 1, w_loc)

        def x_buf(r):
            if opt:
                return np.full((r, h // 2), 0xFFFFFFFF, np.uint32)
            return np.full((r, h), np.nan, np.float32)

        sched = [
            _FakeRef(np.full(tab, -7, np.int32)),
            _FakeRef(np.full(tab, -7, np.int32)),
            tab_sem,
            _FakeRef(x_buf(_R)),
            _FakeRef(np.full((_R, 128), np.nan, np.float32)),
            _FakeRef(np.full((_R, wtab_w), np.nan, np.float32)),
            _FakeRef(np.full((_R, h), np.nan, np.float32)),
        ]
        xq = x_buf(rows)
        xs = np.full((rows, 128), np.nan, np.float32)
    else:
        xq = np.array(jnp.zeros((m, h), FP8), copy=True)
        xs = np.full((rows, 128) if opt else (b13, rows, 128), np.nan, np.float32)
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
        _FakeRef(np.array(jnp.zeros((m, h), FP8), copy=True)),
        _FakeRef(xq),
        _FakeRef(xs),
        _FakeRef(owner),
        _FakeRef(np.zeros((m, h), np.float32)),
        _FakeRef(np.full((rows, wtab_w), np.nan, np.float32)),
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
        opt=opt,
    )
    for sem in (ring_sem, shared_sem, hit_sem, tab_sem):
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
    matmul=_exact_matmul,
    seed=0,
    opt=False,
):
    """Dense vs compact on one case (both opt or not): identical owner and
    output bits and ring DMAs; returns the two matmul logs."""
    cfg = _CFGS[cfg_name]
    nv = m - 3 if nv is None else nv
    weights = _weights(cfg, seed)
    routing = _routing(cfg, m, mode, nv, seed + 1)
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
                opt=opt,
            )
        )
    (out_d, own_d, dma_d), (out_c, own_c, dma_c) = results
    assert dma_d == dma_c
    assert not np.isnan(own_d).any()
    np.testing.assert_array_equal(own_c.view(np.uint32), own_d.view(np.uint32))
    np.testing.assert_array_equal(out_c.view(np.uint16), out_d.view(np.uint16))
    assert np.all(out_d[nv:].view(np.uint16) == 0)
    return logs


def _work(log: list[tuple[int, int, int]]) -> int:
    """Rows x K x N summed over the matmuls (MXU work in multiply-adds)."""
    return sum(r * k * n for r, k, n in log)


@pytest.mark.parametrize("m", kernel.ROW_BUCKETS)
@pytest.mark.parametrize("cfg_name", ["ep2tp4", "ep4tp4"])
def test_compact_bitwise_vs_dense_every_bucket(cpu_kernel, cfg_name, m):
    """Uniform routing with 3 NaN padded rows at every row bucket: same owner
    and output bits; every slab matmul has _COMPACT_ROWS rows, one gate_up and
    one down chain per active expert (as the dense schedule), and from 64 rows
    less matmul work than the dense schedule."""
    log_d, log_c = _cp_parity(cpu_kernel, cfg_name, m, "uniform", seed=m)
    assert {r for r, _, _ in log_c} == {_R}
    assert len(log_c) == len(log_d)
    if m >= 64:
        assert _work(log_c) < _work(log_d)


@pytest.mark.parametrize(
    "cfg_name, m, mode",
    [
        ("ep2tp4", 48, "hot"),
        ("ep2tp4", 96, "warm"),
        ("ep4tp4", 64, "warm"),
        ("ep2tp4", 96, "clustered"),
        ("ep4tp4", 80, "tail"),
        ("ep2tp4", 96, "remote_only"),
        ("ep4tp4", 64, "ties"),
        ("ep2tp4_b256", 80, "uniform"),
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
    """fast=False (conditional refills), with slab tails, and w2_n_chunk = h
    (one output chunk)."""
    _cp_parity(cpu_kernel, "ep4tp4", 96, "uniform", fast=False, seed=3)
    _cp_parity(cpu_kernel, "ep2tp4", 64, "warm", fast=False, seed=4)
    _cp_parity(cpu_kernel, "ep4tp4", 96, "warm", w2_n_chunk=1024, seed=5)


def test_compact_bitwise_vs_dense_xla_cpu_dots(cpu_kernel):
    """XLA:CPU's own FP8 dot, run 8 rows at a time in both schedules."""
    _cp_parity(cpu_kernel, "ep2tp4", 64, "uniform", matmul=_row_chunked_matmul, seed=5)


@pytest.mark.parametrize("by", ["chunk", "piece", "piece_128"])
def test_compact_stages_by_chunk_as_at_once(cpu_kernel, by):
    """_stage_partial_chunk / _stage_partial_piece over every column chunk
    write the bits _stage_partial does."""
    cfg = _CFGS["ep2tp4_b256"]
    weights = _weights(cfg, 9)
    routing = _routing(cfg, 48, "uniform", 45, 10)
    outs = []
    for stage_by in ("", by):
        _STAGE_BY[0] = stage_by
        cpu_kernel(_exact_matmul)
        try:
            outs.append(
                _run_cpu_kernel(
                    cfg,
                    weights,
                    routing,
                    48,
                    45,
                    fast=True,
                    w2_n_chunk=256,
                    compact=True,
                )[0]
            )
        finally:
            _STAGE_BY[0] = ""
    np.testing.assert_array_equal(outs[0].view(np.uint16), outs[1].view(np.uint16))


def test_compact_dense_pass_geometry(cpu_kernel):
    """A hot expert (routed more rows than the slab holds) gets one dense pass
    over all m rows beside its empty slab pass; the other experts keep
    _COMPACT_ROWS-row slabs."""
    log_d, log_c = _cp_parity(cpu_kernel, "ep4tp4", 64, "hot", seed=22)
    cfg = _CFGS["ep4tp4"]
    per_expert = cfg["h"] // 512 + cfg["b2"] * (cfg["h"] // 256)
    assert {r for r, _, _ in log_c} == {_R, 64}
    assert sum(r == 64 for r, _, _ in log_c) == per_expert
    assert len(log_c) == len(log_d) + per_expert


def test_compact_slot_table():
    """_store_slot_table against a numpy reference: every local expert's
    routed rows (NaN weights count) ascending, the dummy row m after them,
    the full count (also above the slab's rows) in the last row, nothing for
    lanes past the local experts."""
    rng = np.random.default_rng(0)
    for m, e_pad, local, e0 in (
        (16, 128, 32, 64),
        (96, 256, 128, 128),
        (48, 128, 8, 120),
    ):
        wtab = np.where(
            rng.random((m, e_pad)) < 0.1, rng.random((m, e_pad)), 0.0
        ).astype(np.float32)
        wtab[3, e0 + 1] = np.nan
        wtab[:, e0 + 2] = 0.5
        w = nvfp4_kernel_impl._compact_table_width(local, 128)
        tab = _FakeRef(np.full((_R + 1, w), -7, np.int32))
        nvfp4_kernel_impl._store_slot_table(
            jnp.asarray(wtab), jnp.int32(e0), local, tab
        )
        got = np.asarray(tab[...])
        for e in range(w):
            hit = (wtab[:, e0 + e] != 0) if e < local else np.zeros(m, bool)
            rows = np.nonzero(hit)[0]
            assert got[_R, e] == len(rows), (m, e)
            want = [*rows[:_R].tolist(), *[m] * (_R - min(len(rows), _R))]
            assert got[:_R, e].tolist() == want, (m, e)


def test_compact_tpu7x_lowering(monkeypatch):
    """The compact kernel lowers for TPU 7x at GLM-5.2 EP2xTP4 shapes, named
    -cp, and refuses layers with two experts per ring slot."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    P = jax.sharding.PartitionSpec
    specs = (P("d"), P("d"), P(), P("d"), P("d"), P("d")) + (P("d"),) * 8
    for m in (48, 96):
        shapes = _shapes(m, GLM52_EP2TP4)
        assert kernel.can_use_moe_tp_decode_nvfp4(
            *shapes, topk=8, n_ranks=N_RANKS, compact=True
        )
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
                rs_pairs=32,
                ar_fp_pieces=3,
            )

        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
        assert "tpu_custom_call" in hlo
        assert f"-m_{m}-" in hlo and f"-rspairs_{m}-p3-fast-cp" in hlo
    tp8 = _shapes(64, GLM52_TP8)
    assert not kernel.can_use_moe_tp_decode_nvfp4(
        *tp8, topk=8, n_ranks=N_RANKS, compact=True
    )
    with pytest.raises(ValueError, match="one expert per ring slot"):
        jax.eval_shape(
            functools.partial(
                kernel.moe_tp_decode_nvfp4,
                routed_scale=ROUTED_SCALE,
                topk=8,
                n_ranks=N_RANKS,
                compact=True,
            ),
            *tp8[:3],
            sds((), jnp.int32),
            sds((), jnp.int32),
            *tp8[3:],
        )


_LAST_KW: list[dict] = [{}]


@contextlib.contextmanager
def monkeypatched_when():
    """pl.when run eagerly (for kernel helpers called outside a kernel)."""
    orig = pl.when
    pl.when = lambda cond: lambda fn: fn() if bool(np.asarray(cond)) else None
    try:
        yield
    finally:
        pl.when = orig


def _dispatch_harness(monkeypatch, inter: int, opt: bool = False):
    """The NVFP4 op body with a spy on the kernel; ``run`` returns the kernel's
    row count and whether it asked for the compact schedule. inter: the rank's
    intermediate size (512: one expert per ring slot, as compact needs)."""
    pm = _load_precedence_modules(monkeypatch)
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    calls: list[tuple[int, bool]] = []

    def spy(x_in, *_a, **kw):
        calls.append((int(x_in.shape[0]), bool(kw.get("compact", False))))
        _LAST_KW[0] = kw
        return jnp.zeros_like(x_in)

    monkeypatch.setattr(pm.adapter.kernel, "moe_tp_decode_nvfp4", spy)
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

    def run(n_tok: int, compact_min_rows: int, pad_rows: bool = False):
        body = pm.adapter._op_body(
            pm.adapter._OpStatics(
                topk=4,
                routed_scale=ROUTED_SCALE,
                activation="silu",
                use_sparse_core=False,
                onehot_threshold=0,
                pad_rows=pad_rows,
                compact_min_rows=compact_min_rows,
                opt=opt,
            ),
            n_ranks=N_RANKS,
            axis="d",
        )
        ops = (
            jnp.zeros((n_tok, 2048), BF16),
            jnp.zeros((n_tok, 16), F32),
            jnp.zeros((16,), F32),
            jnp.zeros((128,), jnp.bool_),
            *weights,
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((1, 1), jnp.int32),
        )
        calls.clear()
        jax.vmap(body, axis_name="d")(*(jnp.stack([a, a]) for a in ops))
        return calls[-1]

    return run


def test_compact_op_body_dispatch(monkeypatch):
    """With one expert per slot the op body asks for the compact schedule from
    TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS rows (padded counts included),
    and for the dense one below it or with it 0."""
    run = _dispatch_harness(monkeypatch, inter=512)
    assert run(32, compact_min_rows=48) == (32, False)
    assert run(48, compact_min_rows=48) == (48, True)
    assert run(96, compact_min_rows=48) == (96, True)
    assert run(96, compact_min_rows=0) == (96, False)
    assert run(40, compact_min_rows=48, pad_rows=True) == (48, True)


def test_compact_op_body_two_experts_per_slot(monkeypatch):
    """Two experts per ring slot (I = 256): never compact."""
    run = _dispatch_harness(monkeypatch, inter=256)
    assert run(64, compact_min_rows=16) == (64, False)


def test_compact_env(monkeypatch):
    env: Any = envs
    monkeypatch.delenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", raising=False)
    assert env.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS == 0
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", "48")
    assert env.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS == 48
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", "-1")
    with pytest.raises(ValueError, match="COMPACT_MIN_ROWS"):
        _ = env.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS


# ---------------------------------------------------------------------------
# Optimized schedule (opt)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg_name, m, mode, fast",
    [
        ("ep2tp4", 16, "uniform", True),
        ("ep2tp4", 48, "hot", True),
        ("ep4tp4", 96, "warm", True),
        ("ep2tp4", 96, "remote_only", False),
        ("ep2tp4_b256", 80, "ties", True),
    ],
)
def test_opt_compact_bitwise_vs_opt_dense(cpu_kernel, cfg_name, m, mode, fast):
    """opt: compact and dense agree bit for bit (slot weights, packed x, the
    branch-skipped slab tails, the dense pass)."""
    _cp_parity(cpu_kernel, cfg_name, m, mode, fast=fast, opt=True, seed=3 * m)


@pytest.mark.parametrize("cfg_name", ["tp8", "ep2tp4"])
@pytest.mark.parametrize("m", [16, 48, 96])
def test_opt_dense_bitwise_vs_dense_on_exact_routing(cpu_kernel, cfg_name, m):
    """With exact routing (fast=False) the optimized dense schedule gives the
    dense schedule's bits (local routing table, fused x quantization,
    accumulators from the first term); with the fast route only the
    renormalization's summation order differs."""
    cfg = _CFGS[cfg_name]
    weights = _weights(cfg, m)
    routing = _routing(cfg, m, "uniform", m - 3, m + 1)
    outs = []
    for opt in (False, True):
        cpu_kernel(_exact_matmul)
        out, owner, _ = _run_cpu_kernel(
            cfg,
            weights,
            routing,
            m,
            m - 3,
            fast=False,
            w2_n_chunk=256,
            compact=False,
            opt=opt,
        )
        outs.append((out, owner))
    np.testing.assert_array_equal(
        outs[0][1].view(np.uint32), outs[1][1].view(np.uint32)
    )
    np.testing.assert_array_equal(
        outs[0][0].view(np.uint16), outs[1][0].view(np.uint16)
    )


def test_opt_fast_route_picks_as_exact():
    """_route_fast_opt picks _route's experts; its weights are within one
    bf16 step of _route's (the sum of the picked scores runs in column
    order)."""
    rng = np.random.default_rng(1)
    scores = jnp.asarray(1 / (1 + np.exp(-rng.standard_normal((48, 256)))), F32)
    bias = jnp.asarray(rng.uniform(-0.05, 0.05, 256), F32)
    want = np.asarray(fp8_route(scores, bias, 45, topk=8))
    got, flag = nvfp4_kernel_impl._route_fast_opt(scores, bias, 45, topk=8)
    got = np.asarray(got)
    assert float(np.asarray(flag).max()) == 0.0
    np.testing.assert_array_equal(got != 0, want != 0)
    step = np.abs(want) * 2.0**-7
    assert np.all(np.abs(got - want) <= step + 1e-30)


def test_opt_fast_route_flags_picks_beyond_the_key_window():
    """As _route_fast: picks spread over more f32 ordinals than the key keeps
    raise the flag, so the kernel reruns the exact route; rows >= n_valid
    never raise it."""
    rng = np.random.default_rng(0)
    scores = jnp.asarray((rng.uniform(0, 1, (16, 256)) ** 40).astype(np.float32))
    bias = jnp.zeros((256,), F32)
    _, flag = nvfp4_kernel_impl._route_fast_opt(scores, bias, 16, topk=8)
    assert float(np.asarray(flag).max()) == 1.0
    _, flag = nvfp4_kernel_impl._route_fast_opt(scores, bias, 0, topk=8)
    assert float(np.asarray(flag).max()) == 0.0


def test_opt_local_routing_table_and_compaction():
    """_store_local_wtab equals the column slice (aligned and unaligned first
    expert); _compact_vector_local equals _compact_vector."""
    rng = np.random.default_rng(2)
    full = np.where(rng.random((32, 256)) < 0.05, rng.random((32, 256)), 0.0)
    full = jnp.asarray(full, F32)
    for e0, local in ((0, 128), (128, 128), (64, 128), (120, 8), (0, 64), (128, 32)):
        w = nvfp4_kernel_impl._compact_table_width(local, 128)
        ref = _FakeRef(np.full((32, w), np.nan, np.float32))
        with monkeypatched_when():
            nvfp4_kernel_impl._store_local_wtab(full, jnp.int32(e0), local, ref)
        want = np.zeros((32, w), np.float32)
        want[:, :local] = np.asarray(full)[:, e0 : e0 + local]
        np.testing.assert_array_equal(np.asarray(ref[...]), want)
        ids, n = nvfp4_kernel_impl._compact_vector_local(jnp.asarray(want))
        ids_ref, n_ref = fp8_compact_vector(full, jnp.int32(e0), local)
        assert int(np.asarray(n)[0, 0]) == int(np.asarray(n_ref)[0, 0])
        k = int(np.asarray(n)[0, 0])
        np.testing.assert_array_equal(
            np.asarray(ids)[0, :k], np.asarray(ids_ref)[0, :k]
        )


def test_opt_fused_x_quantization_matches_the_two_quantizations():
    """_quantize_x_routed_and_shared gives _quantize_blocks_f32's values
    (lane-packed scales; compact: 2 per uint32) and quantize_block's."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((16, 1024)).astype(np.float32)
    x[3] = 0.0
    x = np.array(jnp.asarray(x, BF16), copy=True)
    q_ref = _FakeRef(np.array(jnp.zeros((16, 1024), FP8), copy=True))
    s_ref = _FakeRef(np.zeros((2, 16, 128), np.float32))
    nvfp4_kernel_impl._quantize_blocks_f32(jnp.asarray(x), q_ref, s_ref)
    sxq_want, sxs_want = quantize_block(jnp.asarray(x), axis=1, target_dtype=FP8)
    for compact in (False, True):
        q = (
            np.zeros((24, 512), np.uint32)
            if compact
            else np.array(jnp.zeros((16, 1024), FP8), copy=True)
        )
        q2, s2 = (
            _FakeRef(q),
            _FakeRef(np.zeros((24 if compact else 16, 128), np.float32)),
        )
        sxq = _FakeRef(np.array(jnp.zeros((16, 1024), FP8), copy=True))
        sxs = nvfp4_kernel_impl._quantize_x_routed_and_shared(
            _FakeRef(x), q2, s2, sxq, compact=compact
        )
        got_q = np.asarray(q2[...])
        if compact:
            got_q = np.concatenate(
                [
                    np.asarray(
                        nvfp4_kernel_impl._unpack_xq_block_u32(got_q[:16, c : c + 256])
                    )
                    for c in (0, 256)
                ],
                axis=1,
            )
            assert not np.asarray(q2[...])[16:].any()
        assert np.array_equal(
            got_q.astype(np.float32), np.asarray(q_ref[...]).astype(np.float32)
        )
        scales = np.asarray(s2[...])[:16, :2]
        np.testing.assert_array_equal(scales, np.asarray(s_ref[...])[:, :, 0].T)
        np.testing.assert_array_equal(np.asarray(sxs), np.asarray(sxs_want))
        assert np.array_equal(
            np.asarray(sxq[...]).astype(np.float32),
            np.asarray(sxq_want).astype(np.float32),
        )


def test_opt_tpu7x_lowering(monkeypatch):
    """opt lowers for TPU 7x at GLM-5.2 shapes, dense (TP8, EP2xTP4) and
    compact, with the measured all-reduce settings."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    P = jax.sharding.PartitionSpec
    specs = (P("d"), P("d"), P(), P("d"), P("d"), P("d")) + (P("d"),) * 8
    ar = dict(ag_pairs=32, rs_pairs=32, ar_flat_opt=True, ar_hop_xor=3)
    for cfg, m, extra in (
        (GLM52_TP8, 16, dict(ar_small_fold=True, ar_fp_pieces=2)),
        (GLM52_TP8, 32, dict(ar_fp_pieces=3)),
        (GLM52_EP2TP4, 16, dict(w2_n_chunk=1024)),
        (GLM52_EP2TP4, 96, dict(compact=True, ar_fp_pieces=3)),
    ):
        shapes = _shapes(m, cfg)
        args = (
            *shapes[:3],
            sds((1,), jnp.int32),
            sds((1, 1), jnp.int32),
            sds((1, 1), jnp.int32),
            *shapes[3:],
        )

        def body(x, s, b, nv, r, e0, *ws, extra=extra):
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
                opt=True,
                **ar,
                **extra,
            )

        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
        assert "tpu_custom_call" in hlo and "-opt" in hlo, (m, extra)


def test_opt_op_body_w2_tile(monkeypatch):
    """opt: a 1024-column w2 tile at 16 rows with one expert per slot, the
    default 2048 otherwise."""
    for inter, m, want in ((512, 16, 1024), (512, 32, 2048), (256, 16, 2048)):
        run = _dispatch_harness(monkeypatch, inter=inter, opt=True)
        assert run(m, compact_min_rows=0) == (m, False)
        assert _LAST_KW[0]["w2_n_chunk"] == want and _LAST_KW[0]["opt"]
