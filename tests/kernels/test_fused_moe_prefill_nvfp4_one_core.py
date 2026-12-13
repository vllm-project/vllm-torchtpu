# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the one-core (``i_chunk``) build of fused_moe_prefill_nvfp4.

Pallas interpret mode does not run this kernel on CPU (``pack_elementwise`` has no
CPU lowering, and interpret mode does not take the kernel's ref ``.bitcast`` /
``.reshape`` views), so the kernel BODY is replayed eagerly instead: the real
``build_expert_kernel_nvfp4`` kernel function runs on numpy-backed fake refs, with
``pl.when`` / ``lax.while_loop`` / ``lax.fori_loop`` evaluated in Python and every
DMA applied when it is waited on. The replay checks the DMA protocol as it goes:
source / destination shapes match, every wait consumes exactly the bytes started on
its semaphore (a wait with nothing in flight would hang on hardware), no DMA is left
in flight at exit, every ``pl.multiple_of`` holds, VMEM scratch starts as NaN and
the output slab starts as NaN (a slab row the combine reads but the kernel never
wrote shows up as NaN in the result).

What it covers (logic, on the same quantization):
  - each I-chunk's slab rows equal the shipped kernel's at that TP slice, bit for bit;
  - the chunk sum matches the S-rank TP sum: slab rows within the BF16 rounding bound
    element by element, output rel_l2 <= 5e-3 and cos >= 0.99999; the one-core
    same-quantization math to rel_l2 <= 2e-3, and in max-abs to one output plus one
    slab-row rounding flip; the output equals the combine of its own slab rows, bit
    for bit; and against float64 truth the one-core error is at most 1.05x the TP
    sum's in rel_l2 and 1.5x in max-abs;
  - padded / zero-weight / NaN-poisoned rows come out exactly 0 and finite;
  - uniform, hot-expert (multi-tile visits re-stream their chunks) and Zipf routings
    at T in {128, 512, 1000, 1024}, 128- and 256-row tiles;
  - the served buckets, and the warm-up's routing (every token on the same top-k
    experts) at T 2048 / 4096 through the served op body;
  - error against float64 truth next to the shipped W4A8 (TP-slice) kernel's and the
    GMM W4A16 path's (report lines ``ONECORE_NUMERICS``).
Plus admission / validation, and TPU Mosaic lowering at abstract GLM-5.2 TP1 shapes
(kernel tag, no collectives).
"""

from __future__ import annotations

import collections
import functools
import json
import math
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax._src.state import utils as state_utils
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental import fused_moe_prefill_nvfp4 as mod
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel as prefill_v1,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel_v2 as prefill_v2,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
    kernel as nvfp4_kernel,
)
from vllm_torchtpu.kernels.fused_moe.v2 import host as v2_host
from vllm_torchtpu.kernels.fused_moe.v2 import kernel as v2_kernel
from vllm_torchtpu.kernels.fused_moe.v2.kernel import DN, _intermediate_rows

FP4 = jnp.float4_e2m1fn
FP8 = jnp.float8_e4m3fn
BF16 = jnp.bfloat16
F32 = jnp.float32
FP4_MAX = 6.0
FP8_MAX = float(jnp.finfo(FP8).max)
ROUTED_SCALE = 2.5

# Small shapes (design section 6): A has 4 chunks of 128 with 128-row w2 blocks; B has
# 2 chunks of 512 (chunk = w2 scale block, GLM-5.2's case).
SHAPE_A = dict(h=1024, e=16, i=512, topk=4, qb1=512, bk2=128, ic=128)
SHAPE_B = dict(h=1024, e=16, i=1024, topk=4, qb1=512, bk2=512, ic=512)
# GLM-5.2 at TP1 (abstract shapes only).
GLM52_TP1 = dict(h=6144, e=256, i=2048, topk=8, qb1=512, bk2=512, ic=512)
SHARED_IS = 128  # zero shared expert given to the shipped kernel references


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _install_mock_tpu7x(monkeypatch: pytest.MonkeyPatch) -> None:
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", _tpu7x)
    monkeypatch.setattr(mosaic_tpu_info, "is_tpu_device", lambda: True)
    try:
        from jax._src import tpu_info as jax_tpu_info

        monkeypatch.setattr(jax_tpu_info, "get_tpu_info", _tpu7x)
        if hasattr(jax_tpu_info, "is_tpu_device"):
            monkeypatch.setattr(jax_tpu_info, "is_tpu_device", lambda: True)
    except ImportError:
        pass


def _rel_l2(got: Any, want: Any) -> float:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    w = np.asarray(want, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(g - w) / max(float(np.linalg.norm(w)), 1e-30))


def _cos_sim(got: Any, want: Any) -> float:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    w = np.asarray(want, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(g) * np.linalg.norm(w))
    if denom <= 1e-30:
        return 1.0 if float(np.linalg.norm(g - w)) <= 1e-30 else 0.0
    return float(np.dot(g, w) / denom)


def _bf16_ulp(x: float) -> float:
    """BF16 spacing at |x|: 2^(floor(log2 |x|) - 7); 2^-133 below the normals."""
    _, e2 = math.frexp(abs(x))
    return 2.0 ** (e2 - 8) if abs(x) >= 2.0**-126 else 2.0**-133


def _quantize_fp4_kmajor(w: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    el, k, n = w.shape
    wb = w.reshape(el, k // block, block, n)
    scale = np.maximum(np.max(np.abs(wb), axis=2), 1e-12) / FP4_MAX
    q = jnp.asarray(wb / scale[:, :, None, :], dtype=FP4).reshape(el, k, n)
    return np.asarray(q), scale[:, :, None, :].astype(np.float32)


def _fp4_to_exact(w4: jax.Array, target_dtype) -> jax.Array:
    if target_dtype == FP8:
        u8 = lax.bitcast_convert_type(w4.astype(FP8), jnp.uint8)
        return lax.bitcast_convert_type(lax.optimization_barrier(u8), FP8)
    u16 = lax.bitcast_convert_type(w4.astype(BF16), jnp.uint16)
    return lax.bitcast_convert_type(lax.optimization_barrier(u16), BF16)


# ==============================================================================
# Kernel-body replay: fake refs, DMAs, semaphores and control flow
# ==============================================================================


def _norm_idx(idx: Any, shape: tuple[int, ...]) -> tuple[Any, ...]:
    """A kernel index (ints, traced scalars, slices, ``pl.ds`` with stride,
    Ellipsis) as a bounds-checked basic numpy index."""
    if not isinstance(idx, tuple):
        idx = (idx,)
    explicit = sum(1 for it in idx if it is not Ellipsis)
    out: list[Any] = []
    d = 0
    for it in idx:
        if it is Ellipsis:
            for _ in range(len(shape) - explicit):
                out.append(slice(None))
                d += 1
            continue
        dim = shape[d]
        if isinstance(it, pl.Slice):
            start = int(np.asarray(it.start))
            size = int(np.asarray(it.size))
            stride = int(np.asarray(getattr(it, "stride", 1) or 1))
            assert start >= 0 and size >= 0, (start, size)
            assert size == 0 or start + (size - 1) * stride < dim, (
                f"pl.ds({start}, {size}, stride={stride}) out of bounds for {dim}"
            )
            out.append(slice(start, start + (size - 1) * stride + 1, stride))
        elif isinstance(it, slice):
            lo = None if it.start is None else int(it.start)
            hi = None if it.stop is None else int(it.stop)
            assert hi is None or hi <= dim, f"slice stop {hi} > {dim}"
            out.append(slice(lo, hi, None if it.step is None else int(it.step)))
        else:
            v = int(np.asarray(it))
            assert 0 <= v < dim, f"index {v} out of bounds for {dim}"
            out.append(v)
        d += 1
    return tuple(out)


def _np_bitcast(x: np.ndarray, dtype: Any) -> np.ndarray:
    """Pallas TPU bitcast (second-minor packing), as jax lowers it."""
    return np.asarray(state_utils.bitcast(jnp.asarray(x), dtype))


class _Ref:
    """A kernel ref. ``live`` refs are numpy views (writes land in place);
    bitcast / reshape views are materialized on read and written back."""

    def __init__(self, get, put, shape, dtype, *, live, readonly=False):
        self._get, self._put = get, put
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.live = live
        self.readonly = readonly

    @classmethod
    def of(cls, arr: np.ndarray, *, readonly: bool = False) -> _Ref:
        return cls(
            lambda: arr, None, arr.shape, arr.dtype, live=True, readonly=readonly
        )

    def put_full(self, value: np.ndarray) -> None:
        assert not self.readonly, "write to a read-only (input) ref"
        if self.live:
            self._get()[...] = value
        else:
            self._put(value)

    @property
    def at(self) -> Any:
        ref = self

        class _At:
            def __getitem__(self, idx: Any) -> _Ref:
                ix = _norm_idx(idx, ref.shape)
                if ref.live:
                    return _Ref.of(ref._get()[ix], readonly=ref.readonly)

                def get():
                    return ref._get()[ix]

                def put(v):
                    full = ref._get()
                    full[ix] = v
                    ref.put_full(full)

                sub = ref._get()[ix]
                return _Ref(
                    get, put, sub.shape, ref.dtype, live=False, readonly=ref.readonly
                )

        return _At()

    def __getitem__(self, idx: Any) -> jax.Array:
        return jnp.asarray(self._get()[_norm_idx(idx, self.shape)])

    def __setitem__(self, idx: Any, val: Any) -> None:
        v = np.asarray(val)
        assert v.dtype == self.dtype, f"store of {v.dtype} into a {self.dtype} ref"
        assert not self.readonly, "store into a read-only (input) ref"
        ix = _norm_idx(idx, self.shape)
        if self.live:
            self._get()[ix] = v
        else:
            full = self._get()
            full[ix] = v
            self._put(full)

    def bitcast(self, dtype: Any) -> _Ref:
        dtype = np.dtype(dtype)
        src_bits = jax.dtypes.itemsize_bits(self.dtype)
        dst_bits = jax.dtypes.itemsize_bits(dtype)
        shape = list(self.shape)
        shape[-2] = shape[-2] * src_bits // dst_bits
        if self.readonly:  # input weights: pack once
            return _Ref.of(_np_bitcast(self._get(), dtype), readonly=True)
        ref = self

        def get():
            return _np_bitcast(ref._get(), dtype)

        def put(v):
            ref.put_full(_np_bitcast(v, ref.dtype))

        return _Ref(get, put, shape, dtype, live=False)

    def reshape(self, *shape: int) -> _Ref:
        ref = self

        def get():
            return np.array(ref._get()).reshape(shape)

        def put(v):
            ref.put_full(np.asarray(v).reshape(ref.shape))

        return _Ref(get, put, shape, self.dtype, live=False, readonly=self.readonly)


def _nbytes(ref: _Ref) -> int:
    return math.prod(ref.shape) * ref.dtype.itemsize


class _Sems:
    """A DMA semaphore array: per slot, the FIFO of started copies."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.fifo: dict[Any, list[Any]] = collections.defaultdict(list)

    @property
    def at(self) -> Any:
        sems = self

        class _At:
            def __getitem__(self, idx: Any) -> tuple[_Sems, Any]:
                return sems, _norm_idx(idx, sems.shape)

        return _At()


class _Replay:
    """Counters and captured slabs of the replayed pallas_calls."""

    def __init__(self):
        self.calls: list[dict[str, Any]] = []
        self.dma_starts = 0


class _Copy:
    def __init__(self, replay: _Replay, src: _Ref, dst: _Ref, sem: Any):
        self.replay, self.src, self.dst = replay, src, dst
        self.sems, self.key = (sem, ()) if isinstance(sem, _Sems) else sem

    def start(self, priority: int = 0) -> None:
        del priority
        assert self.src.shape == self.dst.shape, (self.src.shape, self.dst.shape)
        assert self.src.dtype == self.dst.dtype, (self.src.dtype, self.dst.dtype)
        assert not self.dst.readonly, "DMA into a read-only (input) ref"
        self.sems.fifo[self.key].append((self.src, self.dst, _nbytes(self.dst)))
        self.replay.dma_starts += 1

    def wait(self) -> None:
        need = _nbytes(self.dst)
        queue = self.sems.fifo[self.key]
        got = 0
        while got < need:
            assert queue, f"wait for {need} B on semaphore {self.key}: none in flight"
            src, dst, nbytes = queue.pop(0)
            dst.put_full(np.array(src._get()))
            got += nbytes
        assert got == need, f"wait for {need} B on {self.key} consumed {got} B"


class _NS:
    """A module stand-in: overrides, else the real module's attributes."""

    def __init__(self, real: Any, **overrides: Any):
        self._real = real
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def _pack_elementwise(xs, *, packed_dtype):
    """pltpu.pack_elementwise for f32 -> bf16: xs[0] in the low 16 bits."""
    assert packed_dtype == BF16 and len(xs) == 2
    lo = lax.bitcast_convert_type(xs[0].astype(BF16), jnp.uint16).astype(jnp.uint32)
    hi = lax.bitcast_convert_type(xs[1].astype(BF16), jnp.uint16).astype(jnp.uint32)
    return lo | (hi << 16)


def _roll(x, shift, axis, *, stride=None, stride_axis=None):
    """pltpu.roll without stride: the primitive lowers to jnp.roll."""
    assert stride is None and stride_axis is None
    assert int(np.asarray(shift)) >= 0
    return jnp.roll(x, shift, axis)


def _install_replay(monkeypatch: pytest.MonkeyPatch) -> _Replay:
    replay = _Replay()
    _install_mock_tpu7x(monkeypatch)

    def when(cond):
        def deco(fn):
            if bool(np.asarray(cond)):
                fn()

        return deco

    def multiple_of(x, n):
        assert int(np.asarray(x)) % n == 0, f"multiple_of({int(np.asarray(x))}, {n})"
        return x

    def while_loop(cond_fun, body_fun, init):
        carry = init
        while bool(np.asarray(cond_fun(carry))):
            carry = body_fun(carry)
        return carry

    def fori_loop(lo, hi, body, init, unroll=1):
        del unroll  # a schedule hint: the replay runs the steps in order
        carry = init
        for step in range(int(np.asarray(lo)), int(np.asarray(hi))):
            carry = body(jnp.int32(step), carry)
        return carry

    def kernel_bitcast(x, ty):
        assert (
            x.shape[-2]
            * jax.dtypes.itemsize_bits(x.dtype)
            % (jax.dtypes.itemsize_bits(ty))
            == 0
        )
        return state_utils.bitcast(x, ty)

    def pallas_call(kernel, *, grid_spec, out_shape, name=None, **_kw):
        def run(*args):
            refs = [_Ref.of(np.array(a), readonly=True) for a in args]
            out = np.full(out_shape.shape, np.nan, dtype=np.dtype(out_shape.dtype))
            scratch: list[Any] = []
            sems: list[_Sems] = []
            for s in grid_spec.scratch_shapes:
                space = getattr(s.memory_space, "value", s.memory_space)
                if space == "semaphore_mem":
                    sems.append(_Sems(tuple(s.shape)))
                    scratch.append(sems[-1])
                    continue
                dt = np.dtype(s.dtype)
                fill = np.nan if jnp.issubdtype(dt, jnp.floating) else 0x5A5A5A5A
                if space == "smem":
                    fill = -(1 << 20)
                scratch.append(_Ref.of(np.full(tuple(s.shape), fill, dtype=dt)))
            kernel(*refs, _Ref.of(out), *scratch)
            for sm in sems:
                for key, queue in sm.fifo.items():
                    assert not queue, f"{len(queue)} DMAs in flight at exit on {key}"
            replay.calls.append(dict(name=name, slab=out.copy()))
            return jnp.asarray(out)

        return run

    monkeypatch.setattr(
        nvfp4_kernel,
        "pl",
        _NS(pl, when=when, multiple_of=multiple_of, pallas_call=pallas_call),
    )
    monkeypatch.setattr(
        nvfp4_kernel,
        "pltpu",
        _NS(
            pltpu,
            bitcast=kernel_bitcast,
            pack_elementwise=_pack_elementwise,
            make_async_copy=lambda s, d, sem: _Copy(replay, s, d, sem),
            get_tpu_info=_tpu7x,
        ),
    )
    monkeypatch.setattr(
        nvfp4_kernel, "lax", _NS(lax, while_loop=while_loop, fori_loop=fori_loop)
    )
    # W4A8 tile row scales (_tile_row_scales, in the v2 kernel module) use
    # pltpu.roll, which has a lowering but no eager rule; its lowering is jnp.roll.
    monkeypatch.setattr(v2_kernel, "pltpu", _NS(pltpu, roll=_roll))
    # The routing plan's visit tables (a Pallas call of the v1 module) run
    # interpreted.
    monkeypatch.setattr(
        prefill_v1,
        "pl",
        _NS(pl, pallas_call=functools.partial(pl.pallas_call, interpret=True)),
    )
    # Local combine through its XLA gather-sum (the flat combine kernel is not
    # replayed).
    monkeypatch.setattr(prefill_v2, "combine_step_tokens", lambda _t: 0)
    nvfp4_kernel.build_expert_kernel_nvfp4.cache_clear()
    return replay


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch):
    rp = _install_replay(monkeypatch)
    yield rp
    nvfp4_kernel.build_expert_kernel_nvfp4.cache_clear()


# ==============================================================================
# Inputs and references
# ==============================================================================


def _weights(cfg: dict[str, int], seed: int = 0):
    rng = np.random.default_rng(seed)
    h, e, i = cfg["h"], cfg["e"], cfg["i"]
    w1f = (rng.standard_normal((e, h, 2 * i)) / np.sqrt(h)).astype(np.float32)
    w2f = (rng.standard_normal((e, i, h)) / np.sqrt(i)).astype(np.float32)
    w1, s1 = _quantize_fp4_kmajor(w1f, cfg["qb1"])
    w2, s2 = _quantize_fp4_kmajor(w2f, cfg["bk2"])
    return w1, w2, s1, s2


def _routing(tokens: int, cfg: dict[str, int], mode: str, seed: int = 1):
    """x [T, H] f32, topk weights [T, K] f32, ids [T, K] int32."""
    rng = np.random.default_rng(seed)
    h, e, k = cfg["h"], cfg["e"], cfg["topk"]
    x = (rng.standard_normal((tokens, h)) * 0.2).astype(np.float32)
    if mode in ("uniform", "zero_weights", "nan_padding"):
        ids = np.stack([rng.choice(e, k, replace=False) for _ in range(tokens)])
    elif mode == "hot":
        # Every token's first slot is expert 3: one visit of T rows (several
        # tiles, each streaming all chunks again).
        rest = [
            rng.choice(np.delete(np.arange(e), 3), k - 1, replace=False)
            for _ in range(tokens)
        ]
        ids = np.concatenate([np.full((tokens, 1), 3), np.stack(rest)], axis=1)
    elif mode == "same":
        # Every token routes to the same k experts, as on vLLM's warm-up dummy
        # runs (zero hidden states give every token the same router scores): k
        # visits of T rows each, every other expert empty.
        ids = np.tile(rng.choice(e, k, replace=False), (tokens, 1))
    elif mode == "split":
        # Experts 0.. get one full 256-row tile plus 1, 40, 64 and 65 rows, and
        # two plus 30 (those that fit in T): at rungs (96, 160, 256) a last tile
        # of <= 64 rows shares its visit's last two tiles' rows evenly.
        want = [n for n in (257, 296, 320, 321, 542) if n <= tokens]
        ids = np.stack(
            [
                rng.choice(np.arange(len(want), e), k, replace=False)
                for _ in range(tokens)
            ]
        )
        for j, n in enumerate(want):
            slot, first = (0, 257) if n == 542 else (j % k, 0)
            ids[first : first + n, slot] = j
    elif mode == "zipf":
        p = 1.0 / np.arange(1, e + 1) ** 1.0
        p = p[rng.permutation(e)]
        p /= p.sum()
        ids = np.stack([rng.choice(e, k, replace=False, p=p) for _ in range(tokens)])
    else:
        raise ValueError(mode)
    tw = rng.uniform(0.1, 1.0, (tokens, k)).astype(np.float32)
    tw /= tw.sum(axis=1, keepdims=True)
    if mode == "same":
        tw[:] = 1.0 / k  # equal scores, renormalized
    if mode == "zero_weights":
        tw[:] = 0.0
    if mode == "nan_padding":
        pad = tokens // 4
        tw[-pad:] = 0.0
        x[-pad:, :8] = np.nan
        x[-pad:, 8:16] = np.inf
    return x, tw, ids.astype(np.int32)


def _slice_chunk(w1, w2, s1, s2, c: int, ic: int, zero_others: bool = False):
    """TP slice c of the routed weights ([E, H, 2 ic] / [E, ic, H] and scales),
    or, with zero_others, the full-size weights with every other chunk zeroed."""
    i = w2.shape[1]
    gate = slice(c * ic, (c + 1) * ic)
    up = slice(i + c * ic, i + (c + 1) * ic)
    rows = slice(c * ic, (c + 1) * ic)
    b2c = s2.shape[1] * ic // i
    blocks = slice(c * b2c, (c + 1) * b2c)
    if not zero_others:
        return (
            np.concatenate([w1[:, :, gate], w1[:, :, up]], axis=2),
            np.ascontiguousarray(w2[:, rows, :]),
            np.concatenate([s1[..., gate], s1[..., up]], axis=-1),
            np.ascontiguousarray(s2[:, blocks]),
        )
    w1z, w2z = np.zeros_like(w1), np.zeros_like(w2)
    s1z, s2z = np.zeros_like(s1), np.zeros_like(s2)
    w1z[:, :, gate], w1z[:, :, up] = w1[:, :, gate], w1[:, :, up]
    s1z[..., gate], s1z[..., up] = s1[..., gate], s1[..., up]
    w2z[:, rows, :], s2z[:, blocks] = w2[:, rows, :], s2[:, blocks]
    return w1z, w2z, s1z, s2z


def _run_one_core(
    x,
    tw,
    ids,
    w1,
    w2,
    s1,
    s2,
    *,
    ic,
    act_mode,
    tile_min=4096,
    w2_n_chunk=2048,
    routed_scale=ROUTED_SCALE,
):
    return np.asarray(
        mod.fused_moe_prefill_nvfp4_one_core(
            jnp.asarray(x, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, F32),
            jnp.asarray(ids, jnp.int32),
            i_chunk=ic,
            act_mode=act_mode,
            routed_scale=routed_scale,
            tile_min=tile_min,
            w2_n_chunk=w2_n_chunk,
        ).astype(F32)
    )


def _run_shipped(
    x,
    tw,
    ids,
    w1,
    w2,
    s1,
    s2,
    *,
    act_mode,
    tile_min=4096,
    w2_n_chunk=2048,
    routed_scale=ROUTED_SCALE,
):
    """The shipped build (i_chunk=None) on one TP slice, with an all-zero shared
    expert and the local combine."""
    h = x.shape[1]
    zeros = lambda s, d: jnp.zeros(s, d)  # noqa: E731
    return np.asarray(
        mod.fused_moe_prefill_nvfp4(
            jnp.asarray(x, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            zeros((h, 2 * SHARED_IS), FP8),
            zeros((2 * SHARED_IS,), F32),
            zeros((SHARED_IS, h), FP8),
            zeros((h,), F32),
            None,
            jnp.asarray(tw, F32),
            jnp.asarray(ids, jnp.int32),
            axis_name=None,
            routed_scale=routed_scale,
            act_mode=act_mode,
            nb=4,
            tile_min=tile_min,
            flat=True,
            w2_n_chunk=w2_n_chunk,
        ).astype(F32)
    )


@jax.jit
def _quantized_lhs_w4a8(x):
    xq3, xs = prefill_v2._quantize_rows(x, FP8)
    return xq3.reshape(x.shape), xs[:, None]


def _ref_same_quant(
    x, tw, ids, w1, w2, s1, s2, *, ic, act_mode, routed_scale=ROUTED_SCALE
):
    """One-core math on the kernel's quantization and rounding points: per chunk,
    F32 gate/up with K-block scales, SiLU x up (and the per-row FP8 requant of the
    chunk) via _intermediate_rows, F32 down; chunks summed in F32, BF16 slab rows,
    F32 combine, BF16 out."""
    tokens, h = x.shape
    e, _, two_i = w1.shape
    i = two_i // 2
    n_steps = i // ic
    b13, b2 = s1.shape[1], s2.shape[1]
    qb1, bk2 = h // b13, i // b2
    b2c = b2 // n_steps
    xb = jnp.asarray(x, BF16)
    if act_mode == "w4a8":
        act, act_scale = _quantized_lhs_w4a8(xb)
        dt = FP8
    else:
        fin = jnp.all(jnp.isfinite(xb), axis=-1, keepdims=True)
        act, act_scale, dt = jnp.where(fin, xb, jnp.zeros_like(xb)), None, BF16
    w1j, w2j = jnp.asarray(w1, FP4), jnp.asarray(w2, FP4)
    s1j, s2j = jnp.asarray(s1, F32), jnp.asarray(s2, F32)

    @jax.jit
    def expert_out(eid):
        w1e, w2e = _fp4_to_exact(w1j[eid], dt), _fp4_to_exact(w2j[eid], dt)
        total = None
        for c in range(n_steps):
            cols = np.concatenate(
                [
                    np.arange(c * ic, (c + 1) * ic),
                    np.arange(i + c * ic, i + (c + 1) * ic),
                ]
            )
            w1c, s1c = w1e[:, cols], s1j[eid][:, 0, cols]
            acc1 = None
            for b in range(b13):
                part = lax.dot_general(
                    act[:, b * qb1 : (b + 1) * qb1],
                    w1c[b * qb1 : (b + 1) * qb1],
                    DN,
                    preferred_element_type=F32,
                )
                acc1 = part * s1c[b] if acc1 is None else acc1 + part * s1c[b]
            mid, ms = _intermediate_rows(
                acc1,
                act_scale,
                ic,
                w1s=None,
                act_fn="silu",
                w1b=None,
                requantize=act_mode == "w4a8",
            )
            acc2 = None
            for cb in range(b2c):
                k0 = c * ic + cb * bk2
                part2 = lax.dot_general(
                    mid[:, cb * bk2 : (cb + 1) * bk2],
                    w2e[k0 : k0 + bk2],
                    DN,
                    preferred_element_type=F32,
                )
                sp = part2 * s2j[eid, c * b2c + cb, 0]
                acc2 = sp if acc2 is None else acc2 + sp
            out = acc2 * ms if ms is not None else acc2
            total = out if total is None else total + out
        return total.astype(BF16)

    y = jnp.stack([expert_out(jnp.int32(eid)) for eid in range(e)])  # [E, T, H]
    valid = jnp.asarray(tw) != 0
    picked = y[jnp.where(valid, jnp.asarray(ids), 0), jnp.arange(tokens)[:, None]]
    coeff = jnp.where(valid, jnp.asarray(tw, F32), 0.0) * routed_scale
    return np.asarray(
        jnp.sum(picked.astype(F32) * coeff[..., None], axis=1).astype(BF16).astype(F32)
    )


def _dequant(w4: np.ndarray, s: np.ndarray) -> np.ndarray:
    e, k, n = w4.shape
    b = s.shape[1]
    w = np.asarray(jnp.asarray(w4).astype(F32), np.float64).reshape(e, b, k // b, n)
    return (w * s[:, :, 0:1, :].astype(np.float64)).reshape(e, k, n)


def _ref_f64(x, tw, ids, w1, w2, s1, s2, *, routed_scale=ROUTED_SCALE):
    """Float64 truth: BF16 inputs, dequantized FP4 weights, exact SiLU, no requant."""
    xb = np.asarray(jnp.asarray(x, BF16).astype(F32), np.float64)
    xb = np.where(np.all(np.isfinite(xb), axis=-1, keepdims=True), xb, 0.0)
    w1d, w2d = _dequant(w1, s1), _dequant(w2, s2)
    i = w2.shape[1]
    out = np.zeros_like(xb)
    for eid in range(w1.shape[0]):
        coeff = np.sum(
            np.where((ids == eid) & (tw != 0), tw, 0.0), axis=1, keepdims=True
        )
        rows = np.nonzero(coeff[:, 0])[0]
        if rows.size == 0:
            continue
        gu = xb[rows] @ w1d[eid]
        g, u = gu[:, :i], gu[:, i:]
        act = g / (1.0 + np.exp(-g)) * u
        out[rows] += (act @ w2d[eid]) * coeff[rows] * routed_scale
    return out


def _ref_gmm_w4a16(x, tw, ids, w1, w2, s1, s2, *, routed_scale=ROUTED_SCALE):
    """J6's GMM W4A16 math on the routed experts: BF16 activations, FP4 -> BF16,
    F32 block-scale accumulate, BF16 SiLU x up (no requant), BF16 route rows."""
    return _ref_same_quant(
        x,
        tw,
        ids,
        w1,
        w2,
        s1,
        s2,
        ic=w2.shape[1],
        act_mode="w4a16",
        routed_scale=routed_scale,
    )


# ==============================================================================
# 1. Admission and validation
# ==============================================================================


def _sds(tokens: int, cfg: dict[str, int], ic: int | None = None):
    sds = jax.ShapeDtypeStruct
    h, e, i, k = cfg["h"], cfg["e"], cfg["i"], cfg["topk"]
    return (
        sds((tokens, h), BF16),
        sds((e, h, 2 * i), FP4),
        sds((e, i, h), FP4),
        sds((e, h // cfg["qb1"], 1, 2 * i), F32),
        sds((e, i // cfg["bk2"], 1, h), F32),
        sds((tokens, k), F32),
        sds((tokens, k), jnp.int32),
    )


def test_one_core_admission_and_vmem_plan(monkeypatch: pytest.MonkeyPatch):
    _install_mock_tpu7x(monkeypatch)
    x, w1, w2, s1, s2, tw, ids = _sds(4096, GLM52_TP1)
    for act_mode in ("w4a8", "w4a16"):
        assert (
            mod.fused_moe_prefill_nvfp4_one_core_unsupported_reason(
                x, w1, w2, s1, s2, tw, ids, act_mode=act_mode
            )
            is None
        )
    # The VMEM plan matches the design's model (Ic 512, tile 256).
    info = _tpu7x()
    for act_mode, mib in (("w4a8", 43.39), ("w4a16", 47.50)):
        plan = nvfp4_kernel._vmem_plan(
            tile_rows=256,
            h=6144,
            i=2048,
            i_s=0,
            b13=12,
            b2=4,
            act_mode=act_mode,
            nb=4,
            w2_n_chunk=2048,
            info=info,
            i_chunk=512,
        )
        assert plan is not None and abs(plan / (1 << 20) - mib) < 0.01, plan
    reason = mod.fused_moe_prefill_nvfp4_one_core_unsupported_reason
    # Ic 1024 at W4A8 needs 65.0 MiB > the 56.0 MiB budget.
    assert "VMEM" in reason(x, w1, w2, s1, s2, tw, ids, i_chunk=1024)
    # Chunks must split I and hold whole w2 scale blocks (512 here).
    assert "i_chunk" in reason(x, w1, w2, s1, s2, tw, ids, i_chunk=384)
    assert "whole w2 scale blocks" in reason(x, w1, w2, s1, s2, tw, ids, i_chunk=256)
    # The shared expert stays outside the one-core build.
    sw1 = jax.ShapeDtypeStruct((6144, 4096), FP8)
    full = mod.fused_moe_prefill_nvfp4_unsupported_reason
    args = (
        x,
        w1,
        w2,
        s1,
        s2,
        sw1,
        jax.ShapeDtypeStruct((4096,), F32),
        jax.ShapeDtypeStruct((2048, 6144), FP8),
        jax.ShapeDtypeStruct((6144,), F32),
        tw,
        ids,
    )
    assert "shared" in full(*args, i_chunk=512)
    # The shipped build is unchanged: it still refuses whole experts at TP1.
    assert "VMEM" in full(*args, act_mode="w4a8")
    assert not mod.can_use_fused_moe_prefill_nvfp4(*args, act_mode="w4a8")
    assert mod.can_use_fused_moe_prefill_nvfp4(
        x, w1, w2, s1, s2, None, None, None, None, tw, ids, i_chunk=512
    )


def test_one_core_input_validation(monkeypatch: pytest.MonkeyPatch):
    _install_mock_tpu7x(monkeypatch)
    cfg = SHAPE_A
    h, e, i, k = cfg["h"], cfg["e"], cfg["i"], cfg["topk"]
    x = jnp.zeros((128, h), BF16)
    w1, w2 = jnp.zeros((e, h, 2 * i), FP4), jnp.zeros((e, i, h), FP4)
    s1 = jnp.zeros((e, h // cfg["qb1"], 1, 2 * i), F32)
    s2 = jnp.zeros((e, i // cfg["bk2"], 1, h), F32)
    tw, ids = jnp.zeros((128, k), F32), jnp.zeros((128, k), jnp.int32)
    sw1 = jnp.zeros((h, 256), FP8)
    with pytest.raises(ValueError, match="without the shared expert"):
        mod.fused_moe_prefill_nvfp4(
            x,
            w1,
            w2,
            s1,
            s2,
            sw1,
            None,
            None,
            None,
            None,
            tw,
            ids,
            axis_name=None,
            i_chunk=128,
        )
    with pytest.raises(ValueError, match="sums on this core only"):
        mod.fused_moe_prefill_nvfp4_one_core(x, w1, w2, s1, s2, tw, ids, scatter=True)
    with pytest.raises(ValueError, match="i_chunk"):
        mod.fused_moe_prefill_nvfp4_one_core(x, w1, w2, s1, s2, tw, ids, i_chunk=192)
    with pytest.raises(ValueError, match="shared_w1 and shared_w2 are required"):
        mod.fused_moe_prefill_nvfp4(
            x, w1, w2, s1, s2, None, None, None, None, None, tw, ids, axis_name=None
        )


# ==============================================================================
# 2. Kernel-body replay (CPU logic and numerics)
# ==============================================================================


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
def test_replay_harness_matches_same_quant_math(replay: _Replay, act_mode: str):
    """Harness self-check: the SHIPPED build replayed on CPU (one whole-expert
    chunk) equals the jnp same-quantization math."""
    cfg = SHAPE_B
    w1, w2, s1, s2 = _weights(cfg, seed=3)
    x, tw, ids = _routing(256, cfg, "uniform", seed=4)
    got = _run_shipped(x, tw, ids, w1, w2, s1, s2, act_mode=act_mode, w2_n_chunk=512)
    want = _ref_same_quant(x, tw, ids, w1, w2, s1, s2, ic=cfg["i"], act_mode=act_mode)
    assert np.isfinite(got).all()
    assert _rel_l2(got, want) <= 2e-3, _rel_l2(got, want)
    assert replay.dma_starts > 0


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
@pytest.mark.parametrize("cfg", [SHAPE_A, SHAPE_B], ids=["A_ic128x4", "B_ic512x2"])
def test_each_chunk_bitwise_equals_shipped_tp_slice(
    replay: _Replay, cfg, act_mode: str
):
    """Chunk c's slab rows (other chunks' weights zeroed) equal, bit for bit, the
    shipped build's slab rows on TP slice c (the existing per-core kernel at
    I / S). Covers the chunk DMA windows (gate / up halves, w2 rows, scales) and
    the ring prefetch cursor."""
    ic, i = cfg["ic"], cfg["i"]
    w1, w2, s1, s2 = _weights(cfg, seed=5)
    x, tw, ids = _routing(512, cfg, "uniform", seed=6)
    n_valid = int(np.sum(tw != 0))
    routes = tw.size
    for c in range(i // ic):
        _run_one_core(
            x,
            tw,
            ids,
            *_slice_chunk(w1, w2, s1, s2, c, ic, zero_others=True),
            ic=ic,
            act_mode=act_mode,
            w2_n_chunk=512,
        )
        var_slab = replay.calls[-1]["slab"].reshape(-1, cfg["h"])
        assert "-ic" in replay.calls[-1]["name"]
        _run_shipped(
            x,
            tw,
            ids,
            *_slice_chunk(w1, w2, s1, s2, c, ic),
            act_mode=act_mode,
            w2_n_chunk=512,
        )
        ship_slab = replay.calls[-1]["slab"].reshape(-1, cfg["h"])
        assert np.isfinite(var_slab[:n_valid]).all()
        np.testing.assert_array_equal(var_slab[:n_valid], ship_slab[:n_valid])
        # The one-core build's zero rows; rows it never writes stay NaN.
        assert np.all(var_slab[routes : routes + nvfp4_kernel._ZERO_ROWS] == 0)
        assert np.isnan(var_slab[n_valid:routes]).all()


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
@pytest.mark.parametrize("routing", ["uniform", "zipf", "hot", "same"])
@pytest.mark.parametrize("cfg", [SHAPE_A, SHAPE_B], ids=["A_ic128x4", "B_ic512x2"])
def test_skewed_chunk_steps_are_bitwise_the_unskewed_ones(
    replay: _Replay, cfg, routing: str, act_mode: str
):
    """The skewed chunk steps (chunk c's gate/up beside chunk c - 1's down
    projection, ONE_CORE_NVFP4's default) give the same slab, bit for bit, as
    the chunk steps run one after the other: only the schedule moves."""
    w1, w2, s1, s2 = _weights(cfg, seed=11)
    x, tw, ids = _routing(1000, cfg, routing, seed=12)
    assert mod.ONE_CORE_NVFP4["skew"]
    slabs = {}
    for skew, nb in ((False, 4), (True, mod.ONE_CORE_NVFP4["nb"])):
        mod.fused_moe_prefill_nvfp4_one_core(
            jnp.asarray(x, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, F32),
            jnp.asarray(ids, jnp.int32),
            i_chunk=cfg["ic"],
            act_mode=act_mode,
            tile_min=512,
            w2_n_chunk=512,
            skew=skew,
            nb=nb,
        )
        assert replay.calls[-1]["name"].endswith("-skew") == skew
        slabs[skew] = replay.calls[-1]["slab"].reshape(-1, cfg["h"])
    # Bit patterns: rows no tile writes stay NaN in both.
    np.testing.assert_array_equal(
        slabs[True].view(np.uint16), slabs[False].view(np.uint16)
    )


@pytest.mark.parametrize("topk", [1, 2])
def test_skewed_calls_of_one_or_two_tiles_are_bitwise_the_unskewed_ones(
    replay: _Replay, topk: int
):
    """With one or two tiles in the call, the step-1 row copies issued for
    tiles past the end are waited in the epilogue (the replay refuses copies
    left in flight) and the slab still equals the unskewed one."""
    cfg = dict(SHAPE_A, topk=topk)
    w1, w2, s1, s2 = _weights(cfg, seed=17)
    x, tw, ids = _routing(100, cfg, "same", seed=18)
    slabs = {}
    for skew in (False, True):
        mod.fused_moe_prefill_nvfp4_one_core(
            jnp.asarray(x, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, F32),
            jnp.asarray(ids, jnp.int32),
            i_chunk=cfg["ic"],
            act_mode="w4a8",
            tile_min=512,
            w2_n_chunk=512,
            skew=skew,
        )
        assert replay.calls[-1]["name"].endswith("-skew") == skew
        slabs[skew] = replay.calls[-1]["slab"].reshape(-1, cfg["h"])
    np.testing.assert_array_equal(
        slabs[True].view(np.uint16), slabs[False].view(np.uint16)
    )


@pytest.mark.parametrize("rungs", [(96, 160, 256), (128, 256), (32, 64, 256)])
@pytest.mark.parametrize("routing", ["uniform", "zipf", "hot", "same", "split"])
@pytest.mark.parametrize("tokens", [512, 1000])
@pytest.mark.parametrize("cfg", [SHAPE_A, SHAPE_B], ids=["A_ic128x4", "B_ic512x2"])
def test_tall_rungs_are_bitwise_the_default_rungs(
    replay: _Replay, cfg, tokens: int, routing: str, rungs: tuple[int, ...]
):
    """Rows are independent, so the rung a 256-row tile computes at only
    decides how many dead rows it carries: any rung set gives the slab of the
    default four rungs, bit for bit."""
    w1, w2, s1, s2 = _weights(cfg, seed=13)
    x, tw, ids = _routing(tokens, cfg, routing, seed=14)
    slabs = {}
    for tall_rungs in (None, rungs):
        mod.fused_moe_prefill_nvfp4_one_core(
            jnp.asarray(x, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, F32),
            jnp.asarray(ids, jnp.int32),
            i_chunk=cfg["ic"],
            tile_min=512,
            w2_n_chunk=512,
            tall_rungs=tall_rungs,
        )
        name = replay.calls[-1]["name"]
        assert ("-rg" in name) == (tall_rungs is not None), name
        slabs[tall_rungs] = replay.calls[-1]["slab"].reshape(-1, cfg["h"])
    np.testing.assert_array_equal(
        slabs[rungs].view(np.uint16), slabs[None].view(np.uint16)
    )


@pytest.mark.parametrize(
    "rungs", [(), (96, 160), (64, 48, 256), (96, 100, 256), (0, 256), (256, 256)]
)
def test_tall_rungs_validation(replay: _Replay, rungs: tuple[int, ...]):
    cfg = SHAPE_A
    w1, w2, s1, s2 = _weights(cfg, seed=13)
    x, tw, ids = _routing(512, cfg, "uniform", seed=14)
    with pytest.raises(ValueError, match="rungs"):
        mod.fused_moe_prefill_nvfp4_one_core(
            jnp.asarray(x, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, F32),
            jnp.asarray(ids, jnp.int32),
            i_chunk=cfg["ic"],
            tile_min=512,
            w2_n_chunk=512,
            tall_rungs=rungs,
        )


REF_CASES = [
    # (cfg, act_mode, tokens, routing, tile_min, w2_n_chunk)
    ("A", "w4a8", 128, "uniform", 4096, 512),
    ("A", "w4a8", 512, "zipf", 4096, 512),
    ("A", "w4a8", 1000, "hot", 4096, 512),
    ("A", "w4a8", 1024, "uniform", 512, 2048),
    ("A", "w4a16", 1000, "zipf", 4096, 512),
    ("B", "w4a8", 1024, "hot", 4096, 2048),
    ("B", "w4a8", 1024, "zipf", 512, 512),
    ("B", "w4a16", 512, "hot", 4096, 2048),
]


@pytest.mark.parametrize(
    "case", REF_CASES, ids=["-".join(map(str, c)) for c in REF_CASES]
)
def test_chunk_sum_matches_tp_sum_and_references(replay: _Replay, case):
    """The one-core output against (a) the S-rank TP sum of the shipped build on
    the same quantization, (b) the one-core same-quantization math, and (c) float64
    truth, beside the shipped W4A8 (TP-slice) kernel's and the GMM W4A16 path's
    errors.

    (a) is B0's sum: each TP rank rounds its slice's slab rows and its local
    combine to BF16, and the cross-rank sum (F32 here) comes out in BF16. The one
    core sums the chunks in F32 and rounds the slab once, so the two differ by
    rounding only. Slab rows are held to that rounding bound element by element
    (any chunk-index error is far outside it); outputs to cos >= 0.99999 and
    rel_l2 <= 5e-3 (one BF16 rounding alone is ~2.4e-3 rel_l2 on these values, so
    the two sums sit ~3.3-3.8e-3 apart, modelled). Against float64 truth on the
    same inputs, the one-core error must be <= 1.05x B0's in rel_l2: it rounds
    less, so it must be at least as accurate. Max-abs is held to 1.5x: one
    element sets it, and BF16 spacing doubles at each power of two, so the one
    core's worst element can sit just above one while B0's sits below it
    (1.39x in A-w4a16-1000-zipf, with a lower rel_l2). 1.5x still catches one
    wrong output element or one token's wrong combine weights in the W4A16
    cases, which the other bars here miss.

    In W4A8 the FP8 noise sets that max-abs, so max-abs is also held against (b),
    where the shared FP8 error cancels: max|got - same| <= S = u + c_max x
    ulp(R_max), one flip of an output's BF16 rounding (u: the spacing at
    max|same|) plus one slab-row flip (R_max = max|slab sum|) through the largest
    combine coefficient. It catches a 2^-6 error in the largest output element
    and one token's combine weights off by 2^-4, in all eight cases. S sits near
    2u (1.76-1.89u here), so a 2u fault in one element is seen only while
    c_max x ulp(R_max) < u, i.e. while R_max sits a binade below max|same|: the
    bar is blind to it iff c_max x ulp(R_max) >= u, i.e. R_max in max|same|'s
    binade (with the w2 scales raised 66/64-76/64 to put it there, a 2u fault was
    missed in all eight cases on CPU). The stats line reports R_max and 2u / S
    and says when S >= 2u (a report, not an assertion). The flat max-abs <= u
    form is reported (M / u), not asserted.
    The output also equals the local combine of its own slab rows (the replay's
    slab) bit for bit. That covers post-slab faults only (one token's combine
    weights, a single output element, a double routed scale); slab-side faults
    are left to the slab bound and rel_same. Known blind spot: a single-element
    fault of one BF16 spacing passes every form here."""
    name, act_mode, tokens, routing, tile_min, nc = case
    cfg = SHAPE_A if name == "A" else SHAPE_B
    w1, w2, s1, s2 = _weights(cfg, seed=7)
    x, tw, ids = _routing(tokens, cfg, routing, seed=tokens)

    def run(x_in):
        return _run_one_core(
            x_in,
            tw,
            ids,
            w1,
            w2,
            s1,
            s2,
            ic=cfg["ic"],
            act_mode=act_mode,
            tile_min=tile_min,
            w2_n_chunk=nc,
        )

    _check_against_references(
        replay,
        "-".join(map(str, case)),
        cfg,
        act_mode,
        (w1, w2, s1, s2),
        x,
        x,
        tw,
        ids,
        run=run,
        ic=cfg["ic"],
        tile_min=tile_min,
        nc=nc,
        routed_scale=ROUTED_SCALE,
        n_pad=0,
    )


def _check_against_references(
    replay: _Replay,
    case_id: str,
    cfg: dict[str, int],
    act_mode: str,
    weights,
    x,
    x_ref,
    tw,
    ids,
    *,
    run,
    ic: int,
    tile_min: int,
    nc: int,
    routed_scale: float,
    n_pad: int,
):
    """The assertions of test_chunk_sum_matches_tp_sum_and_references (see its
    docstring) for one case. ``run(x)`` gives the one-core output; ``x_ref`` is
    ``x`` with the last ``n_pad`` (padding) rows' NaN / inf replaced by 0, the
    input of the references and of the shipped build. Padding rows carry weight
    0, so every reference gives 0 there; the one core must give exactly 0 and
    finite values from the poisoned rows."""
    w1, w2, s1, s2 = weights
    tokens = x.shape[0]
    i, h = cfg["i"], cfg["h"]
    n_valid = int(np.sum(tw != 0))
    got = run(x)
    tile = int(replay.calls[-1]["name"].split("-m_")[1].split("-")[0])
    own_slab = replay.calls[-1]["slab"].reshape(-1, h)
    var_slab = own_slab[:n_valid].astype(np.float64)
    assert tile == (256 if tokens >= tile_min else 128)
    assert got.shape == (tokens, h) and np.isfinite(got).all()

    tp_f32 = np.zeros(got.shape, np.float32)
    slab_sum = np.zeros(var_slab.shape, np.float64)
    slab_abs = np.zeros(var_slab.shape, np.float64)
    for c in range(i // ic):
        tp_f32 += _run_shipped(
            x_ref,
            tw,
            ids,
            *_slice_chunk(w1, w2, s1, s2, c, ic),
            act_mode=act_mode,
            tile_min=tile_min,
            w2_n_chunk=nc,
            routed_scale=routed_scale,
        )
        part = replay.calls[-1]["slab"].reshape(-1, h)[:n_valid].astype(np.float64)
        slab_sum += part
        slab_abs += np.abs(part)
    # B0's cross-rank sum is BF16 out (psum of the BF16 local combines).
    tp_sum = np.asarray(jnp.asarray(tp_f32).astype(BF16).astype(F32), np.float64)
    # BF16 round-to-nearest: relative error <= 2^-8 per rounding (1% slack for
    # rounding the rounded values, plus the F32 chunk sum's own error).
    bound = 2.0**-8 * 1.01 * (np.abs(var_slab) + slab_abs) + 1e-6 * slab_abs + 1e-30
    slab_excess = float(np.max(np.abs(var_slab - slab_sum) / bound)) if n_valid else 0.0
    rs = dict(routed_scale=routed_scale)
    same = _ref_same_quant(
        x_ref, tw, ids, w1, w2, s1, s2, ic=ic, act_mode=act_mode, **rs
    )
    truth = _ref_f64(x_ref, tw, ids, w1, w2, s1, s2, **rs)
    gmm = _ref_gmm_w4a16(x_ref, tw, ids, w1, w2, s1, s2, **rs)
    out_rounded = np.asarray(
        jnp.asarray(truth, F32).astype(BF16).astype(F32), np.float64
    )
    # Max-abs against (b): one output flip (u) plus one slab-row flip through the
    # largest combine coefficient. 2u / S <= 1: a 2u fault in one element passes.
    u = _bf16_ulp(float(np.max(np.abs(same))))
    r_max = float(np.max(np.abs(slab_sum)))
    sq_bar = u + float(np.max(tw) * np.float32(routed_scale)) * _bf16_ulp(r_max)
    sq_maxabs = float(np.max(np.abs(got.astype(np.float64) - same)))
    # The local combine (its XLA gather-sum, as replayed) of the one core's own
    # slab: expert-major slab rows by a stable sort; invalid routes read the zero
    # rows at `routes`.
    routes = tw.size
    order = np.argsort(np.where(tw != 0, ids, cfg["e"]).reshape(-1), kind="stable")
    slab_row = np.empty(routes, np.int32)
    slab_row[order] = np.arange(routes, dtype=np.int32)
    slab_row = np.where(tw != 0, slab_row.reshape(tw.shape), routes)
    coeff = jnp.where(jnp.asarray(tw) != 0, jnp.asarray(tw, F32), 0.0) * routed_scale
    own = jnp.asarray(own_slab)[slab_row].astype(F32)
    own_combine = jnp.sum(own * coeff[..., None], axis=1).astype(BF16).astype(F32)

    def worst(y):
        """|truth| and the BF16 half-ulp there, at y's largest error."""
        k = np.unravel_index(int(np.argmax(np.abs(y - truth))), truth.shape)
        _, e2 = np.frexp(abs(truth[k]))
        return float(abs(truth[k])), float(2.0 ** (int(e2) - 9))

    stats = dict(
        case=case_id,
        routed_scale=routed_scale,
        c_max=float(np.max(tw) * np.float32(routed_scale)),
        pad_rows=n_pad,
        tile_rows=tile,
        rel_tp=_rel_l2(got, tp_sum),
        cos_tp=_cos_sim(got, tp_sum),
        rel_tp_slab=_rel_l2(var_slab, slab_sum),
        slab_err_over_rounding_bound=slab_excess,
        rel_same=_rel_l2(got, same),
        rel_f64=_rel_l2(got, truth),
        cos_f64=_cos_sim(got, truth),
        shipped_tp_rel_f64=_rel_l2(tp_sum, truth),
        maxabs_f64=float(np.max(np.abs(got - truth))),
        shipped_tp_maxabs_f64=float(np.max(np.abs(tp_sum - truth))),
        gmm_w4a16_rel_f64=_rel_l2(gmm, truth),
        rel_vs_gmm=_rel_l2(got, gmm),
        cos_vs_gmm=_cos_sim(got, gmm),
        # Max-abs diagnostics (not asserted): where each worst error sits, and the
        # max-abs of the jnp same-quantization / GMM math, of B0's sum before its
        # final BF16 rounding, and of rounding the float64 truth once to BF16.
        maxabs_f64_at=worst(got),
        shipped_tp_maxabs_f64_at=worst(tp_sum),
        same_quant_maxabs_f64=float(np.max(np.abs(same - truth))),
        gmm_w4a16_maxabs_f64=float(np.max(np.abs(gmm - truth))),
        shipped_tp_prefinal_maxabs_f64=float(np.max(np.abs(tp_f32 - truth))),
        out_rounding_maxabs_f64=float(np.max(np.abs(out_rounded - truth))),
        # Same-quantization max-abs and its bar (asserted), R_max and the margin
        # for a 2u fault in one element, the flat max-abs <= u form (M / u, not
        # asserted), and the output against the combine of its own slab.
        sq_maxabs=sq_maxabs,
        sq_bar=sq_bar,
        sq_maxabs_over_bar=sq_maxabs / sq_bar,
        r_max=r_max,
        fault_2u_over_bar=2 * u / sq_bar,
        sq_maxabs_over_u=sq_maxabs / u,
        own_combine_maxabs=float(np.max(np.abs(got - np.asarray(own_combine)))),
    )
    if 2 * u <= sq_bar:
        stats["sq_note"] = "max-abs bar cannot see a 2 U localized fault in this binade"
    print("ONECORE_NUMERICS " + json.dumps(stats), flush=True)
    assert slab_excess <= 1.0, stats
    assert stats["rel_tp"] <= 5e-3 and stats["cos_tp"] >= 0.99999, stats
    assert stats["rel_same"] <= 2e-3, stats
    assert stats["rel_f64"] <= 0.08 and stats["cos_f64"] >= 0.998, stats
    assert stats["rel_f64"] <= 1.05 * stats["shipped_tp_rel_f64"], stats
    assert stats["maxabs_f64"] <= 1.5 * stats["shipped_tp_maxabs_f64"], stats
    assert stats["sq_maxabs"] <= stats["sq_bar"], stats
    # Same values through the same XLA ops on CPU: exact.
    assert stats["own_combine_maxabs"] == 0.0, stats
    if act_mode == "w4a16":
        # Same activations as GMM W4A16: only the chunked sum order differs.
        assert stats["rel_vs_gmm"] <= 5e-3 and stats["cos_vs_gmm"] >= 0.9999, stats
    if n_pad:
        assert np.all(got[-n_pad:] == 0), stats


# The served settings (one-core MoE prefill op, FUSED_MOE_PREFILL_NVFP4_ONE_CORE):
# top-8, the op's kernel defaults (ONE_CORE_NVFP4: W4A8, i_chunk 512 = shape B's w2
# block, tile_min 4096, w2_n_chunk 2048) and routed_scale 1.0, with the top-k
# weights as routing returns them on GLM-5.2: renormalized, unscaled, BF16 (the
# runner applies the routed scaling factor to the output). The last 338 / 4096
# rows of every bucket are padding, as the served 4096-bucket occupancy has: weight
# 0, ids kept, NaN / inf activations.
SHAPE_B8 = dict(SHAPE_B, topk=8)
SERVED_PAD_FRACTION = 338 / 4096
SERVED_GATE_MIN_TOKENS = 2048  # the flag's default; on the ladder, T > 1024
SERVED_CASES = [
    # (tokens, routing, top-k weight pre-scale)
    (512, "uniform", 1.0),
    (1024, "zipf", 1.0),
    (2048, "uniform", 1.0),
    (2048, "zipf", 1.0),
    (4096, "uniform", 1.0),
    (4096, "zipf", 1.0),
    # Stress, not a served setting: weights pre-scaled by 2.5 (c_max up to 2.5).
    (2048, "uniform", 2.5),
]


def _served_routing(tokens: int, routing: str, prescale: float, seed: int):
    """x with NaN / inf padding rows, x with those rows zeroed (the references'
    input), BF16-valued top-k weights, ids, and the padding row count."""
    x, tw, ids = _routing(tokens, SHAPE_B8, routing, seed=seed)
    n_pad = round(tokens * SERVED_PAD_FRACTION)
    tw = np.array(jnp.asarray(tw * prescale, BF16).astype(F32))  # writable copy
    tw[-n_pad:] = 0.0
    x_ref = x.copy()
    x_ref[-n_pad:] = 0.0
    x[-n_pad:, :8] = np.nan
    x[-n_pad:, 8:16] = np.inf
    return x, x_ref, tw, ids, n_pad


def _served_op_body():
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import moe_prefill_one_core

    edge = envs.bucket_gate_edge(SERVED_GATE_MIN_TOKENS)
    return edge, functools.partial(
        moe_prefill_one_core._op_body,
        gate_edge=edge,
        **moe_prefill_one_core._gmm_statics(topk=SHAPE_B8["topk"], activation="silu"),
    )


@pytest.mark.parametrize(
    "case", SERVED_CASES, ids=[f"B8-w4a8-{t}-{r}-x{p}" for t, r, p in SERVED_CASES]
)
def test_served_bucket_cases(replay: _Replay, case):
    """Every served bucket (512 / 1024 / 2048 / 4096) at the served settings,
    against the same references and bars as
    test_chunk_sum_matches_tp_sum_and_references, plus exact zeros on the poisoned
    padding rows. Above the gate the output comes from the one-core op's body,
    as served; at or below it (where the op serves the GMM path) the kernel is
    called directly with the same arguments."""
    tokens, routing, prescale = case
    cfg = SHAPE_B8
    w1, w2, s1, s2 = _weights(cfg, seed=7)
    x, x_ref, tw, ids, n_pad = _served_routing(tokens, routing, prescale, seed=tokens)
    edge, body = _served_op_body()

    def run(x_in):
        ops = (
            jnp.asarray(x_in, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, BF16),
            jnp.asarray(ids, jnp.int32),
        )
        if tokens > edge:
            out = body(*ops, jnp.zeros((), jnp.int32))
        else:
            out = mod.fused_moe_prefill_nvfp4_one_core(*ops)
        return np.asarray(out.astype(F32))

    _check_against_references(
        replay,
        f"B8-w4a8-{tokens}-{routing}-x{prescale}",
        cfg,
        "w4a8",
        (w1, w2, s1, s2),
        x,
        x_ref,
        tw,
        ids,
        run=run,
        ic=mod.ONE_CORE_NVFP4["i_chunk"],
        tile_min=mod.ONE_CORE_NVFP4["tile_min"],
        nc=mod.ONE_CORE_NVFP4["w2_n_chunk"],
        routed_scale=1.0,
        n_pad=n_pad,
    )


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_served_warmup_routing_at_the_one_core_buckets(replay: _Replay, tokens: int):
    """vLLM's warm-up runs each bucket on zero hidden states, so every token gets
    the same router scores and the same top-k experts. The one-core buckets on
    that routing, through the op's body as served, against the same references
    and bars as test_served_bucket_cases. x is random here, so the numbers are
    checked too; no padding rows, as on the dummy run."""
    cfg = SHAPE_B8
    w1, w2, s1, s2 = _weights(cfg, seed=11)
    x, tw, ids = _routing(tokens, cfg, "same", seed=tokens + 1)
    assert (ids == ids[0]).all() and len(set(ids[0].tolist())) == cfg["topk"]
    tw = np.array(jnp.asarray(tw, BF16).astype(F32))  # 1/8 is exact in BF16
    edge, body = _served_op_body()
    assert tokens > edge

    def run(x_in):
        ops = (
            jnp.asarray(x_in, BF16),
            jnp.asarray(w1, FP4),
            jnp.asarray(w2, FP4),
            jnp.asarray(s1, F32),
            jnp.asarray(s2, F32),
            jnp.asarray(tw, BF16),
            jnp.asarray(ids, jnp.int32),
        )
        return np.asarray(body(*ops, jnp.zeros((), jnp.int32)).astype(F32))

    _check_against_references(
        replay,
        f"B8-w4a8-{tokens}-same-x1.0",
        cfg,
        "w4a8",
        (w1, w2, s1, s2),
        x,
        x,
        tw,
        ids,
        run=run,
        ic=mod.ONE_CORE_NVFP4["i_chunk"],
        tile_min=mod.ONE_CORE_NVFP4["tile_min"],
        nc=mod.ONE_CORE_NVFP4["w2_n_chunk"],
        routed_scale=1.0,
        n_pad=0,
    )


def test_served_op_body_equals_the_direct_kernel_call(replay: _Replay):
    """Above its gate the op's body is the kernel with its one-core defaults and
    routed_scale 1.0, bit for bit."""
    cfg = SHAPE_B8
    w1, w2, s1, s2 = _weights(cfg, seed=3)
    x, _, tw, ids, _ = _served_routing(256, "zipf", 1.0, seed=5)
    ops = (
        jnp.asarray(x, BF16),
        jnp.asarray(w1, FP4),
        jnp.asarray(w2, FP4),
        jnp.asarray(s1, F32),
        jnp.asarray(s2, F32),
        jnp.asarray(tw, BF16),
        jnp.asarray(ids, jnp.int32),
    )
    from vllm_torchtpu.layers.adapter import moe_prefill_one_core

    got = moe_prefill_one_core._op_body(
        *ops,
        jnp.zeros((), jnp.int32),
        gate_edge=128,
        **moe_prefill_one_core._gmm_statics(topk=SHAPE_B8["topk"], activation="silu"),
    )
    want = mod.fused_moe_prefill_nvfp4_one_core(
        *ops,
        act_mode="w4a8",
        i_chunk=512,
        nb=4,
        tile_min=4096,
        w2_n_chunk=2048,
        routed_scale=1.0,
    )
    np.testing.assert_array_equal(np.asarray(got, F32), np.asarray(want, F32))
    assert np.isfinite(np.asarray(got, F32)).all()


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
def test_zero_weight_routes_give_exact_zeros(replay: _Replay, act_mode: str):
    """No valid route: no visit runs, the kernel writes only its zero rows, and
    every output row is exactly 0 (every route reads the zero rows)."""
    cfg = SHAPE_A
    w1, w2, s1, s2 = _weights(cfg, seed=8)
    x, tw, ids = _routing(512, cfg, "zero_weights", seed=9)
    got = _run_one_core(x, tw, ids, w1, w2, s1, s2, ic=cfg["ic"], act_mode=act_mode)
    assert np.isfinite(got).all() and np.all(got == 0)
    slab = replay.calls[-1]["slab"].reshape(-1, cfg["h"])
    routes = tw.size
    assert np.all(slab[routes : routes + nvfp4_kernel._ZERO_ROWS] == 0)
    assert np.isnan(
        np.delete(slab, np.s_[routes : routes + nvfp4_kernel._ZERO_ROWS], 0)
    ).all()


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
@pytest.mark.parametrize("tokens", [512, 1000])
def test_nan_poisoned_padding_rows_exact_zero(
    replay: _Replay, act_mode: str, tokens: int
):
    """Padded tokens (all routes weight 0, NaN / inf activations) come out exactly
    0 and finite; real tokens match the same-quantization math."""
    cfg = SHAPE_B
    w1, w2, s1, s2 = _weights(cfg, seed=10)
    x, tw, ids = _routing(tokens, cfg, "nan_padding", seed=11)
    pad = tokens // 4
    got = _run_one_core(x, tw, ids, w1, w2, s1, s2, ic=cfg["ic"], act_mode=act_mode)
    assert np.isfinite(got).all()
    assert np.all(got[-pad:] == 0)
    want = _ref_same_quant(x, tw, ids, w1, w2, s1, s2, ic=cfg["ic"], act_mode=act_mode)
    assert _rel_l2(got[:-pad], want[:-pad]) <= 2e-3


@pytest.mark.parametrize("tokens", [512, 1000])
def test_padded_routes_take_the_zero_rows_in_turn(
    replay: _Replay, monkeypatch: pytest.MonkeyPatch, tokens: int
):
    """Padded tokens' routes read the zero rows in turn, each row an equal share,
    and the output is bit for bit what one shared zero row gives."""
    cfg = SHAPE_B
    w1, w2, s1, s2 = _weights(cfg, seed=10)
    x, tw, ids = _routing(tokens, cfg, "nan_padding", seed=11)
    combine = nvfp4_kernel._combine_local
    calls = []

    def spy(slab, slab_row, coeff, **kw):
        calls.append((slab, np.asarray(slab_row), coeff, kw))
        return combine(slab, slab_row, coeff, **kw)

    monkeypatch.setattr(nvfp4_kernel, "_combine_local", spy)
    got = _run_one_core(x, tw, ids, w1, w2, s1, s2, ic=cfg["ic"], act_mode="w4a8")
    ((slab, slab_row, coeff, kw),) = calls
    routes = tw.size
    zero_rows = nvfp4_kernel._ZERO_ROWS
    invalid = slab_row[tw == 0]
    assert invalid.size > zero_rows
    assert np.all((invalid >= routes) & (invalid < routes + zero_rows))
    share = np.bincount(invalid - routes, minlength=zero_rows)
    assert share.max() - share.min() <= 1
    one_row = jnp.asarray(np.where(tw == 0, routes, slab_row))
    want = np.asarray(combine(slab, one_row, coeff, **kw), F32)
    spread = np.asarray(combine(slab, jnp.asarray(slab_row), coeff, **kw), F32)
    np.testing.assert_array_equal(spread, want)
    assert np.isfinite(got).all() and np.all(got[tw.sum(axis=1) == 0] == 0)


# ==============================================================================
# 3. TPU Mosaic lowering at abstract GLM-5.2 TP1 shapes (CPU, no allocation)
# ==============================================================================

_COLLECTIVES = (
    "all-reduce",
    "all_reduce",
    "reduce-scatter",
    "reduce_scatter",
    "all-gather",
    "all_gather",
    "collective-permute",
    "collective_permute",
)


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_tpu_lowering_glm52_tp1_one_core(
    monkeypatch: pytest.MonkeyPatch, tokens: int, act_mode: str
):
    _install_mock_tpu7x(monkeypatch)
    nvfp4_kernel.build_expert_kernel_nvfp4.cache_clear()
    prefill_v2.build_combine.cache_clear()
    args = _sds(tokens, GLM52_TP1)
    fn = jax.jit(
        lambda *a: mod.fused_moe_prefill_nvfp4_one_core(
            *a, act_mode=act_mode, routed_scale=ROUTED_SCALE
        )
    )
    tr = fn.trace(*args)
    hlo = tr.lower(lowering_platforms=("tpu",)).as_text()
    assert tr.out_info.shape == (tokens, 6144) and tr.out_info.dtype == BF16
    tile = 256 if tokens >= 4096 else 128
    rungs = mod.ONE_CORE_NVFP4["tall_rungs"] if tile == 256 else None
    tag = (
        f"fused_moe_prefill_nvfp4-t_{tokens}-e_256-i_2048-is_0-m_{tile}"
        f"-{act_mode}-nb{mod.ONE_CORE_NVFP4['nb']}-nc2048"
        + ("" if rungs is None else "-rg" + "_".join(map(str, rungs)))
        + "-ic512-skew"
    )
    assert tag in hlo
    # The expert kernel, then the local combine in one call over all the tokens:
    # chunk calls joined by a concatenate would let XLA fold the join into the
    # shared-expert fusion that follows, which overflows its scoped VMEM at 4096.
    assert hlo.count("tpu_custom_call") >= 2
    combines = re.findall(r'kernel_name = "(moe_v2_combine_[^"]+)"', hlo)
    assert len(combines) == 1, combines
    assert combines[0].startswith(f"moe_v2_combine_t{tokens}_k8_"), combines
    found = [c for c in _COLLECTIVES if c in hlo]
    assert not found, found


def test_one_core_combine_sums_all_tokens_in_one_call(monkeypatch: pytest.MonkeyPatch):
    """The one-core build's local combine at 4096 tokens is one flat combine
    call over all the tokens (t_local 4096, a size the chunked path never
    builds), bit-equal to the two 2048-token chunk calls it replaces. The flat
    combine kernel runs in Pallas interpret mode; invalid routes read the zero
    rows past the routes, as in the op."""
    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: 63 << 20)
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    tokens, topk, hidden = 4096, 8, 512
    routes = tokens * topk
    rng = np.random.default_rng(1234)
    slab = jnp.asarray(
        rng.standard_normal((routes + 16, hidden // 128, 128)).astype(np.float32), BF16
    )
    slab = slab.at[routes:].set(0)
    slab_row = rng.integers(0, routes, size=(tokens, topk)).astype(np.int32)
    invalid = rng.random((tokens, topk)) < 0.05
    slab_row[invalid] = routes
    coeff = (rng.uniform(0.0, 1.0, (tokens, topk)) * ROUTED_SCALE).astype(np.float32)
    coeff[invalid] = 0.0
    built = []
    build = prefill_v2.build_combine

    def counted_build(**kwargs):
        built.append(kwargs["t_local"])
        return build(**kwargs)

    monkeypatch.setattr(prefill_v2, "build_combine", counted_build)
    build.cache_clear()
    try:
        rows, weights = jnp.asarray(slab_row), jnp.asarray(coeff)
        whole = nvfp4_kernel._combine_local(slab, rows, weights, flat=True, whole=True)
        assert built == [tokens]
        chunked = nvfp4_kernel._combine_local(slab, rows, weights, flat=True)
        assert built == [tokens, 2048, 2048]
    finally:
        build.cache_clear()
    whole, chunked = np.asarray(whole), np.asarray(chunked)
    assert whole.shape == (tokens, hidden) and whole.dtype == BF16
    assert np.array_equal(whole.view(np.uint16), chunked.view(np.uint16))
    gathered = slab.reshape(-1, hidden)[slab_row].astype(F32)
    ref = np.asarray(jnp.sum(gathered * coeff[..., None], axis=1))
    assert np.all(np.isfinite(whole.astype(np.float32)))
    err = np.max(np.abs(whole.astype(np.float32) - ref))
    assert err <= 2.0**-7 * np.max(np.abs(ref)), err
