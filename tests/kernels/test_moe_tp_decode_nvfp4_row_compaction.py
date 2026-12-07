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
"""Row-compaction levers of the NVFP4 W4A8 decode MoE op (CPU only).

Covers ``TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS``: env parsing, admission (row
buckets above the cap are not admitted) and the op body's dispatch (calls above
the cap, or padded above it, take the grouped-matmul path and a psum).

Covers the row-gathered schedule (``row_gather``,
``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER``): ``_kernel`` executed on CPU with
fake refs and DMAs (as ``test_cpu_kernel_fast_vs_slow_bitwise_and_dma_invariants``)
for both schedules at every row bucket, TP8- and EP2xTP4-style lanes and
uniform / sparse / hot-expert / clustered / tail / remote-only / padded /
tied routing, checking the owner accumulator and the output bit for bit. An
MXU dot row depends on its own LHS row only; XLA:CPU's FP8 dot does not
honour that across row counts (it splits K differently for 8..48 rows), so
the bitwise checks run the kernels' matmuls exactly (f64 products and sums of
FP8 values are exact) or as 8-row XLA:CPU dots.

Covers the compact schedule (``compact``, ``TPU_MOE_TP_DECODE_NVFP4_COMPACT``)
the same way against the dense schedule at every row bucket up to the DP
buckets' 192 rows, EP2xTP4-, EP4xTP4- and EP16-style lanes and the same
routings plus "warm" ones (slab rows past the straight-line ones; experts
routed more than 32 rows, which take the dense pass), its slot table, its VMEM
plan and admission at GLM-5.2 shapes, its TPU 7x lowering, the op body's
dispatch precedence and the env flags.
"""

import functools
from types import SimpleNamespace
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
    _load_runtime_modules,
    _new_routed_experts,
    _set_runner_quant_method,
    _set_runner_shared_experts,
    _tpu7x,
    _zeros_fp4,
)
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel_impl,
)

_MAX_ROWS_ENV = "TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS"


def test_max_rows_env_default_and_parsing(monkeypatch):
    env: Any = envs
    monkeypatch.delenv(_MAX_ROWS_ENV, raising=False)
    assert env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS == 0
    monkeypatch.setenv(_MAX_ROWS_ENV, "64")
    assert env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS == 64
    monkeypatch.setenv(_MAX_ROWS_ENV, "")
    assert env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS == 0
    monkeypatch.setenv(_MAX_ROWS_ENV, "-16")
    with pytest.raises(ValueError, match=_MAX_ROWS_ENV):
        _ = env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS


def _patch_tpu7x(monkeypatch):
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info

    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", lambda: info)


def test_row_cap_ok(monkeypatch):
    pm = _load_precedence_modules(monkeypatch)
    ok = pm.adapter._row_cap_ok
    assert all(ok(m, 0) for m in kernel.EXTENDED_ROW_BUCKETS)
    assert [m for m in kernel.EXTENDED_ROW_BUCKETS if ok(m, 64)] == [16, 32, 48, 64]
    assert [m for m in kernel.EXTENDED_ROW_BUCKETS if ok(m, 80)] == [
        16,
        32,
        48,
        64,
        80,
    ]
    assert not any(ok(m, 8) for m in kernel.EXTENDED_ROW_BUCKETS)


def _dispatch_harness(monkeypatch, inter: int = 256):
    """The NVFP4 op body with spies on its three paths (as
    ``test_m80_m96_tpu7x_lowering_and_pad_rows_dispatch``). ``run.row_gather``
    / ``run.compact`` hold whether the last kernel call asked for the
    row-gathered / compact schedule. inter: the rank's intermediate size (512:
    one expert per ring slot, as the compact schedule needs)."""
    pm = _load_precedence_modules(monkeypatch)
    _patch_tpu7x(monkeypatch)
    calls: list[tuple[str, int]] = []
    schedule_calls: list[tuple[bool, bool]] = []

    def _spy_decode(x_in, _sc, _b, n_valid, *_rest, **_kw):
        m = int(x_in.shape[0])
        calls.append(("decode", m))
        schedule_calls.append(
            (bool(_kw.get("row_gather", False)), bool(_kw.get("compact", False)))
        )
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
        max_rows: int,
        pad_rows: bool = False,
        rows_above_64: bool = False,
        pad_tail: int = 0,
        row_gather: bool = False,
        row_gather_min_rows: int = 48,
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
                max_rows=max_rows,
                row_gather=row_gather,
                row_gather_min_rows=row_gather_min_rows,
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
        last = schedule_calls[-1] if schedule_calls else (False, False)
        run.row_gather, run.compact = last
        return calls[0], np.asarray(out[0], dtype=np.float32)

    run.row_gather = False
    run.compact = False
    return run


def test_max_rows_op_body_dispatch(monkeypatch):
    """Calls above TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS (or padded above it) take
    the grouped-matmul path and a psum; calls at or below it, and every call
    with the cap off, keep the kernel."""
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    run = _dispatch_harness(monkeypatch)

    # Cap off: every bucket runs the kernel.
    for n_tok in kernel.ROW_BUCKETS:
        assert run(n_tok, max_rows=0)[0] == ("decode", n_tok)

    # Cap 64: 16..64 keep the kernel; 80 and 96 take the GMM path.
    for n_tok in (16, 32, 48, 64):
        assert run(n_tok, max_rows=64)[0] == ("decode", n_tok)
    for n_tok in (80, 96):
        assert run(n_tok, max_rows=64)[0] == ("tp_chain", n_tok)
    # Below the smallest bucket still pads to 16 and slices.
    tag, out = run(8, max_rows=64)
    assert tag == ("decode", 16)
    np.testing.assert_array_equal(out[:, 0], np.arange(1, 9, dtype=np.float32))

    # Padding never lifts a call above the cap.
    assert run(50, max_rows=64, pad_rows=True)[0] == ("decode", 64)
    assert run(70, max_rows=64, pad_rows=True)[0] == ("tp_chain", 70)
    assert run(50, max_rows=64, pad_rows=False)[0] == ("tp_chain", 50)
    tag, out = run(60, max_rows=64, pad_rows=True, pad_tail=3)
    assert tag == ("decode", 64)
    np.testing.assert_array_equal(
        out[:, 0], np.where(np.arange(60) < 57, np.arange(1, 61), 0).astype(np.float32)
    )

    # Extended buckets (TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64) under a cap.
    for n_tok in (112, 128):
        assert run(n_tok, max_rows=0, rows_above_64=True)[0] == ("decode", n_tok)
        assert run(n_tok, max_rows=96, rows_above_64=True)[0] == ("tp_chain", n_tok)
    assert run(96, max_rows=96, rows_above_64=True)[0] == ("decode", 96)

    # The prefill cut-over is unchanged.
    assert run(512, max_rows=64)[0] == ("prefill", 512)


def test_max_rows_composes_with_shared_cap(monkeypatch):
    """TPU_MOE_TP_DECODE_MAX_ROWS (both kernels) still applies; the tighter of
    the two caps wins."""
    run = _dispatch_harness(monkeypatch)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_MAX_ROWS", "48")
    assert run(48, max_rows=0)[0] == ("decode", 48)
    assert run(64, max_rows=0)[0] == ("tp_chain", 64)
    assert run(64, max_rows=80)[0] == ("tp_chain", 64)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_MAX_ROWS", "96")
    assert run(80, max_rows=64)[0] == ("tp_chain", 80)
    assert run(64, max_rows=64)[0] == ("decode", 64)


def _tp8_runner(rt):
    """A GLM-5.2 TP8 NVFP4 MoERunner, as the arming tests build it."""
    t = rt.torch
    VllmMoERunner = rt.moe_runner.VllmMoERunner
    qm = rt.nvfp4.VllmNvfp4MoEMethod(
        SimpleNamespace(group_size=16),
        SimpleNamespace(has_bias=False, is_act_and_mul=True),
    )
    qm._tpu_activation_str = "silu"
    layer = _new_routed_experts(rt, rt.nvfp4.RoutedExperts)
    layer.quant_method = qm
    layer.w13_weight = _zeros_fp4(t, 256, 6144, 256)
    layer.w2_weight = _zeros_fp4(t, 256, 256, 3072)
    layer.w13_weight_scale = t.ones(256, 12, 1, 512, dtype=t.float32)
    layer.w2_weight_scale = t.ones(256, 1, 1, 6144, dtype=t.float32)
    layer.e_score_correction_bias = t.zeros(256, dtype=t.float32)
    layer.global_num_experts = 256
    layer.use_grouped_topk = False
    layer.num_expert_group = 1
    layer.topk_group = 1
    layer.scoring_func = "sigmoid"
    layer.renormalize = True
    layer.custom_routing_function = None
    layer.routed_scaling_factor = 1.0
    r: Any = VllmMoERunner.__new__(VllmMoERunner)
    t.nn.Module.__init__(r)
    r.layer_name = "model.layers.3.mlp"
    r.routed_experts = layer
    _set_runner_quant_method(r, qm)
    r.moe_config = SimpleNamespace(
        experts_per_token=8,
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        moe_parallel_config=SimpleNamespace(
            use_ep=False,
            ep_size=1,
            tp_size=N_RANKS,
            dp_size=1,
            pcp_size=1,
            enable_eplb=False,
        ),
    )
    r.gate = object()
    r.shared_expert_gate = None
    r.routed_input_transform = None
    r.routed_output_transform = None
    r.router = object()
    r.routed_scaling_factor = 2.5
    _set_runner_shared_experts(r, "shared_mlp")
    return r


@pytest.mark.parametrize(
    "cap, rows_above_64, want",
    [
        ("", False, kernel.ROW_BUCKETS),
        ("0", True, kernel.EXTENDED_ROW_BUCKETS),
        ("64", False, (16, 32, 48, 64)),
        ("80", True, (16, 32, 48, 64, 80)),
        ("100", True, (16, 32, 48, 64, 80, 96)),
        ("8", False, ()),
    ],
)
def test_max_rows_admission(monkeypatch, cap, rows_above_64, want):
    """Admission drops the row buckets above the cap and records it in the
    op statics; a cap below every bucket refuses the layer."""
    rt = _load_runtime_modules(monkeypatch)
    t = rt.torch
    adapter = rt.adapter
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64", str(int(rows_above_64)))
    monkeypatch.setenv(_MAX_ROWS_ENV, cap)
    shared_tensors = (
        t.zeros(6144, 512, dtype=t.float8_e4m3fn),
        t.zeros(512, dtype=t.float32),
        t.zeros(256, 6144, dtype=t.float8_e4m3fn),
        t.zeros(6144, dtype=t.float32),
    )
    monkeypatch.setattr(
        adapter.fp8_decode, "_shared_slice", lambda _r: shared_tensors, raising=False
    )
    adm = adapter._admit(_tp8_runner(rt), N_RANKS)
    if not want:
        assert isinstance(adm, str) and "admits no token count" in adm
        return
    assert not isinstance(adm, str), adm
    assert adm.rows == tuple(want)
    assert adm.statics.max_rows == int(cap or 0)
    assert adm.statics.rows_above_64 is rows_above_64


# ---------------------------------------------------------------------------
# Row-gathered schedule: _kernel on CPU, bit for bit against the dense one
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
    row_gather,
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
    row_gather = row_gather and not compact
    rows = m + 8 if row_gather or compact else m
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
    elif row_gather:
        slots = nvfp4_kernel_impl._rg_slots(m)
        sched = [
            _FakeRef(np.array(jnp.zeros((m, h), FP8), copy=True)),
            _FakeRef(np.full((slots + 1, _E_PAD), -7, np.int32)),
            _FakeRef(np.full((slots + 1, _E_PAD), -7, np.int32)),
            sched_sem,
        ]
        xq = np.full((rows, h), np.nan, np.float32)
        xs = np.full((b13, rows, 128), np.nan, np.float32)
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
        row_gather=row_gather,
        compact=compact,
    )
    for sem in (ring_sem, shared_sem, hit_sem, sched_sem):
        for key, queue in sem.pending.items():
            assert not queue, f"unwaited DMA on {key}"
    return out, owner[:m], ring_sem.routed_dmas


def _rg_parity(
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
):
    """Dense vs row-gathered on one case: identical owner and output bits and
    ring DMAs; returns the two matmul logs."""
    cfg = _RG_CFGS[cfg_name]
    nv = m - 3 if nv is None else nv
    weights = _rg_weights(cfg, seed)
    routing = _rg_routing(cfg, m, mode, nv, seed + 1)
    logs, results = [], []
    for row_gather in (False, True):
        logs.append(cpu_kernel(matmul))
        results.append(
            _run_cpu_kernel(
                cfg,
                weights,
                routing,
                m,
                nv,
                row_gather=row_gather,
                fast=fast,
                w2_n_chunk=w2_n_chunk,
            )
        )
    (out_d, own_d, dma_d), (out_r, own_r, dma_r) = results
    assert dma_d == dma_r
    assert not np.isnan(own_d).any()
    np.testing.assert_array_equal(own_r.view(np.uint32), own_d.view(np.uint32))
    np.testing.assert_array_equal(out_r.view(np.uint16), out_d.view(np.uint16))
    assert np.all(out_d[nv:].view(np.uint16) == 0)
    return logs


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
                row_gather=False,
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


@pytest.mark.parametrize("m", [16, 32, 48, 64, 80, 96, 128])
@pytest.mark.parametrize("cfg_name", ["tp8", "ep2tp4"])
def test_row_gather_bitwise_vs_dense_every_bucket(cpu_kernel, cfg_name, m):
    """Uniform routing (64 experts, top-2: ~M / 32 rows per expert) with 3
    NaN padded rows, at every row bucket: same owner and output bits; from
    48 rows the gathered schedule does less matmul work than the dense one."""
    log_d, log_r = _rg_parity(cpu_kernel, cfg_name, m, "uniform", seed=m)
    if m >= 48:
        assert _lhs_rows(log_r) < _lhs_rows(log_d)
    gb = nvfp4_kernel_impl._rg_batch_groups(m)
    assert {r for r, _, _ in log_r} == {8 * gb}


@pytest.mark.parametrize(
    "cfg_name, m, mode",
    [
        ("tp8", 128, "hot"),
        ("ep2tp4", 128, "hot"),
        ("tp8", 48, "hot"),
        ("tp8", 96, "clustered"),
        ("ep2tp4", 64, "clustered"),
        ("tp8", 128, "adjacent"),
        ("tp8", 48, "adjacent"),
        ("ep2tp4", 96, "adjacent"),
        ("tp8", 80, "tail"),
        ("tp8", 16, "tail"),
        ("ep2tp4", 96, "remote_only"),
        ("tp8", 64, "ties"),
        ("ep2tp4", 112, "ties"),
        ("ep2tp4_b256", 80, "uniform"),
        ("tp8_h1024", 128, "uniform"),
    ],
)
def test_row_gather_bitwise_vs_dense_skewed_routing(cpu_kernel, cfg_name, m, mode):
    """A hot expert spanning every group (several gathered batches), experts
    confined to one group, an odd active count (tail lane), no local expert
    at all, tied scores, b2 = 2 and two K-blocks: same bits."""
    _rg_parity(cpu_kernel, cfg_name, m, mode, seed=7 * m)


@pytest.mark.parametrize("nv", [0, 1, 64])
def test_row_gather_bitwise_vs_dense_valid_rows(cpu_kernel, nv):
    """No valid row, one valid row, and every row valid."""
    _rg_parity(cpu_kernel, "tp8", 64, "uniform", nv=nv, seed=nv)


@pytest.mark.parametrize("cfg_name", ["tp8", "ep2tp4"])
def test_row_gather_bitwise_vs_dense_slow_schedule_and_chunks(cpu_kernel, cfg_name):
    """fast=False (conditional refills) and w2_n_chunk = h (one output chunk)."""
    _rg_parity(cpu_kernel, cfg_name, 96, "uniform", fast=False, seed=3)
    _rg_parity(cpu_kernel, cfg_name, 80, "hot", w2_n_chunk=512, seed=4)


@pytest.mark.parametrize("cfg_name, m", [("tp8", 64), ("ep2tp4", 128)])
def test_row_gather_bitwise_vs_dense_xla_cpu_dots(cpu_kernel, cfg_name, m):
    """XLA:CPU's own FP8 dot, run 8 rows at a time in both schedules."""
    _rg_parity(cpu_kernel, cfg_name, m, "uniform", matmul=_row_chunked_matmul, seed=5)


def test_row_gather_group_table_and_batches(cpu_kernel):
    """The batch geometry per row bucket, and a hot expert's batches: every
    listed group once, the dummy group in the unused slots."""
    assert [nvfp4_kernel_impl._rg_batch_groups(m) for m in (16, 32, 48, 128)] == [
        2,
        4,
        4,
        4,
    ]
    assert [nvfp4_kernel_impl._rg_slots(m) for m in kernel.EXTENDED_ROW_BUCKETS] == [
        2,
        4,
        8,
        8,
        12,
        12,
        16,
        16,
    ]
    log_d, log_r = _rg_parity(cpu_kernel, "ep2tp4", 128, "hot", seed=11)
    # Dense: every active expert's matmuls on all 128 rows. Gathered: 32-row
    # batches, four for the hot expert (16 groups), so strictly less work.
    assert {r for r, _, _ in log_d} == {128}
    assert {r for r, _, _ in log_r} == {32}
    assert _lhs_rows(log_r) < _lhs_rows(log_d)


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


@pytest.mark.parametrize(
    "cfg, four_slots_up_to",
    [(GLM52_TP8, 96), (GLM52_EP2TP4, 112)],
    ids=["tp8", "ep2tp4"],
)
def test_row_gather_admission_and_vmem_at_glm52_shapes(
    monkeypatch, cfg, four_slots_up_to
):
    """The row-gathered schedule admits every extended row bucket at GLM-5.2
    TP8 / EP2xTP4 shapes and stays below the VMEM cap; it keeps the 4-slot
    ring through 96 (TP8) / 112 (EP2xTP4) rows and 3 slots above, where its
    f32 copy of x no longer fits beside 4 slots. Kernel names gain -rg."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    cap = int(info.vmem_capacity_bytes * nvfp4_kernel_impl.VMEM_FRACTION)
    el = cfg["e"] // cfg["ep"]
    g = kernel.group_size(cfg["i"], el)
    for m in kernel.EXTENDED_ROW_BUCKETS:
        shapes = _glm_shapes(m, cfg)
        assert kernel.can_use_moe_tp_decode_nvfp4(
            *shapes,
            topk=cfg["topk"],
            n_ranks=N_RANKS,
            row_buckets=kernel.EXTENDED_ROW_BUCKETS,
            row_gather=True,
        )
        plan = nvfp4_kernel_impl._select_vmem_plan(
            m,
            cfg["h"],
            cfg["i"],
            cfg["h"] // cfg["b13"],
            cfg["i"] // cfg["b2"],
            g,
            cfg["e"],
            cfg["fs"],
            info,
            all_reduce.make_spec(N_RANKS, m, cfg["h"]),
            row_gather=True,
        )
        assert plan is not None and plan[2] <= cap
        assert plan[0] == (4 if m <= four_slots_up_to else 3)
    name = kernel.kernel_name(el, 64, 6144, cfg["i"], 256, N_RANKS, 256, True)
    assert not name.endswith("-rg")
    assert kernel.kernel_name(
        el, 64, 6144, cfg["i"], 256, N_RANKS, 256, True, row_gather=True
    ) == (name + "-rg")


def test_row_gather_tpu7x_lowering(monkeypatch):
    """The row-gathered kernel lowers for TPU 7x at GLM-5.2 TP8 / EP2xTP4
    shapes and the smallest and largest row buckets, named -rg, and refuses
    a row count that is not a multiple of 8."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    P = jax.sharding.PartitionSpec
    specs = (P("d"), P("d"), P(), P("d"), P("d"), P("d")) + (P("d"),) * 8
    for cfg, m in ((GLM52_TP8, 16), (GLM52_TP8, 128), (GLM52_EP2TP4, 80)):
        shapes = _glm_shapes(m, cfg)
        args = (
            *shapes[:3],
            sds((1,), jnp.int32),
            sds((1, 1), jnp.int32),
            sds((1, 1), jnp.int32),
            *shapes[3:],
        )

        def body(x, s, b, nv, r, e0, *ws, _topk=cfg["topk"]):
            return kernel.moe_tp_decode_nvfp4(
                x,
                s,
                b,
                nv[0],
                r.reshape(()),
                *ws,
                e0.reshape(()),
                routed_scale=ROUTED_SCALE,
                topk=_topk,
                n_ranks=N_RANKS,
                fast=True,
                hbm_operands=True,
                row_gather=True,
            )

        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
        assert "tpu_custom_call" in hlo
        assert f"-m_{m}-" in hlo and "-fast-rg" in hlo
    with pytest.raises(ValueError, match="multiple of 8"):
        jax.eval_shape(
            functools.partial(
                kernel.moe_tp_decode_nvfp4,
                routed_scale=ROUTED_SCALE,
                topk=8,
                n_ranks=N_RANKS,
                row_gather=True,
            ),
            sds((20, 6144), BF16),
            *_glm_shapes(20, GLM52_TP8)[1:3],
            sds((), jnp.int32),
            sds((), jnp.int32),
            *_glm_shapes(20, GLM52_TP8)[3:],
        )


def test_row_gather_op_body_dispatch(monkeypatch):
    """With the flag on the op body asks for the row-gathered schedule at row
    counts from the minimum (padded counts included) and for the dense one
    below it; with it off, never. The row cap still sends larger calls to the
    grouped-matmul path."""
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    run = _dispatch_harness(monkeypatch)
    for n_tok, want in ((16, False), (32, False), (48, True), (64, True), (96, True)):
        assert run(n_tok, max_rows=0, row_gather=True)[0] == ("decode", n_tok)
        assert run.row_gather is want
        run(n_tok, max_rows=0, row_gather=False)
        assert run.row_gather is False
    assert run(40, max_rows=0, pad_rows=True, row_gather=True)[0] == ("decode", 48)
    assert run.row_gather is True
    assert run(8, max_rows=0, row_gather=True)[0] == ("decode", 16)
    assert run.row_gather is False
    run(48, max_rows=0, row_gather=True, row_gather_min_rows=64)
    assert run.row_gather is False
    run(64, max_rows=0, row_gather=True, row_gather_min_rows=64)
    assert run.row_gather is True
    run(16, max_rows=0, row_gather=True, row_gather_min_rows=0)
    assert run.row_gather is True
    assert run(128, max_rows=0, rows_above_64=True, row_gather=True)[0] == (
        "decode",
        128,
    )
    assert run.row_gather is True
    assert run(80, max_rows=64, row_gather=True)[0] == ("tp_chain", 80)


@pytest.mark.parametrize(
    "flag, min_rows, want",
    [("", "", (False, 48)), ("1", "", (True, 48)), ("1", "64", (True, 64))],
)
def test_row_gather_env_and_admission(monkeypatch, flag, min_rows, want):
    """Env parsing and the op statics admission records (the admitted row
    buckets do not change)."""
    env: Any = envs
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER", flag)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS", min_rows)
    flag_parsed = env.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER
    min_rows_parsed = env.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS
    assert (flag_parsed, min_rows_parsed) == want
    rt = _load_runtime_modules(monkeypatch)
    t = rt.torch
    adapter = rt.adapter
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    monkeypatch.delenv(_MAX_ROWS_ENV, raising=False)
    shared_tensors = (
        t.zeros(6144, 512, dtype=t.float8_e4m3fn),
        t.zeros(512, dtype=t.float32),
        t.zeros(256, 6144, dtype=t.float8_e4m3fn),
        t.zeros(6144, dtype=t.float32),
    )
    monkeypatch.setattr(
        adapter.fp8_decode, "_shared_slice", lambda _r: shared_tensors, raising=False
    )
    adm = adapter._admit(_tp8_runner(rt), N_RANKS)
    assert not isinstance(adm, str), adm
    assert adm.rows == kernel.ROW_BUCKETS
    assert (adm.statics.row_gather, adm.statics.row_gather_min_rows) == want
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS", "-1")
    with pytest.raises(ValueError, match="ROW_GATHER_MIN_ROWS"):
        _ = env.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS


# ---------------------------------------------------------------------------
# Compact schedule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [16, 32, 48, 64, 96, 128, 160, 192])
@pytest.mark.parametrize("cfg_name", ["ep2tp4", "ep4tp4", "ep16"])
def test_compact_bitwise_vs_dense_every_bucket(cpu_kernel, cfg_name, m):
    """Uniform routing with 3 NaN padded rows at every row bucket up to the DP
    buckets' 192: same owner and output bits; every slab matmul is 32 rows,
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


GLM52_DP_EP4TP4 = dict(h=6144, e=256, i=512, fs=256, topk=8, b13=512, b2=512, ep=4)


def test_compact_admission_and_vmem_at_glm52_dp_shapes(monkeypatch):
    """At GLM-5.2 DP2 x TP8 EP4xTP4 shapes (16 ranks, 64 local experts) the
    compact schedule admits every DP row bucket below the VMEM cap and keeps
    3+ ring slots through 192 rows, where the row-gathered schedule drops to
    2; a layer with two experts per slot (TP8, I = 256) refuses it. Kernel
    names gain -cp (and not -rg)."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    cap = int(info.vmem_capacity_bytes * nvfp4_kernel_impl.VMEM_FRACTION)
    cfg, n = GLM52_DP_EP4TP4, 16
    for m in kernel.DP_ROW_BUCKETS:
        shapes = _glm_shapes(m, cfg)
        assert kernel.can_use_moe_tp_decode_nvfp4(
            *shapes,
            topk=8,
            n_ranks=n,
            ag_pairs=16,
            exchange_pieces=16,
            row_buckets=kernel.DP_ROW_BUCKETS,
            compact=True,
        ), m
        spec = all_reduce.make_spec(n, m, 6144, 16, 16)
        args = (m, 6144, 512, 12, 1, 1, 256, 256, info, spec)
        plan = nvfp4_kernel_impl._select_vmem_plan(
            *args, compact=True, local_experts=64
        )
        assert plan is not None and plan[2] <= cap and plan[0] >= 3, (m, plan)
        if m == 192:
            rg = nvfp4_kernel_impl._select_vmem_plan(*args, row_gather=True)
            assert rg is not None and rg[0] < plan[0], (rg, plan)
    assert not kernel.can_use_moe_tp_decode_nvfp4(
        *_glm_shapes(64, GLM52_TP8),
        topk=8,
        n_ranks=N_RANKS,
        row_buckets=kernel.EXTENDED_ROW_BUCKETS,
        compact=True,
    )
    name = kernel.kernel_name(64, 192, 6144, 512, 256, n, 256, True)
    assert kernel.kernel_name(
        64, 192, 6144, 512, 256, n, 256, True, row_gather=True, compact=True
    ) == (name + "-cp")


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
    its minimum row count (padded counts included), ahead of the row-gathered
    one, and for the row-gathered / dense one below it or with it off."""
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    run = _dispatch_harness(monkeypatch, inter=512)
    for n_tok, cp, rg in ((16, False, False), (48, False, True), (64, True, False)):
        assert run(n_tok, max_rows=0, row_gather=True, compact=True)[0] == (
            "decode",
            n_tok,
        )
        assert (run.compact, run.row_gather) == (cp, rg), n_tok
    run(96, max_rows=0, compact=True)
    assert (run.compact, run.row_gather) == (True, False)
    run(96, max_rows=0, compact=False)
    assert not run.compact
    run(48, max_rows=0, compact=True, compact_min_rows=48)
    assert run.compact
    assert run(40, max_rows=0, pad_rows=True, compact=True, compact_min_rows=48)[0] == (
        "decode",
        48,
    )
    assert run.compact
    assert run(80, max_rows=64, compact=True)[0] == ("tp_chain", 80)


def test_compact_op_body_two_experts_per_slot(monkeypatch):
    """Two experts per ring slot (I = 256): never compact; the row-gathered
    schedule where enabled."""
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    run = _dispatch_harness(monkeypatch, inter=256)
    run(64, max_rows=0, row_gather=True, compact=True)
    assert (run.compact, run.row_gather) == (False, True)
    run(64, max_rows=0, compact=True)
    assert (run.compact, run.row_gather) == (False, False)


@pytest.mark.parametrize(
    "flag, min_rows, want",
    [("", "", (False, 64)), ("1", "", (True, 64)), ("1", "96", (True, 96))],
)
def test_compact_env_and_admission(monkeypatch, flag, min_rows, want):
    """Env parsing and the op statics admission records."""
    env: Any = envs
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT", flag)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", min_rows)
    parsed = (
        env.TPU_MOE_TP_DECODE_NVFP4_COMPACT,
        env.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS,
    )
    assert parsed == want
    rt = _load_runtime_modules(monkeypatch)
    t = rt.torch
    adapter = rt.adapter
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    monkeypatch.delenv(_MAX_ROWS_ENV, raising=False)
    shared_tensors = (
        t.zeros(6144, 512, dtype=t.float8_e4m3fn),
        t.zeros(512, dtype=t.float32),
        t.zeros(256, 6144, dtype=t.float8_e4m3fn),
        t.zeros(6144, dtype=t.float32),
    )
    monkeypatch.setattr(
        adapter.fp8_decode, "_shared_slice", lambda _r: shared_tensors, raising=False
    )
    adm = adapter._admit(_tp8_runner(rt), N_RANKS)
    assert not isinstance(adm, str), adm
    assert (adm.statics.compact, adm.statics.compact_min_rows) == want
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


def test_k3_adapter_admission_and_dispatch(monkeypatch):
    """K3 env knobs (compact_rows=16, decode w2_n_chunk=1024, rs_pairs=16,
    ar_wire=int16) flow through _admit -> _OpStatics -> _op_body while keeping
    prefill's w2_n_chunk=2048 intact."""
    monkeypatch.setenv("TPU_MOE_TP_DECODE_AG_PAIRS", "16")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_EXCHANGE_PIECES", "16")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_RS_PAIRS", "16")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_AR_WIRE", "int16")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64", "1")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT", "1")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS", "64")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS", "16")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK", "1024")
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    monkeypatch.delenv(_MAX_ROWS_ENV, raising=False)

    rt = _load_runtime_modules(monkeypatch)
    t = rt.torch
    adapter = rt.adapter
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    shared_tensors = (
        t.zeros(6144, 512, dtype=t.float8_e4m3fn),
        t.zeros(512, dtype=t.float32),
        t.zeros(256, 6144, dtype=t.float8_e4m3fn),
        t.zeros(6144, dtype=t.float32),
    )
    monkeypatch.setattr(
        adapter.fp8_decode, "_shared_slice", lambda _r: shared_tensors, raising=False
    )
    adm = adapter._admit(_tp8_runner(rt), N_RANKS)
    assert not isinstance(adm, str), adm
    st = adm.statics
    assert st.ag_pairs == 16
    assert st.rs_pairs == 16
    assert st.ar_wire == "int16"
    assert st.compact is True
    assert st.compact_rows == 16
    assert st.decode_w2_n_chunk == 1024
    assert st.w2_n_chunk == 2048  # prefill default untouched
    assert 112 in adm.rows and 128 in adm.rows

    seen: list[dict[str, Any]] = []

    def _spy(x_in, *_a, **kw):
        seen.append({"m": int(x_in.shape[0]), **kw})
        return jnp.zeros_like(x_in)

    monkeypatch.setattr(adapter.kernel, "moe_tp_decode_nvfp4", _spy)
    body = adapter._op_body(st, n_ranks=N_RANKS, axis="d")
    weights = (
        jnp.zeros((16, 2048, 1024), FP4),
        jnp.zeros((16, 512, 2048), FP4),
        jnp.ones((16, 4, 1, 1024), F32),
        jnp.ones((16, 1, 1, 2048), F32),
        jnp.zeros((2048, 256), FP8),
        jnp.ones((256,), F32),
        jnp.zeros((128, 2048), FP8),
        jnp.ones((2048,), F32),
    )
    ops = (
        jnp.zeros((112, 2048), BF16),
        jnp.zeros((112, 16), F32),
        jnp.zeros((16,), F32),
        jnp.zeros((128,), dtype=jnp.bool_),
        *weights,
        jnp.zeros((1, 1), jnp.int32),
        jnp.zeros((1, 1), jnp.int32),
    )
    jax.vmap(body, axis_name="d")(*(jnp.stack([a, a]) for a in ops))
    assert len(seen) == 1
    assert seen[0]["m"] == 112
    assert seen[0]["compact"] is True
    assert seen[0]["compact_rows"] == 16
    assert seen[0]["w2_n_chunk"] == 1024
    assert seen[0]["ag_pairs"] == 16
    assert seen[0]["rs_pairs"] == 16
    assert seen[0]["ar_wire"] == "int16"
