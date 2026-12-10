# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PLE_PREFILL_CONV / _GATE on TPU: numerics against the stock code, time.

Served geometry (Qwen3.8-Flash prefill, PP stage 0): hc 4 x 2560 = 10240 PLE
channels, history 9 rows (kernel 4, dilation 3), 14 request rows, steps of
3200 / 6400 / 8192 tokens.

- conv: ``short_conv`` flag off vs on, jitted: output and final window must
  agree bit for bit (signed zeros aside).
- gate: ``ple_gate`` against the jnp form of the served graph compiled by XLA,
  with its bf16 rounding points kept: share of (token, stream) rows that differ
  and the largest difference in bf16 steps, printed; bounded.
- time: one PLE apply (the two projections, gate and norms, conv, residual
  add) chained on device with the hidden state as carry; per-call time is the
  slope over 4, 12 and 24 chained calls (min of 5). Legs run A B B A (A =
  stock, B = both flags) and the A-A spread is printed. One PLEPF JSON line per
  measurement.
"""

import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp import ple_prefill
from vllm_torchtpu.kernels.qwen4_exp.ple import short_conv

HC, H, S, DIL = 4, 2560, 9, 3
C = HC * H
EPS = 1e-6

# name -> (tokens, row lengths, rows with a state slot, rows with initial state)
LAYOUTS = {
    "t6400_halving": (
        6400,
        [3200, 1600, 800, 400, 200, 100, 50, 25, 12, 8, 5, 0, 0, 0],
        [1] * 14,
        [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1],
    ),
    "t6400_two": (6400, [3200, 3197] + [0] * 12, [1] * 14, [1, 0] + [1] * 12),
    "t8192_mixed": (
        8192,
        [5000, 7, 2000, 3, 1000, 9, 100, 0, 1, 2, 4, 6, 8, 10],
        [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1],
    ),
    "t3200_one": (3200, [3200] + [0] * 13, [1] * 14, [1] * 14),
}


@pytest.fixture(autouse=True)
def _needs_tpu():
    # Checked per test, not at collection: collection must not start a backend.
    if jax.devices()[0].platform != "tpu":
        pytest.skip("needs a TPU device")


def _conv_case(name, seed=0):
    tokens, lengths, ids_on, initial = LAYOUTS[name]
    rng = np.random.default_rng(seed)
    count = len(lengths)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    active = np.asarray(ids_on, bool) & (np.diff(starts) > 0)
    return dict(
        x=jnp.asarray(rng.normal(size=(tokens, C)), jnp.bfloat16),
        weight=jnp.asarray(rng.normal(size=(C, 4)) * 0.5, jnp.bfloat16),
        history=jnp.asarray(rng.normal(size=(count, S, C)), jnp.bfloat16),
        starts=jnp.asarray(starts),
        slots=jnp.asarray(np.where(active, np.arange(count), -1).astype(np.int32)),
        initial=jnp.asarray(np.asarray(initial, bool)),
    )


def _conv(c):
    return short_conv(
        c["x"],
        c["weight"],
        c["history"],
        c["starts"],
        c["slots"],
        c["initial"],
        dilation=DIL,
        request_owned_history=True,
    )


def _differing(a, b):
    """Elements whose bits differ, signed zeros counted as equal."""
    a = np.asarray(a).view(np.uint16)
    b = np.asarray(b).view(np.uint16)
    both_zero = ((a & 0x7FFF) == 0) & ((b & 0x7FFF) == 0)
    return int(np.sum((a != b) & ~both_zero))


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_prefill_conv_bitwise_on_tpu(monkeypatch, name):
    case = _conv_case(name)
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(envs, "VLLM_TPU_PLE_PREFILL_CONV", flag)
        out[flag] = jax.block_until_ready(jax.jit(lambda c: _conv(c))(case))
    bad_out = _differing(out[True][0], out[False][0])
    bad_final = _differing(out[True][1], out[False][1])
    print(
        "PLEPF "
        + json.dumps(
            {
                "check": "conv",
                "layout": name,
                "output_differing": bad_out,
                "final_differing": bad_final,
            }
        ),
        flush=True,
    )
    assert bad_final == 0 and bad_out == 0


def _stock_gate(hidden, key, value, weights):
    """The torch gated_values + norm_conv equations on [T, hc, H], compiled by XLA, with
    a barrier at every bf16 value the served stage-0 forward materializes (fusions
    3305, 3765, 3279, 3329, 3278 of fp 2314946319390554801), so XLA cannot carry
    excess precision across them."""
    tokens = hidden.shape[0]
    f32 = jnp.float32
    w = weights.astype(f32)
    keep = jax.lax.optimization_barrier

    def norm(x, wv):
        xf = x.astype(f32).reshape(tokens, HC, H)
        variance = jnp.mean(xf * xf, -1, keepdims=True)
        n = (xf * jax.lax.rsqrt(variance + EPS)).reshape(tokens, C)
        return keep((n * (1.0 + wv)).astype(jnp.bfloat16))

    k = norm(key, w[1]).reshape(tokens, HC, H)
    q = norm(hidden, w[0]).reshape(tokens, HC, H)
    product = keep(k * q)
    dot = keep(product.astype(f32).sum(-1, keepdims=True).astype(jnp.bfloat16))
    # As the served graph has it (fused_computation.3765): the division by
    # sqrt(H) is a multiply by a bf16 constant, the gate ops run in bf16, the
    # sigmoid in f32.
    gate = dot * jnp.asarray(1.0 / math.sqrt(H), jnp.bfloat16)
    floor = jnp.asarray(1e-6, jnp.bfloat16)
    gate = jnp.sqrt(jnp.maximum(jnp.abs(gate), floor)) * jnp.sign(gate)
    sig = keep(jax.nn.sigmoid(gate.astype(f32)).astype(jnp.bfloat16))
    gated = keep((sig * value[:, None]).reshape(tokens, C))
    return gated, norm(gated, w[2])


def _gate_inputs(tokens, seed=0):
    rng = np.random.default_rng(seed)
    return (
        jnp.asarray(rng.normal(size=(tokens, C)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(tokens, C)) * 3.0, jnp.bfloat16),
        jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(3, C)) * 0.1, jnp.bfloat16),
    )


def _steps(a, b):
    def ordered(u):
        s = np.asarray(u).view(np.uint16).astype(np.int32)
        return np.where(s & 0x8000, 0x8000 - (s & 0x7FFF), 0x8000 + s)

    return np.abs(ordered(a) - ordered(b))


@pytest.mark.parametrize("tokens", [6400, 8192])
def test_prefill_gate_near_stock_on_tpu(tokens):
    args = _gate_inputs(tokens)
    tm = ple_prefill.gate_tile(tokens, C, H)
    got = jax.block_until_ready(
        jax.jit(lambda *a: ple_prefill.ple_gate(*a, eps=EPS, tm=tm))(*args)
    )
    want = jax.block_until_ready(jax.jit(_stock_gate)(*args))
    rec = {"check": "gate", "tokens": tokens, "tm": tm}
    for name, g, w in (("gated", got[0], want[0]), ("normed", got[1], want[1])):
        steps = _steps(g, w).reshape(tokens, HC, H)
        rec[name] = {
            "elements_differing": round(float(np.mean(steps > 0)), 5),
            "rows_differing": round(float(np.mean(steps.max(-1) > 0)), 5),
            "max_steps": int(steps.max()),
            "p999_steps": float(np.quantile(steps, 0.999)),
            "max_abs": float(
                np.max(np.abs(np.asarray(g, np.float32) - np.asarray(w, np.float32)))
            ),
        }
    print("PLEPF " + json.dumps(rec), flush=True)
    assert np.all(np.isfinite(np.asarray(got[0], np.float32)))
    # Measured on tpu7x (jax 0.11.2, libtpu 0.0.50): 11% of rows, max 2 steps each.
    assert rec["gated"]["rows_differing"] < 0.2 and rec["gated"]["max_steps"] <= 4
    assert rec["normed"]["rows_differing"] < 0.2 and rec["normed"]["max_steps"] <= 4


def _apply_inputs(name, seed=1):
    tokens = LAYOUTS[name][0]
    c = _conv_case(name, seed)
    rng = np.random.default_rng(seed + 7)
    return dict(
        hidden=jnp.asarray(rng.normal(size=(tokens, C)), jnp.bfloat16),
        emb=jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16),
        key_w=jnp.asarray(rng.normal(size=(H, C)) / math.sqrt(H), jnp.bfloat16),
        value_w=jnp.asarray(rng.normal(size=(H, H)) / math.sqrt(H), jnp.bfloat16),
        norm_w=jnp.asarray(rng.normal(size=(3, C)) * 0.1, jnp.bfloat16),
        conv_w=c["weight"],
        history=c["history"],
        starts=c["starts"],
        slots=c["slots"],
        initial=c["initial"],
    )


def _apply(hidden, k, gate_kernel):
    """hidden + PLE addend: projections, gate and norms, conv, masked sum (the served
    forward_with_history without the pool read / write)."""
    tokens = hidden.shape[0]
    key = jnp.dot(k["emb"], k["key_w"], preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    value = jnp.dot(k["emb"], k["value_w"], preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    if gate_kernel:
        tm = ple_prefill.gate_tile(tokens, C, H)
        gated, normed = ple_prefill.ple_gate(
            hidden, key, value, k["norm_w"], eps=EPS, tm=tm
        )
    else:
        gated, normed = _stock_gate(hidden, key, value, k["norm_w"])
    conv, _ = short_conv(
        normed,
        k["conv_w"],
        k["history"],
        k["starts"],
        k["slots"],
        k["initial"],
        dilation=DIL,
        request_owned_history=True,
    )
    t = jnp.arange(tokens)
    valid = t < k["starts"][-1]
    return hidden + jnp.where(valid[:, None], gated + conv, 0)


def _slope(fn, carry, consts, chains=(4, 12, 24), repeats=5):
    best = {}
    for n in chains:
        g = jax.jit(lambda c, k, n=n: jax.lax.fori_loop(0, n, lambda _, x: fn(x, k), c))
        jax.block_until_ready(g(carry, consts))
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            jax.block_until_ready(g(carry, consts))
            times.append(time.perf_counter() - t0)
        best[n] = min(times)
    slope, _ = np.polyfit(
        np.array(list(best), float), np.array(list(best.values()), float), 1
    )
    return round(slope * 1e6, 1)


def _leg(monkeypatch, conv, gate):
    monkeypatch.setattr(envs, "VLLM_TPU_PLE_PREFILL_CONV", conv)
    return lambda x, k: _apply(x, k, gate)


PARTS = {
    # name -> (conv flag, gate kernel)
    "A_stock": (False, False),
    "B_both": (True, True),
    "conv_only": (True, False),
    "gate_only": (False, True),
}


@pytest.mark.parametrize("name", ["t6400_halving", "t8192_mixed", "t3200_one"])
def test_prefill_ple_time_on_tpu(monkeypatch, name):
    k = _apply_inputs(name)
    hidden = k.pop("hidden")
    times = {}
    for leg in ("A_stock", "B_both", "B_both", "A_stock", "conv_only", "gate_only"):
        times.setdefault(leg, []).append(
            _slope(_leg(monkeypatch, *PARTS[leg]), hidden, k)
        )
    a, b = times["A_stock"], times["B_both"]
    rec = {
        "check": "time",
        "layout": name,
        "tokens": LAYOUTS[name][0],
        "us": times,
        "A_mean": round(float(np.mean(a)), 1),
        "B_mean": round(float(np.mean(b)), 1),
        "A_A_spread": round(abs(a[0] - a[1]), 1),
        "B_B_spread": round(abs(b[0] - b[1]), 1),
        "saving_us": round(float(np.mean(a) - np.mean(b)), 1),
        "device": str(jax.devices()[0]),
        "pid": os.getpid(),
    }
    print("PLEPF " + json.dumps(rec), flush=True)
    assert rec["B_mean"] < rec["A_mean"]
