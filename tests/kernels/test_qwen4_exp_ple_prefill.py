# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PLE_PREFILL_CONV and VLLM_TPU_PLE_PREFILL_GATE against the stock PLE code.

Runs on CPU in TPU interpret mode, every call jitted as in serving.

The conv flag must leave ``short_conv``'s output and final window bitwise
unchanged: prefill layouts with requests shorter than the history, requests
whose first tokens straddle a row tile, idle rows, rows without initial
state, empty rows and a padded token tail.

The gate kernel is compared with the upstream torch code run eagerly in
torch (``Qwen4ExpPLELayer.gated_values`` and ``GroupedGemmaRMSNorm``), which
rounds to bf16 after every op. The kernel sums each norm's squares and the
key-query dot in another order, so a few outputs land one bf16 step away:
the test bounds the share of differing elements and their size.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp import ple_prefill
from vllm_torchtpu.kernels.qwen4_exp.ple import short_conv

STATE_LEN, DILATION = 9, 3


def _interpret():
    return pltpu.force_tpu_interpret_mode(pltpu.InterpretParams())


def _bits(a):
    return np.asarray(a).view(np.uint16)


def _conv_case(rng, lengths, ids_on, initial, tokens, channels):
    count = len(lengths)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    assert starts[-1] <= tokens
    lengths_a = starts[1:] - starts[:-1]
    active = np.asarray(ids_on, bool) & (lengths_a > 0)
    slots = np.where(active, np.arange(count), -1).astype(np.int32)
    return dict(
        x=jnp.asarray(rng.normal(size=(tokens, channels)), jnp.bfloat16),
        weight=jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16),
        history=jnp.asarray(
            rng.normal(size=(count, STATE_LEN, channels)), jnp.bfloat16
        ),
        starts=jnp.asarray(starts),
        slots=jnp.asarray(slots),
        initial=jnp.asarray(np.asarray(initial, bool)),
    )


def _conv(case):
    return short_conv(
        case["x"],
        case["weight"],
        case["history"],
        case["starts"],
        case["slots"],
        case["initial"],
        dilation=DILATION,
        request_owned_history=True,
    )


def _run_conv(monkeypatch, flag, case):
    monkeypatch.setattr(envs, "VLLM_TPU_PLE_PREFILL_CONV", flag)
    with _interpret():
        # A fresh function per flag value: jax caches traces by function and
        # the flag is read while tracing.
        return jax.block_until_ready(jax.jit(lambda c: _conv(c))(case))


CONV_LAYOUTS = {
    # long rows, short rows, an empty row, a padded tail
    "mixed": ([600, 300, 5, 3, 0, 50], [1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 1], 1024),
    # first tokens straddling the 256-row tiles (starts 250, 256, 512 - 4, 1020)
    "straddle": (
        [250, 6, 252, 4, 508, 4],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 1, 1],
        1024,
    ),
    # one request filling the step
    "single": ([2048], [1], [1], 2048),
    # fourteen rows, most shorter than the history, idle and empty ones
    "many": (
        [1, 2, 3, 9, 10, 8, 0, 400, 7, 1, 300, 0, 200, 20],
        [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1],
        [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
        1024,
    ),
}


@pytest.mark.parametrize("channels", [256, 5120])
@pytest.mark.parametrize("name", sorted(CONV_LAYOUTS))
def test_prefill_conv_matches_stock(monkeypatch, name, channels):
    lengths, ids_on, initial, tokens = CONV_LAYOUTS[name]
    case = _conv_case(
        np.random.default_rng(len(lengths) * 13 + channels),
        lengths,
        ids_on,
        initial,
        tokens,
        channels,
    )
    assert ple_prefill.conv_tiles(tokens, channels, STATE_LEN) is not None
    off_out, off_final = _run_conv(monkeypatch, False, case)
    on_out, on_final = _run_conv(monkeypatch, True, case)
    np.testing.assert_array_equal(_bits(on_final), _bits(off_final))
    np.testing.assert_array_equal(_bits(on_out), _bits(off_out))


def test_conv_tiles_skip_decode_buckets():
    assert ple_prefill.conv_tiles(512, 10240, STATE_LEN) is None
    assert ple_prefill.conv_tiles(6400, 10240, STATE_LEN) == (256, 2560)
    assert ple_prefill.conv_tiles(8192, 10240, STATE_LEN) == (256, 2560)
    assert ple_prefill.conv_tiles(3200, 10240, STATE_LEN) == (128, 2560)
    assert ple_prefill.conv_tiles(1000, 10240, STATE_LEN) is None


def _torch_gate(hidden, key, value, weights, hc, hidden_size, eps):
    """The served torch code, eager on CPU: upstream ``GroupedGemmaRMSNorm`` and the
    lines of ``Qwen4ExpPLELayer.gated_values`` (models/vllm/qwen4_exp/ple.py)."""
    from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm

    def t(a):
        return torch.from_numpy(np.asarray(a).view(np.uint16).view(np.int16)).view(
            torch.bfloat16
        )

    norms = []
    for w in weights:
        norm = GroupedGemmaRMSNorm(hc * hidden_size, eps, hidden_size, torch.bfloat16)
        norm.weight.data.copy_(t(w))
        norms.append(norm)
    with torch.no_grad():
        key_t, value_t = t(key), t(value)
        streams = (hc, hidden_size)
        k = norms[1](key_t).unflatten(-1, streams)
        q = norms[0](t(hidden)).unflatten(-1, streams)
        dot = (k * q).float().sum(dim=-1, keepdim=True).to(k.dtype)
        gate = dot / math.sqrt(hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value_t.unsqueeze(-2)).flatten(-2)
        normed = norms[2](gated)

    def back(x):
        return x.view(torch.int16).numpy().view(np.uint16)

    return back(gated), back(normed)


def _ulps(a, b):
    """bf16 steps between two bit arrays of finite values."""

    def ordered(u):
        s = u.astype(np.int32)
        return np.where(s & 0x8000, 0x8000 - (s & 0x7FFF), 0x8000 + s)

    return np.abs(ordered(a) - ordered(b))


def _jnp_gate(hidden, key, value, weights, hc, hidden_size, eps):
    """``gated_values`` and ``norm_conv`` as jnp ops on [T, hc, H], with each torch
    op's bf16 cast and the division by sqrt(H) as the served graph has it, a
    multiply by its bf16 reciprocal."""
    tokens = hidden.shape[0]
    w = weights.astype(jnp.float32)

    def norm(x, wv):
        xf = x.astype(jnp.float32).reshape(tokens, hc, hidden_size)
        variance = jnp.mean(xf * xf, -1, keepdims=True)
        n = (xf * jax.lax.rsqrt(variance + eps)).reshape(tokens, hc * hidden_size)
        return (n * (1.0 + wv)).astype(jnp.bfloat16)

    f32 = jnp.float32
    k = norm(key, w[1]).reshape(tokens, hc, hidden_size)
    q = norm(hidden, w[0]).reshape(tokens, hc, hidden_size)
    product = (k.astype(f32) * q.astype(f32)).astype(jnp.bfloat16)
    dot = jnp.sum(product.astype(f32), -1, keepdims=True).astype(jnp.bfloat16)
    inv_root = float(np.asarray(1.0 / math.sqrt(hidden_size), dtype=jnp.bfloat16))
    gate = (dot.astype(f32) * inv_root).astype(jnp.bfloat16)
    floor = float(np.asarray(1e-6, dtype=jnp.bfloat16))
    magnitude = jnp.maximum(jnp.abs(gate.astype(f32)), floor).astype(jnp.bfloat16)
    root = jnp.sqrt(magnitude.astype(f32)).astype(jnp.bfloat16)
    gate = (root.astype(f32) * jnp.sign(gate.astype(f32))).astype(jnp.bfloat16)
    sig = jax.nn.sigmoid(gate.astype(f32)).astype(jnp.bfloat16)
    gated = (sig.astype(f32) * value[:, None].astype(f32)).astype(jnp.bfloat16)
    gated = gated.reshape(tokens, hc * hidden_size)
    return gated, norm(gated, w[2])


def _gate_inputs(hidden_size, hc=4, tokens=1024):
    rng = np.random.default_rng(hidden_size)
    hidden = jnp.asarray(rng.normal(size=(tokens, hc * hidden_size)), jnp.bfloat16)
    key = jnp.asarray(rng.normal(size=(tokens, hc * hidden_size)) * 3.0, jnp.bfloat16)
    value = jnp.asarray(rng.normal(size=(tokens, hidden_size)), jnp.bfloat16)
    weights = jnp.asarray(rng.normal(size=(3, hc * hidden_size)) * 0.1, jnp.bfloat16)
    return hidden, key, value, weights


def _run_gate(hidden, key, value, weights, eps, tm):
    with _interpret():
        return jax.block_until_ready(
            jax.jit(lambda *a: ple_prefill.ple_gate(*a, eps=eps, tm=tm))(
                hidden, key, value, weights
            )
        )


@pytest.mark.parametrize("hidden_size", [256, 2560])
def test_prefill_gate_matches_jnp(hidden_size):
    """Same XLA semantics on both sides (interpret mode): the kernel's per-stream tiles
    compute the [T, hc, H] jnp equations; only the f32 sums' order differs, so a rare
    row's dot rounds the other way and the norms move by a bf16 step or two."""
    hc, eps = 4, 1e-6
    hidden, key, value, weights = _gate_inputs(hidden_size, hc)
    tm = ple_prefill.gate_tile(hidden.shape[0], hc * hidden_size, hidden_size)
    assert tm == 128
    gated, normed = _run_gate(hidden, key, value, weights, eps, tm)
    want = jax.jit(lambda *a: _jnp_gate(*a, hc, hidden_size, eps))(
        hidden, key, value, weights
    )
    tokens = hidden.shape[0]
    for name, got, want_bits, row_share, steps in (
        ("gated", gated, want[0], 0.1, 32),
        ("normed", normed, want[1], 0.25, 4),
    ):
        ulps = _ulps(_bits(got), _bits(want_bits)).reshape(tokens, hc, hidden_size)
        rows = float(np.mean(ulps.max(-1) > 0))
        print(
            f"PLEGATE-JNP {name} H={hidden_size}: rows {rows:.5f}, "
            f"max {int(ulps.max())}"
        )
        assert rows < row_share, (name, rows)
        assert ulps.max() <= steps, (name, int(ulps.max()))


def test_prefill_gate_near_torch():
    """Against the upstream torch code run eagerly. Fused XLA drops the bf16 casts
    between ops that eager torch keeps, and eager torch divides by sqrt(H) where
    the served graph multiplies by its bf16 reciprocal, so a row whose bf16 dot or
    gate rounds the other way has its stream's gated values one sigmoid step off
    (a few bf16 steps, more where the gate's sign flips near zero); the conv norm
    divides that scale out."""
    hc, eps, hidden_size = 4, 1e-6, 2560
    hidden, key, value, weights = _gate_inputs(hidden_size, hc)
    gated, normed = _run_gate(hidden, key, value, weights, eps, 128)
    want_gated, want_normed = _torch_gate(
        hidden, key, value, weights, hc, hidden_size, eps
    )
    tokens = hidden.shape[0]
    for name, got, want, row_share, steps in (
        ("gated", _bits(gated), want_gated, 0.25, 32),
        ("normed", _bits(normed), want_normed, 0.5, 4),
    ):
        ulps = _ulps(got, want).reshape(tokens, hc, hidden_size)
        rows = float(np.mean(ulps.max(-1) > 0))
        print(
            f"PLEGATE {name}: differing elements {float(np.mean(ulps > 0)):.5f}, "
            f"(token, stream) rows {rows:.5f}, max {int(ulps.max())} bf16 steps"
        )
        assert rows < row_share, (name, rows)
        assert ulps.max() <= steps, (name, int(ulps.max()))


def test_gate_tile_skips_decode_buckets():
    assert ple_prefill.gate_tile(256, 10240, 2560) == 0
    assert ple_prefill.gate_tile(6400, 10240, 2560) == 128
    assert ple_prefill.gate_tile(8192, 10240, 2560) == 128


def test_prefill_conv_engages(monkeypatch):
    """Flag on: the taps are one Pallas call and the per-token row gathers are gone."""
    lengths, ids_on, initial, tokens = CONV_LAYOUTS["mixed"]
    case = _conv_case(np.random.default_rng(0), lengths, ids_on, initial, tokens, 256)
    text = {}
    for flag in (False, True):
        monkeypatch.setattr(envs, "VLLM_TPU_PLE_PREFILL_CONV", flag)
        text[flag] = str(jax.make_jaxpr(lambda c: _conv(c))(case))
    assert "pallas_call" not in text[False] and "pallas_call" in text[True]
    # Stock: two [T, C] gathers a tap; flag on: none of [T, C] shape.
    assert text[False].count(f"bf16[{tokens},256] = gather") >= 4
    assert f"bf16[{tokens},256] = gather" not in text[True]
