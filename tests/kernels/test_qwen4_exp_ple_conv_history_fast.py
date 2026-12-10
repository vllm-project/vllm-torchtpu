# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PLE_CONV_HISTORY_FAST keeps the request-owned PLE conv bit-identical."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp import ple


@pytest.mark.parametrize("lengths", [[5, 0, 9, 1], [1, 1, 1, 1], [12, 3, 0, 0]])
@pytest.mark.parametrize("dilation", [1, 2])
def test_fast_history_is_bit_identical(monkeypatch, lengths, dilation):
    rng = np.random.default_rng(len(lengths) * 7 + dilation + sum(lengths))
    kernel, channels, padded = 4, 16, 32
    state_len = (kernel - 1) * dilation
    requests = len(lengths)
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(lengths)]), jnp.int32)
    x = jnp.asarray(rng.normal(size=(padded, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, kernel)), jnp.bfloat16)
    history = jnp.asarray(
        rng.normal(size=(requests, state_len, channels)), jnp.bfloat16
    )
    active = np.asarray(lengths) > 0
    active[-1] = False if requests > 2 else active[-1]
    slots = jnp.asarray(np.where(active, np.arange(requests), -1), jnp.int32)
    initial = jnp.asarray(rng.random(requests) > 0.3)

    def run(flag):
        monkeypatch.setenv("VLLM_TPU_PLE_CONV_HISTORY_FAST", flag)
        out, upd = ple.short_conv(
            x, weight, history, starts, slots, initial,
            dilation=dilation, request_owned_history=True,
        )
        return np.asarray(out, np.float32), np.asarray(upd, np.float32)

    base_out, base_upd = run("0")
    fast_out, fast_upd = run("1")
    np.testing.assert_array_equal(fast_out, base_out)
    np.testing.assert_array_equal(fast_upd, base_upd)


def _reference_conv(x, weight, history, starts, slots, initial, dilation, owned):
    """Per-request dense windows ``[history or 0, chunk rows]``, taps in order,
    and the history after each request's chunk."""
    x, history = np.asarray(x), np.asarray(history)
    weight = np.asarray(weight).astype(np.float32)
    state_len = history.shape[1]
    pre = np.zeros(x.shape, np.float32)
    valid = np.zeros(x.shape[0], bool)
    updated = np.zeros((len(slots),) + history.shape[1:], history.dtype)
    after = history.copy()
    for r, slot in enumerate(slots):
        first, end = starts[r], starts[r + 1]
        safe = min(max(slot, 0), history.shape[0] - 1)
        past = history[safe] if initial[r] else np.zeros_like(history[safe])
        window = np.concatenate([past, x[first:end]])
        updated[r] = window[len(window) - state_len :]
        if slot < 0 or end <= first:
            continue
        after[slot] = updated[r]
        window = window.astype(np.float32)
        for t in range(end - first):
            acc = np.zeros(x.shape[1], np.float32)
            for tap in range(weight.shape[-1]):
                acc = acc + window[t + tap * dilation] * weight[:, tap]
            pre[first + t] = acc
        valid[first:end] = True
    pre = jnp.asarray(pre).astype(jnp.bfloat16).astype(jnp.float32)
    out = np.asarray(jax.nn.silu(pre).astype(jnp.bfloat16))
    return np.where(valid[:, None], out, 0), updated if owned else after


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("fast", ["0", "1"])
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("select", [True, False])
def test_short_conv_matches_dense_reference(monkeypatch, seed, fast, owned, select):
    """Covers every tap row source: in-step shift, history, zero (no initial
    state), decode and verify rows, chunks shorter than a tap, padding; with
    per-request reads as selects and as gathers (``request_rows``)."""
    monkeypatch.setenv("VLLM_TPU_PLE_CONV_HISTORY_FAST", fast)
    monkeypatch.setattr(
        envs, "VLLM_TPU_GLUE_CUTS", "pleconvsel" if select else "", raising=False
    )
    rng = np.random.default_rng(seed)
    dilation, kernel, channels = 1 + seed % 3, 4, 16
    requests = int(rng.integers(1, 6))
    lengths = rng.integers(0, 12 if seed % 2 else 5, requests)
    tokens = int(lengths.sum() + rng.integers(1, 5))
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    x = jnp.asarray(rng.normal(size=(tokens, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, kernel)), jnp.bfloat16)
    history = jnp.asarray(
        rng.normal(size=(requests, (kernel - 1) * dilation, channels)), jnp.bfloat16
    )
    slots = np.where(rng.random(requests) < 0.8, np.arange(requests), -1)
    initial = rng.random(requests) < 0.7
    out, history_out = ple.short_conv(
        x,
        weight,
        history,
        jnp.asarray(starts),
        jnp.asarray(slots, jnp.int32),
        jnp.asarray(initial),
        dilation=dilation,
        request_owned_history=owned,
    )
    expected = _reference_conv(
        x, weight, history, starts, slots, initial, dilation, owned
    )
    for actual, want in zip((out, history_out), expected, strict=True):
        np.testing.assert_array_equal(
            np.asarray(actual).view(np.uint16), want.view(np.uint16)
        )


@pytest.mark.parametrize("tokens,requests", [(16, 16), (5, 3), (300, 16)])
def test_request_rows_select_matches_gather(monkeypatch, tokens, requests):
    monkeypatch.setattr(envs, "VLLM_TPU_GLUE_CUTS", "pleconvsel", raising=False)
    rng = np.random.default_rng(tokens + requests)
    req = jnp.asarray(rng.integers(0, requests, tokens), jnp.int32)
    column = jnp.asarray(rng.integers(0, 4, tokens), jnp.int32)
    tables = [
        jnp.asarray(rng.integers(-(2**31), 2**31 - 1, requests), jnp.int32),
        jnp.asarray(rng.random(requests) < 0.5),
        jnp.asarray(rng.integers(-(2**31), 2**31 - 1, (requests, 4)), jnp.int32),
    ]
    for table in tables:
        np.testing.assert_array_equal(ple.request_rows(table, req), table[req])
    table = tables[-1]
    np.testing.assert_array_equal(
        ple.request_rows(table, req, column), table[req, column]
    )


def test_fp8_decode_matches_rounded_widening():
    rng = np.random.default_rng(0)
    raw = jnp.asarray(rng.integers(0, 255, size=(8, 64)), jnp.uint8)
    raw = jax.lax.bitcast_convert_type(raw, jnp.int8)
    values = jax.lax.bitcast_convert_type(raw, jnp.float8_e4m3fn)
    scale = jnp.float32(0.37)
    ref = (values.astype(jnp.float32).astype(jnp.bfloat16) * scale.astype(
        jnp.bfloat16
    )).astype(jnp.bfloat16)
    out = ple.decode_embeddings(raw, scale)
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.asarray(ref, np.float32)
    )
