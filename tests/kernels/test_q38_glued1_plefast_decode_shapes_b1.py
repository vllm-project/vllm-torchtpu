# SPDX-License-Identifier: Apache-2.0
"""q38 GLUED-1: VLLM_TPU_PLE_CONV_HISTORY_FAST at the served decode shapes.

The PLE conv is kernel 4, dilation 3 (state_len 9, tap distances 9 / 6 / 3 / 0). Decode
steps pass min(seats, T) request rows (pool.step_request_rows), so the fast branch's
condition `requests * distance < token_count` decides which taps change:

- B1 288 rows (k2, 96 live requests, 128 seats): only the distance-0 tap (3 history
  gathers of 288 rows instead of 4).
- B3 112 rows (k3, 28 live requests, 32 seats): distance 0 and distance 3 (32 * 3 = 96 < 112).
- B6-class 16 rows (k3, 4 live, 4 seats): distance 0 and distance 3 (4 * 3 = 12 < 16).

Each case checks the output and the updated history bit for bit against the key-off path,
and records the history-gather shapes the key-on path issues through gather_history_rows.
"""

import os as _q38_os

import jax.numpy as jnp
import numpy as np
import pytest

if _q38_os.environ.get("Q38_FORM", "").strip() not in ("b1", "b3", "d1121"):
    pytest.skip("needs Q38_FORM=b1, b3 or d1121 (the key exists only in those forms)", allow_module_level=True)

from vllm_torchtpu.kernels.qwen4_exp import ple

KERNEL, DILATION, CHANNELS = 4, 3, 128
STATE_LEN = (KERNEL - 1) * DILATION


def _case(tokens, seats, live, per_request, seed):
    rng = np.random.default_rng(seed)
    lengths = [per_request] * live + [0] * (seats - live)
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(lengths)]), jnp.int32)
    assert int(starts[-1]) <= tokens
    x = jnp.asarray(rng.normal(size=(tokens, CHANNELS)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(CHANNELS, KERNEL)), jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(seats, STATE_LEN, CHANNELS)), jnp.bfloat16)
    active = np.asarray(lengths) > 0
    slots = jnp.asarray(np.where(active, np.arange(seats), -1), jnp.int32)
    initial = jnp.asarray(rng.random(seats) > 0.1)
    return x, weight, history, starts, slots, initial


@pytest.mark.parametrize(
    ("name", "tokens", "seats", "live", "per_request", "expected_shapes"),
    [
        # B1: 128 * 3 = 384 >= 288, so only distance 0 is skipped; the 4th call is the
        # (dead in the speculative path) update gather.
        ("b1_288_k2", 288, 128, 96, 3, [(288,), (288,), (288,), (128, 9)]),
        # B3 (32 seats, 28 live as the B3 STEP cars): 32 * 3 = 96 < 112 takes the fast
        # branch at distance 3; 32 * 6 = 192 does not.
        ("b3_112_k3", 112, 32, 28, 4, [(112,), (112,), (32, 3), (32, 9)]),
        # B6-class: 4 * 3 = 12 < 16; 4 * 6 = 24 does not.
        ("b6_16_k3", 16, 4, 4, 4, [(16,), (16,), (4, 3), (4, 9)]),
    ],
)
def test_decode_shapes_bitwise_and_gathers(
    monkeypatch, name, tokens, seats, live, per_request, expected_shapes
):
    x, weight, history, starts, slots, initial = _case(
        tokens, seats, live, per_request, seed=tokens + seats
    )

    def run(flag):
        monkeypatch.setenv("VLLM_TPU_PLE_CONV_HISTORY_FAST", flag)
        return ple.short_conv(
            x, weight, history, starts, slots, initial,
            dilation=DILATION, request_owned_history=True,
        )

    monkeypatch.setenv("VLLM_TPU_PLE_HISTORY_ROW_KERNEL", "0")
    ref_out, ref_upd = run("0")

    seen = []

    def spy_gather(hist, rows):
        seen.append(tuple(rows.shape))
        flat = hist.reshape(hist.shape[0] * hist.shape[1], hist.shape[2])
        return flat[rows]

    monkeypatch.setattr(ple, "gather_history_rows", spy_gather)
    monkeypatch.setenv("VLLM_TPU_PLE_HISTORY_ROW_KERNEL", "1")
    out, upd = run("1")
    print(f"GLUED1_PLEFAST_SHAPES {name} {seen}")
    assert seen == expected_shapes, (name, seen)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), np.asarray(ref_out).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(upd).view(np.uint16), np.asarray(ref_upd).view(np.uint16)
    )

    # Key off with the row kernel: 4 tap gathers of `tokens` rows + the update gather.
    seen.clear()
    run("0")
    assert seen == [(tokens,)] * 4 + [(seats, 9)], (name, seen)
