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
"""VLLM_TPU_PLE_PREFILL_CONV against the stock PLE short_conv code.

Runs on CPU in TPU interpret mode, every call jitted as in serving.

The conv flag must leave ``short_conv``'s output and final window bitwise
unchanged: prefill layouts with requests shorter than the history, requests
whose first tokens straddle a row tile, idle rows, rows without initial
state, empty rows and a padded token tail.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental.kernels import ple_prefill
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.ple import short_conv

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
    monkeypatch.setenv("VLLM_TPU_PLE_PREFILL_CONV", "1" if flag else "0")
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


def test_prefill_conv_engages(monkeypatch):
    """Flag on: the taps are one Pallas call and the per-token row gathers are gone."""
    lengths, ids_on, initial, tokens = CONV_LAYOUTS["mixed"]
    case = _conv_case(np.random.default_rng(0), lengths, ids_on, initial, tokens, 256)
    text = {}
    for flag in (False, True):
        monkeypatch.setenv("VLLM_TPU_PLE_PREFILL_CONV", "1" if flag else "0")
        text[flag] = str(jax.make_jaxpr(lambda c: _conv(c))(case))
    assert "pallas_call" not in text[False] and "pallas_call" in text[True]
    # Stock: one [T, C] history gather a tap; flag on: none of [T, C] shape.
    assert text[False].count(f"bf16[{tokens},256] = gather") >= 4
    assert f"bf16[{tokens},256] = gather" not in text[True]
