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
"""Tuned batched RPA prefill tiles: the table entry, and the heuristic elsewhere
and without the tuned tiles. Every fallback to the heuristic's tiles is logged
once, except at the shapes listed as keeping the heuristic's tiles."""

from types import SimpleNamespace
from unittest.mock import patch

import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import on_chip
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper


@pytest.fixture(autouse=True)
def warnings(monkeypatch):
    """The wrapper's warning_once messages, formatted."""
    seen = []
    monkeypatch.setattr(
        wrapper,
        "logger",
        SimpleNamespace(warning_once=lambda msg, *args: seen.append(msg % args)),
    )
    return seen


def _blocks(
    total_q_tokens=4352,
    num_q_heads=32,
    num_kv_heads=2,
    dtype_kv=jnp.float8_e4m3fn,
    tuned_tiles=True,
    page_size=128,
    vmem_limit_bytes=64 * 1024 * 1024,
    device_kind="TPU7x",
    sliding_window=None,
):
    # By default the PP=8 stage geometry: 32 q heads, 2 KV heads, head_dim 256,
    # fp8 KV, page 128, no sliding window.
    model = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=256,
        mask_value=-1e30,
        sliding_window=sliding_window,
    )
    serve = configs.ServingConfigs(
        num_seqs=32,
        page_size=page_size,
        total_q_tokens=total_q_tokens,
        num_page_indices=2048,
        dtype_q=jnp.bfloat16,
        dtype_kv=dtype_kv,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    with on_chip(device_kind):
        return wrapper.calculate_block_sizes(
            model,
            serve,
            vmem_limit_bytes,
            decode_query_size=4,
            tile_options=configs.TileOptions(tuned_tiles=tuned_tiles),
        )


def _heuristic(**kwargs):
    with patch.object(wrapper, "_TUNED_PREFILL_TILES", {}):
        return _blocks(**kwargs)


_KEY = (pltpu.ChipVersion.TPU_7X, 32, 2, 256, jnp.dtype(jnp.float8_e4m3fn))


def test_tuned_shape_takes_the_table_tiles():
    dec, pre = _heuristic()
    dec2, pre2 = _blocks()
    assert dec2 == dec
    assert pre2 == configs.BlockSizes(bq_sz=256, bq_c_sz=16, bkv_sz=1024, batch_size=1)
    assert pre2 != pre


@pytest.mark.parametrize("kwargs", [{"num_q_heads": 16}, {"num_kv_heads": 1}])
def test_other_shapes_keep_the_heuristic(kwargs):
    assert _blocks(**kwargs) == _heuristic(**kwargs)


def test_the_table_needs_the_tuned_tiles():
    # A model that does not ask for the tuned tiles gets the default heuristic's
    # tiles at the table's layer shape too.
    _, pre = _blocks(tuned_tiles=False)
    assert pre == configs.BlockSizes(bq_sz=256, bq_c_sz=64, bkv_sz=256, batch_size=1)


@pytest.mark.parametrize(
    ("tiles", "tokens", "bq", "bq_c"),
    [
        ((512, 128, 1024, 1), 100, 256, 128),
        # A bq_c larger than the clamped bq is cut to it.
        ((512, 512, 1024, 1), 100, 256, 256),
        # A bq_c below the clamped bq that does not divide it becomes their
        # greatest common divisor.
        ((1024, 384, 1024, 1), 300, 512, 128),
    ],
)
def test_table_tiles_clamp_bq_to_tokens(tiles, tokens, bq, bq_c):
    # A VMEM limit large enough that every case's clamped tiles fit.
    with patch.object(wrapper, "_TUNED_PREFILL_TILES", {_KEY: tiles}):
        _, pre = _blocks(total_q_tokens=tokens, vmem_limit_bytes=256 * 1024 * 1024)
    assert (pre.bq_sz, pre.bq_c_sz, pre.bkv_sz, pre.batch_size) == (bq, bq_c, 1024, 1)


def test_a_page_size_that_does_not_divide_bkv_takes_the_heuristic(warnings):
    _, pre = _blocks(page_size=2048)
    assert pre == _heuristic(page_size=2048)[1]
    assert any("page size" in w and "2048" in w for w in warnings), warnings


def test_an_e5m2_cache_takes_the_heuristic_and_logs_its_key(warnings):
    # The table's tiles were measured with an e4m3 cache.
    _, pre = _blocks(dtype_kv=jnp.float8_e5m2)
    assert pre == _heuristic(dtype_kv=jnp.float8_e5m2)[1]
    assert pre.bkv_sz != 1024
    assert any(
        "no tuned prefill tiles" in w and "float8_e5m2" in w for w in warnings
    ), warnings


def test_another_chip_takes_the_heuristic_and_logs_its_key(warnings):
    # The table was tuned on TPU7x only.
    _, pre = _blocks(device_kind="TPU v6e")
    assert pre == _heuristic(device_kind="TPU v6e")[1]
    assert any("no tuned prefill tiles" in w and "v6e" in w for w in warnings), warnings


def test_tiles_that_do_not_fit_the_vmem_limit_take_the_heuristic(warnings):
    # The entry's tiles need about 44 MiB by the heuristic's VMEM model, over
    # 80% of a 48 MiB limit.
    limit = 48 * 1024 * 1024
    _, pre = _blocks(vmem_limit_bytes=limit)
    assert pre == _heuristic(vmem_limit_bytes=limit)[1]
    assert pre.bkv_sz != 1024
    assert any("do not fit the VMEM limit" in w for w in warnings), warnings


def test_the_sliding_window_512_cap_takes_the_capped_heuristic(warnings):
    # On TPU7x, sliding_window=512 caps the heuristic's prefill bkv at 512
    # (calculate_block_sizes); the table's bkv of 1024 is over that cap, so
    # the layer gets the heuristic's tiles, within the cap, and the fallback
    # is logged.
    _, pre = _blocks(sliding_window=512)
    assert pre == _heuristic(sliding_window=512)[1]
    assert pre.bkv_sz <= 512
    assert any("prefill bkv cap 512" in w for w in warnings), warnings
    # sliding_window=1024 has no prefill cap, so the table's tiles stay.
    warnings.clear()
    assert _blocks(sliding_window=1024)[1] == _blocks()[1]
    assert not [w for w in warnings if "prefill tiles" in w], warnings


def test_the_table_entry_logs_nothing(warnings):
    _blocks()
    assert not [w for w in warnings if "prefill tiles" in w], warnings


@pytest.mark.parametrize("num_q_heads", [16, 4])
def test_the_measured_decode_shapes_keep_the_heuristic_without_a_log(
    warnings, num_q_heads
):
    # The decode legs' shapes on TPU7x: 16 q / 1 KV head (DP4 x TP2) and
    # 4 q / 1 KV head (TP8 and DCP4).
    for tokens in (16, 2048):
        kwargs = dict(total_q_tokens=tokens, num_q_heads=num_q_heads, num_kv_heads=1)
        assert _blocks(**kwargs) == _heuristic(**kwargs)
    assert not [w for w in warnings if "prefill tiles" in w], warnings


def test_a_miss_logs_once_per_shape(warnings):
    # The heuristic's tiles change with the token count; the miss line, which
    # warning_once prints once per distinct message, does not.
    v6e = "TPU v6e"
    _, small = _blocks(total_q_tokens=256, num_q_heads=4, device_kind=v6e)
    _, large = _blocks(total_q_tokens=4352, num_q_heads=4, device_kind=v6e)
    assert small != large
    misses = [w for w in warnings if "no tuned prefill tiles" in w]
    assert len(misses) == 2 and len(set(misses)) == 1, misses
