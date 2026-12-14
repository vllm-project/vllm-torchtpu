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
"""ERNIE 5.5's kernel variants (``models/ernie55/kernels``): the SMEM-sized
compressor split, the fitted SparseCore gather batch and the sink fold."""

import importlib
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized
from jax._src import test_util as jtu

from vllm_torchtpu.kernels.deepseek_v4.compress_and_store import (
    kernel as compress_kernel,
)
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as shared_gather
from vllm_torchtpu.models.ernie55.kernels import (
    compress_and_store,
    native_sc_gather,
)
from vllm_torchtpu.models.ernie55.kernels.sparse_mla_sinks import (
    apply_attention_sinks,
)


def _record_calls(monkeypatch, module, name):
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        if module is compress_and_store:
            return args[0], kwargs.get("rope_cache")
        return args[0], args[1]

    monkeypatch.setattr(module, name, fake)
    return calls


def test_max_tokens_per_call_fits_half_of_smem(monkeypatch):
    # 33 state pages per HCA token (4-token state pages) + 4 words.
    monkeypatch.setattr(
        compress_and_store.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(smem_capacity_bytes=1 << 20),
    )
    cfgs = SimpleNamespace(
        pages_to_buffer_per_token=33, tile_sizes=SimpleNamespace(tile_n=4)
    )
    max_tokens = compress_and_store._max_tokens_per_call(cfgs)
    assert max_tokens == (1 << 20) // 2 // 4 // 37 // 4 * 4
    assert 2048 <= max_tokens < 8192


def _compress_args(num_tokens):
    return (
        jnp.zeros((4, 16, 1, 128), jnp.uint8),  # cache: 16-row pages
        jnp.arange(num_tokens, dtype=jnp.int32),
        jnp.zeros((8,), jnp.int32),
        jnp.zeros((num_tokens,), jnp.int32),
        jnp.arange(num_tokens, dtype=jnp.int32),
        jnp.ones((512,), jnp.float32),  # HCA head_dim
    )


@pytest.mark.parametrize("seq_along_lane", [False, True])
@pytest.mark.parametrize("num_tokens", [8, 20])
def test_compress_split_runs_tile_aligned_chunks(
    monkeypatch, num_tokens, seq_along_lane
):
    calls = _record_calls(
        monkeypatch, compress_and_store, "_shared_compress_norm_rope_store"
    )
    monkeypatch.setattr(compress_and_store, "_max_tokens_per_call", lambda _: 8)
    args = _compress_args(num_tokens)
    cos_sin = jnp.arange(num_tokens * 64, dtype=jnp.float32).reshape(num_tokens, 64)
    compress_and_store.compress_norm_rope_store(
        *args,
        block_table_stride=8,
        state_block_size=4,
        cos_sin=cos_sin,
        compress_ratio=128,
        overlap=False,
        name="hca",
        seq_along_lane=seq_along_lane,
    )
    if num_tokens <= 8 or seq_along_lane:
        # One call, unchanged.
        [(call_args, kwargs)] = calls
        assert kwargs["name"] == "hca"
        assert kwargs["seq_along_lane"] is seq_along_lane
        assert call_args[1].shape == (num_tokens,)
        return
    starts = [0, 8, 16]
    assert [kwargs["name"] for _, kwargs in calls] == [f"hca_{s}" for s in starts]
    for start, (call_args, kwargs) in zip(starts, calls):
        stop = min(start + 8, num_tokens)
        for i in (1, 3, 4):  # positions, token_to_req_indices, kv_slot_mapping
            np.testing.assert_array_equal(call_args[i], args[i][start:stop])
        np.testing.assert_array_equal(kwargs["cos_sin"], cos_sin[start:stop])
        assert "seq_along_lane" not in kwargs
        assert kwargs["block_table_stride"] == 8


@pytest.mark.parametrize(
    "out_size,requested,expected",
    [
        (64 * 2048, 16, 16),  # GLM-5.2: whole batches, unchanged
        (4 * 2048, 16, 4),  # clamped to the 4 atoms per owner it holds
        (64 * 2560, 16, 16),  # 80 atoms per owner
        (32 * 2560, 16, 8),  # 40 atoms per owner: largest power of two dividing
        (64 * 2176, 16, 4),  # 68 atoms per owner
        (16 * 2560, 1, 1),
    ],
)
def test_fit_atoms_per_batch_fills_whole_owner_batches(out_size, requested, expected):
    owners = 32
    atoms = native_sc_gather.fit_atoms_per_batch(out_size, requested, owners)
    assert atoms == expected
    assert out_size % (owners * shared_gather.OCCURRENCES_PER_ATOM * atoms) == 0


def test_gather_runs_shared_gather_at_fitted_batch(monkeypatch):
    calls = _record_calls(monkeypatch, native_sc_gather, "_shared_dsa_gather_native_sc")
    monkeypatch.setattr(native_sc_gather.pltpu, "get_tpu_info", lambda: None)
    owners = shared_gather.NUM_CORES * shared_gather.NUM_SUBCORES
    # ERNIE 5.5's DSA width (2048 + 128) at a small token bucket.
    out_size = owners * shared_gather.OCCURRENCES_PER_ATOM * 68
    native_sc_gather.dsa_gather_native_sc(
        "nope", "rope", "idx", out_size=out_size, atoms_per_batch=16, ring_slots=8
    )
    [(args, kwargs)] = calls
    assert args == ("nope", "rope", "idx")
    assert kwargs == dict(out_size=out_size, atoms_per_batch=4, ring_slots=8)


def test_install_rebinds_shared_kernels(monkeypatch):
    # Restored after the test.
    monkeypatch.setattr(
        compress_kernel,
        "compress_norm_rope_store",
        compress_kernel.compress_norm_rope_store,
    )
    monkeypatch.setattr(
        shared_gather, "dsa_gather_native_sc", shared_gather.dsa_gather_native_sc
    )
    compress_and_store.install()
    native_sc_gather.install()
    native_sc_gather.install()  # idempotent
    assert (
        compress_kernel.compress_norm_rope_store
        is compress_and_store.compress_norm_rope_store
    )
    assert shared_gather.dsa_gather_native_sc is native_sc_gather.dsa_gather_native_sc
    assert (
        compress_and_store._shared_compress_norm_rope_store
        is not compress_and_store.compress_norm_rope_store
    )


def test_sink_fold_matches_softmax_with_sink_in_denominator():
    rng = np.random.default_rng(0)
    tokens, heads, keys, dim = 3, 4, 7, 8
    scores = rng.normal(size=(tokens, heads, keys)) * 3
    values = rng.normal(size=(keys, dim))
    sinks = rng.normal(size=heads) * 2
    weights = np.exp(scores)
    out = (weights / weights.sum(-1, keepdims=True)) @ values
    lse = np.log(weights.sum(-1))
    expected = (weights @ values) / (weights.sum(-1) + np.exp(sinks))[..., None]
    got = apply_attention_sinks(
        jnp.asarray(out, jnp.float32),
        jnp.asarray(lse, jnp.float32),
        jnp.asarray(sinks, jnp.float32),
    )
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)


def test_sink_fold_zeroes_rows_without_keys():
    out = jnp.ones((2, 1, 4), jnp.bfloat16)
    lse = jnp.array([[jnp.finfo(jnp.float32).min], [0.0]], jnp.float32)
    got = apply_attention_sinks(out, lse, jnp.zeros((1,), jnp.float32))
    assert got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(got[0], np.float32), 0.0)
    np.testing.assert_allclose(np.asarray(got[1], np.float32), 0.5)


@pytest.mark.tpu_test
class Ernie55CompressSplitTest(jtu.JaxTestCase):
    @parameterized.named_parameters(
        (
            "hca",
            dict(
                num_tokens=256,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                physical_page_size=16,
                state_physical_page_size=256,
            ),
        ),
        (
            "csa",
            dict(
                num_tokens=128,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
            ),
        ),
    )
    def test_compress_store_split_into_smem_sized_calls(self, cfg):
        """A batch whose prefetch tables overflow SMEM runs as several calls
        (ERNIE 5.5 serves 8192-token HCA batches); the result is unchanged."""
        # Imported as a module so pytest does not collect its tests again here.
        harness = importlib.import_module(
            "tests.kernels.deepseek_v4.compress_store_test"
        )
        with (
            mock.patch.object(compress_and_store, "_max_tokens_per_call", lambda _: 12),
            mock.patch.object(
                compress_kernel,
                "compress_norm_rope_store",
                compress_and_store.compress_norm_rope_store,
            ),
        ):
            harness.CompressStoreTest.run_compress_store_correctness(self, **cfg)
