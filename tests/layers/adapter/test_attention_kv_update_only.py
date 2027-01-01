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
"""The RPA v3 `kv_update_only` mode through the Pallas attention backend."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3
from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.layers.core import attention_interface


def _impl(
    cls=attention.PallasAttentionBackendImpl,
    *,
    kernel_entry=None,
    head_size=128,
    requested=True,
    kv_sharing_target_layer_name=None,
    block_major=False,
    dense_bundle=False,
):
    # The fields the plain (no PCP, no DCP) initialize_kernel path reads.
    impl = cls.__new__(cls)
    impl.head_size = head_size
    impl.kv_cache_quantized_dtype = None
    impl.kv_sharing_target_layer_name = kv_sharing_target_layer_name
    impl._bm_kernel = block_major
    impl._bm_region = (0, SimpleNamespace()) if dense_bundle else None
    impl.sharded_draft_dcp = None
    impl.kv_update_only_requested = requested
    if kernel_entry is not None:
        impl._kernel_entry = kernel_entry
    return impl


def _initialize(monkeypatch, impl):
    monkeypatch.setattr(
        attention,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(vllm_config=None),
    )
    built = []
    impl._build_rpa_kernel = lambda *args, **kwargs: built.append(kwargs) or object()
    impl.initialize_kernel(SimpleNamespace())
    return [kwargs.get("kv_update_only", False) for kwargs in built]


@pytest.mark.parametrize(
    "kernel_entry",
    [None, attention._pallas_rpa_kernel_local],
    ids=["v3_sharded", "v3_local"],
)
def test_requested_rpa_v3_layer_builds_the_kv_update_only_kernel(
    monkeypatch, kernel_entry
):
    impl = _impl(kernel_entry=kernel_entry)
    assert _initialize(monkeypatch, impl) == [False, True]
    assert impl.has_kv_update_only_kernel


@pytest.mark.parametrize(
    "impl",
    [
        _impl(requested=False),
        _impl(attention.PallasBatchedRPAAttentionBackendImpl),
        _impl(head_size=64),
        _impl(kv_sharing_target_layer_name="layers.0"),
        _impl(block_major=True),
        _impl(dense_bundle=True),
    ],
    ids=["not_requested", "batched", "hd64", "kv_sharing", "block_major", "dense"],
)
def test_other_layers_build_no_kv_update_only_kernel(monkeypatch, impl):
    assert _initialize(monkeypatch, impl) == [False]
    assert not impl.has_kv_update_only_kernel


def test_forward_rejects_kv_update_only_without_the_kernel():
    impl = _impl()
    impl.has_kv_update_only_kernel = False
    with pytest.raises(NotImplementedError, match="has_kv_update_only_kernel"):
        impl.forward(None, None, None, None, None, None, kv_update_only=True)


@pytest.mark.parametrize("kv_update_only", [True, False])
@pytest.mark.parametrize(
    "entry",
    [attention._pallas_rpa_kernel_default, attention._pallas_rpa_kernel_local],
    ids=["sharded", "local"],
)
def test_rpa_v3_entry_forwards_kv_update_only(monkeypatch, entry, kv_update_only):
    """Each RPA v3 entry hands RPA v3 the flag through the real
    `_pallas_rpa_kernel_impl`, `attention` and `sharded_ragged_paged_attention`."""
    seen = []

    def spy(q, k, v, kv_cache, *args, **kwargs):
        seen.append(kwargs.get("kv_update_only", False))
        return q, kv_cache

    # The entries pass the adapter's name as `rpa_func`, and attention_interface
    # compares it with its own module global, so both point at the spy.
    monkeypatch.setattr(attention, "ragged_paged_attention", spy)
    monkeypatch.setattr(attention_interface, "ragged_paged_attention", spy)
    # The local entry caps its KV block from the default block sizes, which
    # need a TPU generation; any sizes do for a spied kernel.
    monkeypatch.setattr(
        rpa_v3,
        "get_default_block_sizes",
        lambda *args, **kwargs: dict(bq_sz=16, bkv_sz=16, bq_csz=16, bkv_csz=16),
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    x = jnp.zeros((2, 1, 128), jnp.bfloat16)
    cache = jnp.zeros(rpa_v3.get_kv_cache_shape(1, 16, 1, 128, jnp.bfloat16))
    ints = jnp.zeros((2,), jnp.int32)
    entry(
        cache, x, x, x, ints[:1], ints, ints, jnp.zeros((3,), jnp.int32),
        None, None, None, None,
        mesh=mesh, sliding_window=None, skip_kv_update=False,
        kv_update_only=kv_update_only,
    )  # fmt: skip
    assert seen == [kv_update_only]


def test_build_rpa_kernel_registers_a_separate_kv_update_only_op(monkeypatch):
    """The real build keys and registers a kv_update_only op of its own."""
    impl = _impl()
    impl.sliding_window = impl.logits_soft_cap = None
    impl.scale, impl.use_causal_mask = 1.0, True
    impl.kv_layout = batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE
    impl._pool_is_seq_along_lane, impl._subpage_split = False, 1
    impl._kernel_config_cache = {}
    monkeypatch.setattr(attention.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        attention.PallasAttentionBackendImpl, "_kernel_instance_counter", 0
    )
    monkeypatch.setattr(
        attention,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(vllm_config=None, mesh=None),
    )
    entry_kwargs = []

    def fake_jax_op(name, fn, **kwargs):
        entry_kwargs.append(fn.keywords)
        return SimpleNamespace(register_fake=lambda fake: None)

    monkeypatch.setattr(attention.pallas, "jax_op", fake_jax_op)
    # False first, so a key missing the flag returns the full-attention op.
    full = impl._build_rpa_kernel(None, None, None)
    update_only = impl._build_rpa_kernel(None, None, None, kv_update_only=True)

    assert update_only is not full
    assert len(attention.PallasAttentionBackendImpl._kernel_registry) == 2
    assert [kwargs.get("kv_update_only") for kwargs in entry_kwargs] == [None, True]


@pytest.mark.parametrize("head_dim, batched", [(64, False), (128, True)])
def test_sharded_attention_rejects_kv_update_only_outside_rpa_v3(head_dim, batched):
    x = jnp.zeros((1, 1, head_dim), jnp.bfloat16)
    ints = jnp.zeros((2,), jnp.int32)
    kwargs = {}
    if batched:
        kwargs["rpa_func"] = attention_interface.ragged_paged_attention_batched
    with pytest.raises(NotImplementedError, match="kv_update_only"):
        attention_interface.sharded_ragged_paged_attention(
            None, x, x, x, None, ints[:1], ints[:1], ints, ints, None,
            sm_scale=1.0, kv_update_only=True, **kwargs,
        )  # fmt: skip


# --- TPU: the cache matches a normal call through the real kernel entries -----

# 8 KV heads: an fp8 cache packs 4 K/V heads per row and still splits over 4.
_KV_HEADS, _Q_PER_KV, _HEAD_DIM, _PAGE, _BLOCK = 8, 2, 128, 128, 16
# Contexts that span several 1024-token KV blocks on the local path.
_CONTEXTS = (100, 1290, 2600, 3100)


def _run_entry(entry, mesh, kv_dtype, kv_update_only):
    rng = np.random.default_rng(0)
    num_reqs, max_seqs, num_tokens = len(_CONTEXTS), 8, 128
    pages_per_seq = -(-(max(_CONTEXTS) + _BLOCK) // _PAGE)
    num_pages = max_seqs * pages_per_seq + 4

    def rand(shape, dtype):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    q = rand((num_tokens, _KV_HEADS * _Q_PER_KV, _HEAD_DIM), jnp.bfloat16)
    k = rand((num_tokens, _KV_HEADS, _HEAD_DIM), kv_dtype)
    v = rand((num_tokens, _KV_HEADS, _HEAD_DIM), kv_dtype)
    kv_cache = rand(
        rpa_v3.get_kv_cache_shape(num_pages, _PAGE, _KV_HEADS, _HEAD_DIM, kv_dtype),
        kv_dtype,
    )
    pages = rng.permutation(num_pages)[: max_seqs * pages_per_seq]
    kv_lens = [c + _BLOCK for c in _CONTEXTS] + [0] * (max_seqs - num_reqs)
    cu_q = [i * _BLOCK for i in range(num_reqs + 1)]
    cu_q += [cu_q[-1]] * (max_seqs - num_reqs)
    # Requests in DECODE-free PREFILL and MIXED segments, as DFlash's context
    # update sees them on the target's verify metadata.
    distribution = [0, 2, num_reqs]
    new_kv, _ = entry(
        kv_cache,
        q,
        k,
        v,
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(cu_q, jnp.int32),
        jnp.asarray(distribution, jnp.int32),
        None,  # sinks
        None,  # q_scale
        None,  # k_scale
        None,  # v_scale
        mesh=mesh,
        sliding_window=None,
        sm_scale=_HEAD_DIM**-0.5,
        soft_cap=None,
        skip_kv_update=False,
        use_causal_mask=False,
        chunk_prefill_size=_BLOCK,
        kv_update_only=kv_update_only,
    )
    return np.asarray(jax.lax.bitcast_convert_type(new_kv, jnp.uint8))


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", [jnp.bfloat16, jnp.float8_e4m3fn], ids=str)
@pytest.mark.parametrize(
    "entry_name, tp",
    [
        ("local", 1),
        ("sharded", 2),
        pytest.param("sharded", 4, marks=pytest.mark.multichip),
    ],
)
def test_kv_update_only_entry_matches_normal_cache(entry_name, tp, kv_dtype):
    if jax.default_backend() != "tpu" or len(jax.devices()) < tp:
        pytest.skip(f"Requires {tp} TPU devices.")
    entry = {
        "local": attention._pallas_rpa_kernel_local,
        "sharded": attention._pallas_rpa_kernel_default,
    }[entry_name]
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:tp]), ("model",))
    want = _run_entry(entry, mesh, kv_dtype, kv_update_only=False)
    got = _run_entry(entry, mesh, kv_dtype, kv_update_only=True)
    assert np.array_equal(got, want), np.argwhere(got != want)[:10]
