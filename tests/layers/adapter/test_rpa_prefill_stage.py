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
"""Which RPA kernels get a fixed-length PREFILL stage (chunk_prefill_size)."""

import inspect

import pytest

from vllm_torchtpu.layers.adapter import attention


def _params(impl):
    return inspect.signature(impl._kernel_entry).parameters


def _impl(cls, *, head_size=128, chunk_prefill_size=16, kernel_entry=None):
    impl = cls.__new__(cls)
    impl.head_size = head_size
    impl.chunk_prefill_size = chunk_prefill_size
    if kernel_entry is not None:
        impl._kernel_entry = kernel_entry
    return impl


@pytest.mark.parametrize("head_size", [128, 64], ids=["hd128", "hd64"])
@pytest.mark.parametrize(
    "kernel_entry",
    [None, attention._pallas_rpa_kernel_local],
    ids=["v3_sharded", "v3_local"],
)
def test_rpa_v3_entries_get_the_prefill_stage(kernel_entry, head_size):
    impl = _impl(
        attention.PallasAttentionBackendImpl,
        head_size=head_size,
        kernel_entry=kernel_entry,
    )
    assert impl._kernel_chunk_prefill_size(False, _params(impl)) == 16


@pytest.mark.parametrize(
    "impl",
    [
        # Batched RPA has no PREFILL stage (it folds PREFILL into MIXED).
        _impl(attention.PallasBatchedRPAAttentionBackendImpl),
        # Not requested.
        _impl(attention.PallasAttentionBackendImpl, chunk_prefill_size=None),
    ],
    ids=["batched", "unset"],
)
def test_other_kernels_get_no_prefill_stage(impl):
    assert impl._kernel_chunk_prefill_size(False, _params(impl)) is None


def test_pcp_streaming_gets_no_prefill_stage():
    impl = _impl(attention.PallasAttentionBackendImpl)
    assert impl._kernel_chunk_prefill_size(True, _params(impl)) is None


def test_replicated_batched_draft_on_local_v3_gets_the_stage():
    # The runner rebinds a replicated batched-RPA draft to the local RPA v3
    # kernel, which does have the stage.
    impl = _impl(
        attention.PallasBatchedRPAAttentionBackendImpl,
        kernel_entry=attention._pallas_rpa_kernel_local,
    )
    assert impl._kernel_chunk_prefill_size(False, _params(impl)) == 16


# --- TPU: the PREFILL stage through the real kernel entries -----------------

_Q_HEADS, _KV_HEADS, _PAGE = 8, 2, 128
# KV lengths span several 1024-token capped KV blocks on the local path.
_KV_LENS = (1300, 2600, 3100)


def _kernel_module(head_dim):
    # The entries run the hd64 kernel for head_dim 64, RPA v3 otherwise.
    from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel, kernel_hd64

    return kernel_hd64 if head_dim == 64 else kernel


def _prefill_stage_inputs(block, dtype, head_dim, seed=0):
    import jax.numpy as jnp
    import numpy as np

    rng = np.random.default_rng(seed)
    num_reqs = len(_KV_LENS)
    max_seqs = 8
    pages_per_seq = -(-max(_KV_LENS) // _PAGE)
    num_tokens = 128
    num_pages = max_seqs * pages_per_seq + 4

    def rand(shape):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    q = rand((num_tokens, _Q_HEADS, head_dim))
    k = rand((num_tokens, _KV_HEADS, head_dim))
    v = rand((num_tokens, _KV_HEADS, head_dim))
    kv_cache = rand(
        _kernel_module(head_dim).get_kv_cache_shape(
            num_pages, _PAGE, _KV_HEADS, head_dim, dtype
        )
    )
    pages = rng.permutation(num_pages)[: max_seqs * pages_per_seq]
    kv_lens = list(_KV_LENS) + [0] * (max_seqs - num_reqs)
    cu_q = [i * block for i in range(num_reqs + 1)]
    cu_q += [cu_q[-1]] * (max_seqs - num_reqs)
    return dict(
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=jnp.asarray(kv_lens, jnp.int32),
        page_indices=jnp.asarray(pages, jnp.int32),
        cu_q_lens=jnp.asarray(cu_q, jnp.int32),
        # Every request in the PREFILL segment, as DFlash routes them.
        distribution=jnp.asarray([0, num_reqs, num_reqs], jnp.int32),
        num_q=num_reqs * block,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("block", [5, 16])
@pytest.mark.parametrize("entry_name", ["local", "sharded"])
@pytest.mark.parametrize("head_dim", [128, 64], ids=["hd128", "hd64"])
def test_prefill_stage_matches_reference(
    monkeypatch, head_dim, entry_name, block, causal, dtype_name
):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.core import attention_interface

    # hd64 runs the PREFILL segment as MIXED without a chunk_prefill_size, so
    # a right output alone does not show that the stage ran.
    hd64_calls = []
    real_hd64 = attention_interface.ragged_paged_attention_hd64

    def spy_hd64(*args, **kwargs):
        hd64_calls.append(kwargs.get("chunk_prefill_size"))
        return real_hd64(*args, **kwargs)

    monkeypatch.setattr(attention_interface, "ragged_paged_attention_hd64", spy_hd64)

    dtype = getattr(jnp, dtype_name)
    x = _prefill_stage_inputs(block, dtype, head_dim)
    sm_scale = head_dim**-0.5
    entry = {
        "local": attention._pallas_rpa_kernel_local,
        "sharded": attention._pallas_rpa_kernel_default,
    }[entry_name]
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))

    # The kernels donate q/k/v/kv_cache; the reference below needs the
    # originals.
    new_kv, out = entry(
        x["kv_cache"].copy(),
        x["q"].copy(),
        x["k"].copy(),
        x["v"].copy(),
        x["kv_lens"],
        x["page_indices"],
        x["cu_q_lens"],
        x["distribution"],
        None,  # sinks
        None,  # q_scale
        None,  # k_scale
        None,  # v_scale
        mesh=mesh,
        sliding_window=None,
        sm_scale=sm_scale,
        soft_cap=None,
        skip_kv_update=False,
        use_causal_mask=causal,
        chunk_prefill_size=block,
    )

    # The kernel's pure-JAX reference in f32, on the f32 cache layout (1 value
    # per slot).
    p, ps, hp, pk, d = x["kv_cache"].shape
    ref_cache = x["kv_cache"].astype(jnp.float32).reshape(p, ps, hp * pk, 1, d)
    module = _kernel_module(head_dim)
    ref = (
        module.ref_ragged_paged_attention_hd64
        if head_dim == 64
        else module.ref_ragged_paged_attention
    )
    ref_out, ref_kv = ref(
        x["q"].astype(jnp.float32),
        x["k"].astype(jnp.float32),
        x["v"].astype(jnp.float32),
        ref_cache,
        x["kv_lens"],
        x["page_indices"],
        x["cu_q_lens"],
        x["distribution"],
        use_causal_mask=causal,
        sm_scale=sm_scale,
    )
    assert hd64_calls == ([block] if head_dim == 64 else [])
    n = x["num_q"]
    got = np.asarray(out[:n], np.float32)
    want = np.asarray(ref_out[:n], np.float32)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    # TPU matmuls run f32 at the default (bf16-pass) precision: ~2e-3 relative.
    assert rel < (5e-3 if dtype_name == "float32" else 2e-2), rel
    # The stage writes exactly the new K/V the reference writes.
    np.testing.assert_array_equal(
        np.asarray(new_kv.astype(jnp.float32).reshape(ref_kv.shape)),
        np.asarray(ref_kv),
    )


@pytest.mark.tpu_test
def test_hd64_prefill_stage_matches_mixed_with_sinks_and_sliding_window(
    monkeypatch,
):
    """A gpt-oss target layer (head_dim 64, causal, attention sinks, sliding
    window) gives the same output and cache for 1 + K token verify windows in
    the PREFILL stage as in MIXED, the stage they ran in before, bit for bit."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.core import attention_interface

    hd64_calls = []
    real_hd64 = attention_interface.ragged_paged_attention_hd64

    def spy_hd64(*args, **kwargs):
        hd64_calls.append(kwargs.get("chunk_prefill_size"))
        return real_hd64(*args, **kwargs)

    monkeypatch.setattr(attention_interface, "ragged_paged_attention_hd64", spy_hd64)

    block, head_dim = 8, 64
    x = _prefill_stage_inputs(block, jnp.bfloat16, head_dim)
    sinks = jnp.asarray(
        np.random.default_rng(1).standard_normal(_Q_HEADS, dtype=np.float32)
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    num_reqs = len(_KV_LENS)

    def run(chunk_prefill_size, distribution):
        return attention._pallas_rpa_kernel_default(
            x["kv_cache"].copy(),
            x["q"].copy(),
            x["k"].copy(),
            x["v"].copy(),
            x["kv_lens"],
            x["page_indices"],
            x["cu_q_lens"],
            jnp.asarray(distribution, jnp.int32),
            sinks,
            None,  # q_scale
            None,  # k_scale
            None,  # v_scale
            mesh=mesh,
            sliding_window=128,
            sm_scale=head_dim**-0.5,
            soft_cap=None,
            skip_kv_update=False,
            use_causal_mask=True,
            chunk_prefill_size=chunk_prefill_size,
        )

    stage_kv, stage_out = run(block, [0, num_reqs, num_reqs])
    mixed_kv, mixed_out = run(None, [0, 0, num_reqs])

    assert hd64_calls == [block, None]
    n = x["num_q"]
    # Bit-identical: each query row's softmax runs over the same KV blocks in
    # the same order; only the number of rows per tile differs.
    np.testing.assert_array_equal(
        np.asarray(stage_out[:n].astype(jnp.float32)),
        np.asarray(mixed_out[:n].astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(stage_kv.astype(jnp.float32)),
        np.asarray(mixed_kv.astype(jnp.float32)),
    )
