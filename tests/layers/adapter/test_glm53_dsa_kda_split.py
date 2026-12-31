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
"""The GLM-5.3 dsa split-owner pooled KDA path matches the single-owner one.

The split variant reads the SSM state from `main` and the conv state from
`aux`; the single-owner variant reads both from one pool page. With the same
fused-kernel stand-in and dense JAX twins of the pool adapters (both are
TPU-only Pallas kernels that interpret mode cannot run), both must produce the
same outputs and the same state bytes across prefill, decode and verify
windows. What is under test is the region addressing of `_pooled_kda_core`.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.gdn_pool_layout import derive_pooled_gdn_state_layout
from vllm_torchtpu.layers.adapter.custom_ops import kda_attention_op as kda

HEADS, DIM, TAPS = 2, 16, 4
ROW_WORDS = 128


def _fake_fused_core(lower_bound, eps, num_spec_tokens=0, transposed_state=False):
    """Deterministic stand-in: reads every state slot it is handed and
    rewrites it, so any gather/scatter mismatch shows up in outputs or state.
    The state layout is the kernel's business: this stand-in ignores it."""
    del lower_bound, eps, transposed_state

    def core(
        mixed_qkv,
        raw_gate,
        beta,
        output_gate,
        conv_state,
        recurrent_state,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        seq_lens,
        distribution,
        window_distribution=None,
        slot_read_offsets=None,
    ):
        del raw_gate, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight
        del seq_lens, distribution, window_distribution
        tokens = mixed_qkv.shape[0]
        req = jnp.clip(
            jnp.searchsorted(query_start_loc, jnp.arange(tokens), side="right") - 1,
            0,
            state_indices.shape[0] - 1,
        )
        slot = state_indices[req]
        if num_spec_tokens:
            slot = slot + slot_read_offsets[state_indices][req]
        conv_sum = conv_state.reshape(conv_state.shape[0], -1).sum(-1)
        ssm_sum = recurrent_state.reshape(recurrent_state.shape[0], -1).sum(-1)
        base = (conv_sum + 0.5 * ssm_sum)[slot]
        out = mixed_qkv[:, : HEADS * DIM].astype(jnp.float32) + base[:, None]
        out = out.reshape(tokens, HEADS, DIM).astype(mixed_qkv.dtype)
        new_conv = conv_state * 0.5 + 1.0
        new_ssm = recurrent_state * 0.25 + 2.0
        return out, new_conv, new_ssm

    return core


def _gather_region(
    pool,
    state_indices,
    *,
    tok0,
    ntok,
    out_dtype,
    out_lanes=None,
    split=1,
    num_valid=None,
    row_offset=0,
):
    assert split == 1 and pool.ndim == 3
    del num_valid
    region = pool[state_indices, tok0 : tok0 + ntok].astype(out_dtype)
    lanes = out_lanes or pool.shape[-1]
    region = region.reshape(state_indices.shape[0], -1, lanes)
    pad = jnp.zeros((row_offset, *region.shape[1:]), region.dtype)
    return jnp.concatenate([pad, region])


def _scatter_region(
    pool, vals, state_indices, *, tok0, ntok, split=1, num_valid=None, row_offset=0
):
    assert split == 1 and pool.ndim == 3
    del num_valid
    vals = vals[row_offset:].reshape(state_indices.shape[0], ntok, pool.shape[-1])
    return pool.at[state_indices, tok0 : tok0 + ntok].set(vals.astype(pool.dtype))


def _layouts():
    ssm_bytes = HEADS * DIM * DIM * 4
    conv_bytes = (TAPS - 1) * 3 * HEADS * DIM * 4
    single = derive_pooled_gdn_state_layout(
        ssm_bytes=ssm_bytes, conv_bytes=conv_bytes, token_bytes=512
    )
    return single, -(-ssm_bytes // 512), -(-conv_bytes // 512)


def _inputs(rng, tokens):
    def f(*shape):
        return jnp.asarray(rng.standard_normal(shape), jnp.float32)

    return dict(
        mixed_qkv=f(tokens, 3 * HEADS * DIM).astype(jnp.bfloat16),
        raw_gate=f(tokens, HEADS * DIM).astype(jnp.bfloat16),
        beta=f(tokens, HEADS).astype(jnp.bfloat16),
        output_gate=f(tokens, HEADS * DIM).astype(jnp.bfloat16),
        conv_weight=f(TAPS, 3, HEADS, DIM),
        a_log=f(HEADS),
        dt_bias=f(HEADS * DIM),
        norm_weight=f(DIM),
    )


@pytest.mark.parametrize("num_spec", [0, 3])
def test_split_conv_pool_matches_single_owner(monkeypatch, num_spec):
    monkeypatch.setattr(kda, "_build_fused_core", _fake_fused_core)
    monkeypatch.setattr(kda.pool_adapters, "gather_region", _gather_region)
    monkeypatch.setattr(kda.pool_adapters, "scatter_region", _scatter_region)
    single, ssm_rows, conv_rows = _layouts()
    rows = single.required_tokens  # ssm rows + pow2 conv rows
    num_blocks = 12
    rng = np.random.default_rng(num_spec)
    # fp32 owners: Pallas interpret mode cannot model the in-kernel bitcast
    # of the uint32 owners; the gather/scatter addressing is dtype-independent.
    pool = jnp.asarray(rng.standard_normal((num_blocks, rows, ROW_WORDS)), jnp.float32)
    main = pool[:, :ssm_rows]
    aux = pool[:, single.ssm_tokens : single.ssm_tokens + conv_rows]
    window = num_spec + 1
    steps = [
        # (query lens, state blocks)
        ([5, 3], [3, 7]),  # prefill-like
        ([1, 1, 1], [3, 7, 9]),  # decode
        ([window, window], [4, 8]),  # verify windows (or decode)
    ]
    for lens, blocks in steps:
        tokens = sum(lens)
        inputs = _inputs(rng, tokens)
        nreq = len(blocks)
        qsl = jnp.asarray(np.concatenate([[0], np.cumsum(lens)]), jnp.int32)
        state = jnp.asarray(blocks, jnp.int32)
        seq = jnp.asarray(lens, jnp.int32)
        dist = jnp.asarray([nreq, nreq, nreq], jnp.int32)
        extra = {}
        if num_spec:
            extra = dict(
                window_distribution=dist,
                slot_read_offsets=jnp.zeros((num_blocks,), jnp.int32),
                ckpt_indices=jnp.asarray(
                    [[b] + [b + 1 + i for i in range(num_spec)] for b in blocks],
                    jnp.int32,
                ),
            )
        common = dict(lower_bound=None, eps=1e-6, num_spec_tokens=num_spec)
        args = (
            inputs["mixed_qkv"],
            inputs["raw_gate"],
            inputs["beta"],
            inputs["output_gate"],
        )
        tail = (
            inputs["conv_weight"],
            inputs["a_log"],
            inputs["dt_bias"],
            inputs["norm_weight"],
            qsl,
            state,
            seq,
            dist,
        )
        out_a, pool = kda._pooled_kda_core(
            *args,
            pool,
            *tail,
            extra.get("window_distribution"),
            extra.get("slot_read_offsets"),
            extra.get("ckpt_indices"),
            pool_block_tokens=rows,
            **common,
        )
        out_b, main, aux = kda._pooled_kda_core(
            *args,
            main,
            *tail,
            extra.get("window_distribution"),
            extra.get("slot_read_offsets"),
            extra.get("ckpt_indices"),
            pool_block_tokens=ssm_rows,
            conv_pool=aux,
            **common,
        )
        np.testing.assert_array_equal(
            np.asarray(out_a.astype(jnp.float32)), np.asarray(out_b.astype(jnp.float32))
        )
        np.testing.assert_array_equal(np.asarray(pool[:, :ssm_rows]), np.asarray(main))
        np.testing.assert_array_equal(
            np.asarray(pool[:, single.ssm_tokens : single.ssm_tokens + conv_rows]),
            np.asarray(aux),
        )


def test_split_op_is_a_separate_program_that_donates_both_owners(monkeypatch):
    built = {}

    class _FakeOp:
        def __init__(self, name, fn, donate_argnums=()):
            built[name] = donate_argnums

        def register_fake(self, fn):
            return fn

    monkeypatch.setattr(kda.pallas, "jax_op", _FakeOp)
    impl = kda.build_kimi_split_pooled_kda_op(
        "model.layers.0.self_attn", lower_bound=None, eps=1e-6, num_spec_tokens=3
    )
    (name,) = built
    assert name.startswith("pallas::kimi_split_pooled_kda_fused_")
    assert built[name] == (4, 5) == impl.donate_argnums
    built.clear()
    kda.build_kimi_pooled_kda_op(
        "model.layers.0.self_attn",
        lower_bound=None,
        eps=1e-6,
        vllm_config=None,
        num_spec_tokens=3,
    )
    (name,) = built
    # The single-owner op keeps its name and donation (compile keys unchanged).
    assert name == (
        "pallas::kimi_pooled_kda_fused_model_layers_0_self_attn_conv_float32_window4"
    )
    assert built[name] == (4,)


def test_uint32_owners_go_to_the_kernel_in_place(monkeypatch):
    """On a decode step, uint32 owners holding each state from row 0 skip the
    gather: the fused kernel gets the owners themselves, with the request's own
    block ids."""
    heads, dim = 2, ROW_WORDS
    seen = {}

    def fake_core(lower_bound, eps, num_spec_tokens=0, **paged):
        seen.update(paged)

        def core(mixed_qkv, raw_gate, beta, output_gate, conv, rec, *rest, **_):
            seen["conv"], seen["rec"], seen["state_indices"] = conv, rec, rest[5]
            out = jnp.zeros((mixed_qkv.shape[0], heads, dim), mixed_qkv.dtype)
            return out, conv + 1, rec + 2

        return core

    def no_gather(*args, **kwargs):
        raise AssertionError("uint32 owners must not be gathered")

    monkeypatch.setattr(kda, "_build_fused_core", fake_core)
    monkeypatch.setattr(kda.pool_adapters, "gather_region", no_gather)
    monkeypatch.setattr(kda.pool_adapters, "scatter_region", no_gather)
    num_blocks, lens, blocks = 6, [1, 1], [5, 2]
    main = jnp.zeros((num_blocks, heads * dim, ROW_WORDS), jnp.uint32)
    aux = jnp.zeros((num_blocks, (TAPS - 1) * 3 * heads * dim // ROW_WORDS, ROW_WORDS))
    aux = aux.astype(jnp.uint32)
    tokens = sum(lens)
    state = jnp.asarray(blocks, jnp.int32)
    out, new_main, new_aux = kda._pooled_kda_core(
        jnp.zeros((tokens, 3 * heads * dim), jnp.bfloat16),
        jnp.zeros((tokens, heads * dim), jnp.bfloat16),
        jnp.zeros((tokens, heads), jnp.bfloat16),
        jnp.zeros((tokens, heads * dim), jnp.bfloat16),
        main,
        jnp.zeros((TAPS, 3, heads, dim), jnp.float32),
        jnp.zeros((heads,), jnp.float32),
        jnp.zeros((heads * dim,), jnp.float32),
        jnp.zeros((dim,), jnp.float32),
        jnp.asarray(np.concatenate([[0], np.cumsum(lens)]), jnp.int32),
        state,
        jnp.asarray(lens, jnp.int32),
        jnp.asarray([2, 2, 2], jnp.int32),
        lower_bound=None,
        eps=1e-6,
        pool_block_tokens=main.shape[1],
        conv_pool=aux,
    )
    assert seen["paged_state_shape"] == (heads, dim, dim)
    assert seen["paged_state_dtypes"] == (jnp.float32, jnp.float32)
    # Both split-pool branches must agree on the stored SSM layout.
    assert seen["transposed_state"] is True
    assert seen["conv"] is aux and seen["rec"] is main
    assert seen["state_indices"] is state
    assert out.shape == (tokens, heads, dim)
    np.testing.assert_array_equal(np.asarray(new_main), np.asarray(main + 2))
    np.testing.assert_array_equal(np.asarray(new_aux), np.asarray(aux + 1))


def test_in_place_kernel_gets_only_the_request_rows_a_token_can_fill(monkeypatch):
    """A decode bucket smaller than max_num_seqs: the request rows past the
    token count are padding, so the kernel gets the first `tokens` rows of the
    request metadata, unchanged."""
    heads, dim = 2, ROW_WORDS
    seen = {}

    def fake_core(lower_bound, eps, num_spec_tokens=0, **paged):
        def core(mixed_qkv, raw_gate, beta, output_gate, conv, rec, *rest, **_):
            seen["qsl"], seen["state_indices"], seen["seq_lens"] = rest[4:7]
            seen["distribution"] = rest[7]
            out = jnp.zeros((mixed_qkv.shape[0], heads, dim), mixed_qkv.dtype)
            return out, conv, rec

        return core

    monkeypatch.setattr(kda, "_build_fused_core", fake_core)
    # Two live decodes in a 4-token bucket, padded to 8 request rows.
    tokens = 4
    qsl = jnp.asarray([0, 1, 2, 2, 2, 2, 2, 2, 2], jnp.int32)
    state = jnp.asarray([5, 2, 0, 0, 0, 0, 0, 0], jnp.int32)
    seq_lens = jnp.asarray([7, 3, 0, 0, 0, 0, 0, 0], jnp.int32)
    main = jnp.zeros((6, heads * dim, ROW_WORDS), jnp.uint32)
    aux = jnp.zeros((6, (TAPS - 1) * 3 * heads * dim // ROW_WORDS, ROW_WORDS))
    out, _, _ = kda._pooled_kda_core(
        jnp.zeros((tokens, 3 * heads * dim), jnp.bfloat16),
        jnp.zeros((tokens, heads * dim), jnp.bfloat16),
        jnp.zeros((tokens, heads), jnp.bfloat16),
        jnp.zeros((tokens, heads * dim), jnp.bfloat16),
        main,
        jnp.zeros((TAPS, 3, heads, dim), jnp.float32),
        jnp.zeros((heads,), jnp.float32),
        jnp.zeros((heads * dim,), jnp.float32),
        jnp.zeros((dim,), jnp.float32),
        qsl,
        state,
        seq_lens,
        jnp.asarray([2, 2, 2], jnp.int32),
        lower_bound=None,
        eps=1e-6,
        pool_block_tokens=main.shape[1],
        conv_pool=aux.astype(jnp.uint32),
    )
    np.testing.assert_array_equal(seen["qsl"], qsl[: tokens + 1])
    np.testing.assert_array_equal(seen["state_indices"], state[:tokens])
    np.testing.assert_array_equal(seen["seq_lens"], seq_lens[:tokens])
    np.testing.assert_array_equal(seen["distribution"], [2, 2, 2])
    assert out.shape == (tokens, heads, dim)


def test_uint32_owners_go_to_the_kernel_in_place_in_mixed_steps(monkeypatch):
    """With more tokens than requests (a prefill chunk beside decodes) the
    uint32 owners still go to the fused kernel in place, with the requests'
    own block ids: no gather, no scatter."""
    heads, dim = 2, ROW_WORDS
    seen = {}

    def fake_core(lower_bound, eps, num_spec_tokens=0, **paged):
        seen.update(paged)

        def core(mixed_qkv, raw_gate, beta, output_gate, conv, rec, *rest, **_):
            seen["conv"], seen["rec"], seen["state_indices"] = conv, rec, rest[5]
            out = jnp.zeros((mixed_qkv.shape[0], heads, dim), mixed_qkv.dtype)
            return out, conv + 1, rec + 2

        return core

    def no_gather(*args, **kwargs):
        raise AssertionError("uint32 owners must not be gathered")

    monkeypatch.setattr(kda, "_build_fused_core", fake_core)
    monkeypatch.setattr(kda.pool_adapters, "gather_region", no_gather)
    monkeypatch.setattr(kda.pool_adapters, "scatter_region", no_gather)
    lens, blocks = [1, 4], [5, 2]
    main = jnp.zeros((6, heads * dim, ROW_WORDS), jnp.uint32)
    aux = jnp.zeros((6, (TAPS - 1) * 3 * heads * dim // ROW_WORDS, ROW_WORDS))
    aux = aux.astype(jnp.uint32)
    tokens = sum(lens)
    state = jnp.asarray(blocks, jnp.int32)
    out, new_main, new_aux = kda._pooled_kda_core(
        jnp.zeros((tokens, 3 * heads * dim), jnp.bfloat16),
        jnp.zeros((tokens, heads * dim), jnp.bfloat16),
        jnp.zeros((tokens, heads), jnp.bfloat16),
        jnp.zeros((tokens, heads * dim), jnp.bfloat16),
        main,
        jnp.zeros((TAPS, 3, heads, dim), jnp.float32),
        jnp.zeros((heads,), jnp.float32),
        jnp.zeros((heads * dim,), jnp.float32),
        jnp.zeros((dim,), jnp.float32),
        jnp.asarray(np.concatenate([[0], np.cumsum(lens)]), jnp.int32),
        state,
        jnp.asarray(lens, jnp.int32),
        jnp.asarray([1, 1, 2], jnp.int32),
        lower_bound=None,
        eps=1e-6,
        pool_block_tokens=main.shape[1],
        conv_pool=aux,
    )
    assert seen["paged_state_shape"] == (heads, dim, dim)
    assert seen["transposed_state"] is True
    assert seen["conv"] is aux and seen["rec"] is main
    assert seen["state_indices"] is state
    assert out.shape == (tokens, heads, dim)
    np.testing.assert_array_equal(np.asarray(new_main), np.asarray(main + 2))
    np.testing.assert_array_equal(np.asarray(new_aux), np.asarray(aux + 1))
