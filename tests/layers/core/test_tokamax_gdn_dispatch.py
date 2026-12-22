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
"""CPU dispatch and TPU parity tests for opting into tokamax's GDN kernel."""

import inspect
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from kernels.gdn.v3.gdn_pool_state_utils import read_states, write_states

from vllm_torchtpu.layers.core import gdn_attention

NUM_SEQS = 4
NUM_TOKENS = 8
_CPU_GEOM = dict(n_kq=2, n_v=2, d_k=4, d_v=4, kernel_size=4)

# GQA + unified-pool geometry matching test_v3_pool_state_seam.py.
# d_k == d_v == 128 matches the TPU lane width (required by the unified pool),
# and 32 tokens exercises tokamax's 2D bfloat16 prefill path.
_TPU_GEOM = dict(n_kq=2, n_v=8, d_k=128, d_v=128, kernel_size=4)
_TPU_CONV_DIM = 2 * _TPU_GEOM["n_kq"] * _TPU_GEOM["d_k"] + (
    _TPU_GEOM["n_v"] * _TPU_GEOM["d_v"]
)  # 1536
_TPU_POOL_SPLIT, _TPU_POOL_KBS, _TPU_POOL_LANES = 3, 256, 256
_TPU_POOL_BLOCK_TOKENS = _TPU_POOL_SPLIT * _TPU_POOL_KBS  # 768
_TPU_STATE_SHAPES = dict(
    recurrent_shape=(_TPU_GEOM["n_v"], _TPU_GEOM["d_k"], _TPU_GEOM["d_v"]),
    conv_shape=(_TPU_GEOM["kernel_size"] - 1, _TPU_CONV_DIM),
)


def _model_mesh() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]), ("model",))


def _pcp_mesh() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("pcp", "tp"))


def _base_inputs() -> dict[str, jax.Array | None]:
    return dict(
        j_mixed_qkv=jnp.zeros((NUM_TOKENS, 24), jnp.bfloat16),
        j_b=jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        j_a=jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        j_conv_weight=jnp.zeros((24, 1, 4), jnp.bfloat16),
        j_conv_bias=None,
        j_A_log=jnp.zeros((2,), jnp.float32),
        j_dt_bias=jnp.zeros((2,), jnp.float32),
        state_indices=jnp.array([1, 2, 3, 0], jnp.int32),
        query_start_loc=jnp.array([0, 1, 2, 8, 8], jnp.int32),
        distribution=jnp.array([2, 2, 3], jnp.int32),
        seq_lens=jnp.array([10, 20, 32, 0], jnp.int32),
    )


def _split_inputs() -> dict[str, jax.Array | None]:
    return {
        **_base_inputs(),
        "conv_state": jnp.zeros((6, 3, 24), jnp.float32),
        "recurrent_state": jnp.zeros((6, 2, 4, 4), jnp.float32),
    }


def _pooled_inputs() -> dict[str, jax.Array | None]:
    return {**_base_inputs(), "recurrent_state": jnp.zeros((6, 4, 2, 8), jnp.bfloat16)}


type _BackendCall = tuple[int, dict[str, Any], dict[str, Any]]


def _patch_gdn_backends(
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_tag: float,
    tokamax_tag: float,
    extra_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[list[_BackendCall], list[_BackendCall]]:
    """Patch local v3 and tokamax wrappers while validating real signatures."""
    local_sig = inspect.signature(gdn_attention.gdn_v3_wrapper.fused_conv1d_gdn)
    tokamax_sig = inspect.signature(gdn_attention.tokamax_gdn_wrapper.fused_conv1d_gdn)
    local_calls: list[_BackendCall] = []
    tokamax_calls: list[_BackendCall] = []

    def _make_stub(sig, log, tag_base):
        def _stub(*args, **kwargs):
            # Bind against the unpatched signature on every call so any keyword
            # drift or positional shift fails immediately.
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            log.append((len(args), kwargs, dict(bound.arguments)))
            extra = 0 if extra_fn is None else extra_fn(kwargs)
            return args[3], jnp.full((NUM_TOKENS, 8), tag_base + extra, jnp.float32)

        return _stub

    monkeypatch.setattr(
        gdn_attention.gdn_v3_wrapper,
        "fused_conv1d_gdn",
        _make_stub(local_sig, local_calls, local_tag),
    )
    monkeypatch.setattr(
        gdn_attention.tokamax_gdn_wrapper,
        "fused_conv1d_gdn",
        _make_stub(tokamax_sig, tokamax_calls, tokamax_tag),
    )
    return local_calls, tokamax_calls


@pytest.mark.parametrize("use_tokamax", [False, True])
@pytest.mark.parametrize("with_read_offsets", [False, True])
def test_run_jax_gdn_attention_dispatches_and_passes_read_offsets_by_keyword(
    monkeypatch, use_tokamax, with_read_offsets
):
    """Separate-cache GDN selects the requested backend and binds read_offsets
    by keyword so tokamax's read_state_indices slot is never shifted."""
    local_calls, tokamax_calls = _patch_gdn_backends(
        monkeypatch,
        local_tag=100,
        tokamax_tag=200,
        extra_fn=lambda kw: (
            0 if kw["read_offsets"] is None else kw["read_offsets"].sum()
        ),
    )
    slot_read_offsets = (
        jnp.array([10, 1, 2, 3, 4, 5], jnp.int32) if with_read_offsets else None
    )
    _, output = gdn_attention.run_jax_gdn_attention(
        **_split_inputs(),
        slot_read_offsets=slot_read_offsets,
        **_CPU_GEOM,
        mesh=_model_mesh(),
        num_spec_tokens=1 if with_read_offsets else 0,
        use_tokamax=use_tokamax,
    )

    active, inactive = (
        (tokamax_calls, local_calls) if use_tokamax else (local_calls, tokamax_calls)
    )
    assert len(active) == 1 and not inactive
    num_pos, kwargs, bound = active[0]
    assert num_pos == 12
    assert (kwargs["read_offsets"] is None) is (not with_read_offsets)
    assert bound["read_offsets"] is kwargs["read_offsets"]
    if use_tokamax:
        assert bound["read_state_indices"] is None
        assert bound["ckpt_indices"] is None
    # state_indices = [1, 2, 3, 0] gathers [1, 2, 3, 10] -> sum = 16.
    assert float(output[0, 0]) == (200 if use_tokamax else 100) + (
        16 if with_read_offsets else 0
    )


@pytest.mark.parametrize("use_tokamax", [False, True])
@pytest.mark.parametrize("with_spec", [False, True])
def test_run_jax_gdn_attention_pooled_dispatches_with_keyword_spec_operands(
    monkeypatch, use_tokamax, with_spec
):
    """Pooled GDN forwards read_offsets and ckpt_indices by keyword to tokamax."""
    local_calls, tokamax_calls = _patch_gdn_backends(
        monkeypatch,
        local_tag=10,
        tokamax_tag=20,
        extra_fn=lambda kw: (
            0
            if kw["read_offsets"] is None
            else kw["read_offsets"].sum() + 100 * kw["ckpt_indices"].sum()
        ),
    )
    spec_kwargs = (
        dict(
            slot_read_offsets=jnp.array([1, 2, 3, 4, 0, 0], jnp.int32),
            ckpt_indices=jnp.ones((NUM_SEQS, 2), jnp.int32),
            num_spec_tokens=1,
        )
        if with_spec
        else {}
    )
    _, output = gdn_attention.run_jax_gdn_attention_pooled(
        **_pooled_inputs(),
        **spec_kwargs,
        **_CPU_GEOM,
        pool_block_tokens=4,
        recurrent_state_dtype=jnp.bfloat16,
        mesh=_model_mesh(),
        use_tokamax=use_tokamax,
    )

    active, inactive = (
        (tokamax_calls, local_calls) if use_tokamax else (local_calls, tokamax_calls)
    )
    assert len(active) == 1 and not inactive
    num_pos, kwargs, bound = active[0]
    assert num_pos == 12
    assert kwargs["recurrent_dtype"] == jnp.dtype(jnp.bfloat16)
    assert kwargs["conv_dtype"] == jnp.dtype(jnp.float32)
    assert (kwargs["read_offsets"] is None) is (not with_spec)
    assert (kwargs["ckpt_indices"] is None) is (not with_spec)
    assert bound["read_offsets"] is kwargs["read_offsets"]
    assert bound["ckpt_indices"] is kwargs["ckpt_indices"]
    if use_tokamax:
        assert bound["read_state_indices"] is None
    # state_indices [1, 2, 3, 0] gathers [2, 3, 4, 1] (sum 10); ckpt sum = 8.
    assert float(output[0, 0]) == (20 if use_tokamax else 10) + (
        810 if with_spec else 0
    )


def test_pooled_local_rejects_prefill_checkpoints_when_tokamax_enabled():
    """Passing internal prefill checkpoint tensors with use_tokamax fails loud."""
    inp = _pooled_inputs()
    with pytest.raises(NotImplementedError, match="TPU_USE_TOKAMAX_GDN=1"):
        gdn_attention.run_jax_gdn_attention_pooled_local(
            inp["j_mixed_qkv"],
            inp["j_b"],
            inp["j_a"],
            inp["recurrent_state"],
            inp["j_conv_weight"],
            None,
            inp["j_A_log"],
            inp["j_dt_bias"],
            inp["query_start_loc"],
            inp["state_indices"],
            inp["distribution"],
            inp["seq_lens"],
            prefill_ckpt_offsets=jnp.array([0, 0, 16, 0], jnp.int32),
            prefill_ckpt_indices=jnp.array([-1, -1, 5, -1], jnp.int32),
            **_CPU_GEOM,
            pool_block_tokens=4,
            use_tokamax=True,
        )


@pytest.mark.parametrize("use_tokamax", [False, True])
def test_pcp_tp_prefill_dispatches_to_requested_backend(monkeypatch, use_tokamax):
    """Separate-cache PCP prefill routes fused_conv1d_gdn to tokamax when opted in."""
    local_calls, tokamax_calls = _patch_gdn_backends(
        monkeypatch, local_tag=11.0, tokamax_tag=22.0
    )
    # XLA:CPU does not lower ragged_all_to_all; for pcp_size=1 the token
    # exchange is the identity on the reordered tensor.
    monkeypatch.setattr(
        gdn_attention,
        "_ragged_exchange_pcp_token_shards_for_head_shards",
        lambda tensor, *_args, **_kwargs: tensor,
    )
    _, output = gdn_attention.run_jax_gdn_attention_pcp_tp_prefill(
        **_split_inputs(),
        **_CPU_GEOM,
        pcp_size=1,
        interleave_size=4,
        mesh=_pcp_mesh(),
        use_tokamax=use_tokamax,
    )

    assert len(tokamax_calls) == (1 if use_tokamax else 0)
    assert len(local_calls) == (0 if use_tokamax else 1)
    assert float(output[0, 0, 0]) == (22.0 if use_tokamax else 11.0)


@pytest.fixture
def single_tpu_mesh() -> Mesh:
    # Keep device queries inside a fixture rather than a module-level skipif so
    # pytest collection never initializes the JAX backend (see tests/conftest.py).
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU backend")
    return Mesh(np.asarray(jax.devices()[:1]), ("model",))


def _tpu_activations(
    seed: int, num_tokens: int, *, with_conv_bias: bool = True
) -> dict[str, jax.Array | None]:
    keys = iter(jax.random.split(jax.random.key(seed), 7))
    n_v, ksz = _TPU_GEOM["n_v"], _TPU_GEOM["kernel_size"]

    def bf16(shape: tuple[int, ...]) -> jax.Array:
        return jax.random.normal(next(keys), shape, jnp.bfloat16)

    return dict(
        j_mixed_qkv=bf16((num_tokens, _TPU_CONV_DIM)),
        j_b=bf16((num_tokens, n_v)),
        j_a=bf16((num_tokens, n_v)),
        j_conv_weight=bf16((_TPU_CONV_DIM, 1, ksz)),
        j_conv_bias=bf16((_TPU_CONV_DIM,)) if with_conv_bias else None,
        j_A_log=jax.random.normal(next(keys), (n_v,), jnp.float32) * 0.2,
        j_dt_bias=jax.random.normal(next(keys), (n_v,), jnp.float32) * 0.2 - 1.0,
    )


def _check_tpu_parity(
    out_got: jax.Array,
    out_want: jax.Array,
    states_got: tuple[jax.Array, jax.Array],
    states_want: tuple[jax.Array, jax.Array],
    *,
    decode_end: int,
) -> None:
    assert out_got.dtype == out_want.dtype == jnp.bfloat16
    assert out_got.shape == out_want.shape
    for label, got, want in (
        ("decode_out", out_got[:decode_end], out_want[:decode_end]),
        ("prefill_out", out_got[decode_end:], out_want[decode_end:]),
        ("state_0", states_got[0], states_want[0]),
        ("state_1", states_got[1], states_want[1]),
    ):
        g = np.asarray(got, np.float32)
        w = np.asarray(want, np.float32)
        w_norm = float(np.linalg.norm(w))
        assert w_norm > 1e-1, f"{label} reference norm too small: {w_norm}"
        rel_l2 = float(np.linalg.norm(g - w)) / w_norm
        assert rel_l2 < 2e-2, f"{label} relative L2 error {rel_l2:.4g} >= 2e-2"
        np.testing.assert_allclose(g, w, rtol=3e-2, atol=3e-2, err_msg=label)


def _assert_tpu_parity(
    out_got: jax.Array,
    out_want: jax.Array,
    states_got: tuple[jax.Array, jax.Array],
    states_want: tuple[jax.Array, jax.Array],
    *,
    decode_end: int,
) -> None:
    _check_tpu_parity(out_got, out_want, states_got, states_want, decode_end=decode_end)
    # Must-fail control: zeroing one decode row must trip the parity check.
    with pytest.raises(AssertionError):
        _check_tpu_parity(
            out_got.at[0].set(0),
            out_want,
            states_got,
            states_want,
            decode_end=decode_end,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("with_conv_bias", "with_spec"),
    [(True, False), (False, False), (True, True)],
    ids=["with_bias", "no_bias", "spec_decode"],
)
def test_tpu_separate_cache_matches_local_v3(
    single_tpu_mesh, with_conv_bias, with_spec
):
    """TPU parity for separate-cache mixed decode + prefill and spec-decode."""
    if with_spec:
        # 2 verify windows (2 tok each) + 1 fresh prefill (28 tok) = 32 tokens.
        # Consecutive slot pairs: [1, 2], [3, 4], [5, 6]; seq 0 resumes from
        # offset 1 (slot 2), seq 1 from offset 0 (slot 3).
        num_blocks = 7
        active_slots = jnp.array([1, 2, 3, 4, 5], jnp.int32)
        untouched = (0, 6)
        decode_end = 4
        batch = dict(
            state_indices=jnp.array([1, 3, 5], jnp.int32),
            query_start_loc=jnp.array([0, 2, 4, 32], jnp.int32),
            distribution=jnp.array([2, 2, 3], jnp.int32),
            seq_lens=jnp.array([10, 12, 28], jnp.int32),
            slot_read_offsets=jnp.array([0, 1, 0, 0, 0, 0, 0], jnp.int32),
            num_spec_tokens=1,
        )
    else:
        num_blocks = 5
        active_slots = jnp.array([1, 2, 3, 4], jnp.int32)
        untouched = (0,)
        decode_end = 2
        batch = dict(
            state_indices=jnp.array([1, 2, 3, 4], jnp.int32),
            query_start_loc=jnp.array([0, 1, 2, 20, 32], jnp.int32),
            distribution=jnp.array([2, 2, 4], jnp.int32),
            seq_lens=jnp.array([10, 12, 18, 20], jnp.int32),
        )

    keys = jax.random.split(jax.random.key(101), 2)
    conv = jax.random.normal(keys[0], (num_blocks, *_TPU_STATE_SHAPES["conv_shape"]))
    rec = jax.random.normal(
        keys[1], (num_blocks, *_TPU_STATE_SHAPES["recurrent_shape"])
    )
    common = dict(
        **_tpu_activations(102, 32, with_conv_bias=with_conv_bias),
        **batch,
        **_TPU_GEOM,
        mesh=single_tpu_mesh,
    )
    (c_loc, r_loc), out_loc = gdn_attention.run_jax_gdn_attention(
        conv_state=jnp.copy(conv), recurrent_state=jnp.copy(rec), **common
    )
    (c_tk, r_tk), out_tk = gdn_attention.run_jax_gdn_attention(
        conv_state=jnp.copy(conv),
        recurrent_state=jnp.copy(rec),
        use_tokamax=True,
        **common,
    )

    _assert_tpu_parity(
        out_tk,
        out_loc,
        (c_tk[active_slots], r_tk[active_slots]),
        (c_loc[active_slots], r_loc[active_slots]),
        decode_end=decode_end,
    )
    for blk in untouched:
        np.testing.assert_array_equal(np.asarray(c_tk[blk]), np.asarray(conv[blk]))
        np.testing.assert_array_equal(np.asarray(r_tk[blk]), np.asarray(rec[blk]))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("recurrent_state_dtype", "with_spec"),
    [(jnp.float32, False), (jnp.bfloat16, False), (jnp.float32, True)],
    ids=["fp32_ssm", "bf16_ssm", "spec_decode"],
)
def test_tpu_pooled_matches_local_v3(
    monkeypatch, single_tpu_mesh, recurrent_state_dtype, with_spec
):
    """TPU parity for unified-pool GDN across SSM dtypes and spec-decode."""
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    if with_spec:
        # 2 verify windows (2 tok each) + 1 fresh prefill (28 tok) = 32 tokens.
        # Seq 0 resumes from ckpt col 1 (block 5); Seq 1 from col 0 (block 2).
        num_mgr = 8
        state_indices = jnp.array([1, 2, 7], jnp.int32)
        active_blocks = jnp.array([1, 2, 5, 6, 7], jnp.int32)
        untouched = (0, 3, 4)
        decode_end = 4
        batch = dict(
            query_start_loc=jnp.array([0, 2, 4, 32], jnp.int32),
            distribution=jnp.array([2, 2, 3], jnp.int32),
            seq_lens=jnp.array([10, 12, 28], jnp.int32),
            slot_read_offsets=jnp.array([0, 1, 0, 0, 0, 0, 0, 0], jnp.int32),
            ckpt_indices=jnp.array([[1, 5], [2, 6], [7, 0]], jnp.int32),
            num_spec_tokens=1,
        )
    else:
        num_mgr = 5
        state_indices = active_blocks = jnp.array([1, 2, 3, 4], jnp.int32)
        untouched = (0,)
        decode_end = 2
        batch = dict(
            query_start_loc=jnp.array([0, 1, 2, 20, 32], jnp.int32),
            distribution=jnp.array([2, 2, 4], jnp.int32),
            seq_lens=jnp.array([10, 12, 18, 20], jnp.int32),
        )

    keys = jax.random.split(jax.random.key(201), 2)
    n_act = int(active_blocks.size)
    init_ssm = jax.random.normal(
        keys[0], (n_act, *_TPU_STATE_SHAPES["recurrent_shape"])
    ).astype(recurrent_state_dtype)
    init_conv = jax.random.normal(keys[1], (n_act, *_TPU_STATE_SHAPES["conv_shape"]))
    pool_shape = (
        num_mgr * _TPU_POOL_SPLIT,
        _TPU_POOL_KBS,
        1,
        2,
        _TPU_POOL_LANES,
    )
    empty = jnp.asarray(
        np.random.default_rng(202).standard_normal(pool_shape), jnp.bfloat16
    )
    pool = write_states(
        empty,
        init_ssm,
        init_conv,
        active_blocks,
        split=_TPU_POOL_SPLIT,
        recurrent_dtype=recurrent_state_dtype,
    )
    common = dict(
        **_tpu_activations(203, 32, with_conv_bias=True),
        state_indices=state_indices,
        **batch,
        **_TPU_GEOM,
        pool_block_tokens=_TPU_POOL_BLOCK_TOKENS,
        recurrent_state_dtype=recurrent_state_dtype,
        mesh=single_tpu_mesh,
    )
    pool_loc, out_loc = gdn_attention.run_jax_gdn_attention_pooled(
        recurrent_state=jnp.copy(pool), **common
    )
    pool_tk, out_tk = gdn_attention.run_jax_gdn_attention_pooled(
        recurrent_state=jnp.copy(pool), use_tokamax=True, **common
    )

    def read(p):
        return read_states(
            p,
            active_blocks,
            split=_TPU_POOL_SPLIT,
            recurrent_dtype=recurrent_state_dtype,
            **_TPU_STATE_SHAPES,
        )

    _assert_tpu_parity(
        out_tk, out_loc, read(pool_tk), read(pool_loc), decode_end=decode_end
    )
    for blk in untouched:
        s = blk * _TPU_POOL_SPLIT
        assert jnp.array_equal(
            pool_tk[s : s + _TPU_POOL_SPLIT].view(jnp.int16),
            pool[s : s + _TPU_POOL_SPLIT].view(jnp.int16),
        )
