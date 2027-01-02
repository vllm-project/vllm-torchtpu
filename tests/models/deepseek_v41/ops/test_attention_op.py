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
"""FakeTensor, bridge forwarding, and TPU7x tests for DSv4.1 attention ops."""

import inspect
from collections.abc import Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from torch._dynamo import mark_dynamic
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

import vllm_torchtpu.models.deepseek_v41.ops as dsv41_ops
from vllm_torchtpu.models.deepseek_v41.kernels.sparse_mla import (
    gather_sparse_fp8_kv,
    sparse_mla_swa_attention,
    swa_attention,
)
from vllm_torchtpu.models.deepseek_v41.ops import (
    attention_op,
    dsv41_gather_sparse_fp8_kv,
    dsv41_pack_fp8_kv_rows,
    dsv41_sparse_mla_swa_attention,
    dsv41_swa_attention,
    dsv41_write_sub_rows_in_place,
)

HEAD_DIM = 512
ROW_WORDS = 128
ROPE_TOKENS_PER_ROW = 4


@pytest.fixture(autouse=True)
def _tpu7x_abstract_mesh(request: pytest.FixtureRequest) -> Iterator[None]:
    if jax.default_backend() == "tpu":
        yield
        return
    if request.node.get_closest_marker("tpu_test") is not None:
        pytest.skip("Requires TPU hardware backend")
    mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        yield


def test_should_export_single_bank_attention_ops_with_expected_signatures() -> None:
    assert attention_op.__all__ == [
        "dsv41_gather_sparse_fp8_kv",
        "dsv41_sparse_mla_swa_attention",
        "dsv41_swa_attention",
    ]
    assert "dsv41_gather_sparse_fp8_kv" in dsv41_ops.__all__
    assert "dsv41_sparse_mla_swa_attention" in dsv41_ops.__all__
    assert "dsv41_swa_attention" in dsv41_ops.__all__
    assert dsv41_ops.dsv41_gather_sparse_fp8_kv is dsv41_gather_sparse_fp8_kv
    assert dsv41_ops.dsv41_sparse_mla_swa_attention is dsv41_sparse_mla_swa_attention
    assert dsv41_ops.dsv41_swa_attention is dsv41_swa_attention

    gather_sig = inspect.signature(dsv41_gather_sparse_fp8_kv)
    assert list(gather_sig.parameters) == [
        "kv_pool",
        "rope_pool",
        "topk_indices",
        "block_tables",
        "cu_q_lens",
        "page_size",
    ]
    attn_sig = inspect.signature(dsv41_sparse_mla_swa_attention)
    assert list(attn_sig.parameters) == [
        "q",
        "gathered_nope",
        "gathered_rope",
        "topk_indices",
        "attention_sinks",
        "seq_lens",
        "cu_q_lens",
        "sm_scale",
        "swa_window",
        "swa_kv",
        "kv_compress_ratio",
        "swa_min_pos",
        "is_causal",
    ]
    assert attn_sig.parameters["swa_window"].default == 0
    assert attn_sig.parameters["swa_kv"].default is None
    assert attn_sig.parameters["kv_compress_ratio"].default == 1
    assert attn_sig.parameters["swa_min_pos"].default is None
    assert attn_sig.parameters["is_causal"].default is True

    swa_sig = inspect.signature(dsv41_swa_attention)
    assert list(swa_sig.parameters) == [
        "q",
        "swa_kv",
        "attention_sinks",
        "seq_lens",
        "cu_q_lens",
        "sm_scale",
        "swa_window",
        "swa_min_pos",
        "is_causal",
    ]
    assert swa_sig.parameters["swa_window"].default is inspect.Parameter.empty
    assert swa_sig.parameters["swa_min_pos"].default is None
    assert swa_sig.parameters["is_causal"].default is True


def test_should_not_donate_inputs_on_attention_ops() -> None:
    gather_op = attention_op._gather_sparse_fp8_kv_op  # noqa: SLF001 -- check jax_op donate config
    attn_op = attention_op._sparse_mla_swa_attention_op  # noqa: SLF001 -- check jax_op donate config
    swa_op = attention_op._swa_attention_op  # noqa: SLF001 -- check jax_op donate config
    assert list(gather_op._init_fn.donate_argnums) == []  # noqa: SLF001 -- JaxCustomOpDef holds JaxCallable
    assert list(attn_op._init_fn.donate_argnums) == []  # noqa: SLF001 -- JaxCustomOpDef holds JaxCallable
    assert list(swa_op._init_fn.donate_argnums) == []  # noqa: SLF001 -- JaxCustomOpDef holds JaxCallable


@pytest.mark.parametrize(
    ("swa_mode", "with_min_pos"),
    [
        ("none", False),
        ("3d", False),
        ("3d", True),
        ("2d", False),
        ("2d", True),
    ],
)
@pytest.mark.parametrize("num_tokens", [0, 5])
@pytest.mark.parametrize("topk", [16, 2048])
def test_should_trace_fake_gather_and_sparse_mla_swa_with_fullgraph_compile(
    swa_mode: str,
    with_min_pos: bool,
    num_tokens: int,
    topk: int,
) -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")
    num_seqs, num_heads = 2, 8
    swa_width = 0 if swa_mode == "none" else 8

    def _run(
        kv_pool: torch.Tensor,
        rope_pool: torch.Tensor,
        topk_idx: torch.Tensor,
        bt: torch.Tensor,
        cu: torch.Tensor,
        q: torch.Tensor,
        sinks: torch.Tensor,
        sl: torch.Tensor,
        swa_kv: torch.Tensor | None,
        min_pos: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nope, rope = dsv41_gather_sparse_fp8_kv(
            kv_pool, rope_pool, topk_idx, bt, cu, page_size=16
        )
        out = dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_kv=swa_kv,
            kv_compress_ratio=2,
            swa_min_pos=min_pos,
        )
        return nope, rope, out

    compiled = torch.compile(_run, backend=counter, fullgraph=True)
    with FakeTensorMode() as mode:
        kv_pool = torch.empty((4, 16, ROW_WORDS), dtype=torch.int32)
        rope_pool = torch.empty((4, 4, ROW_WORDS), dtype=torch.int32)
        topk_idx = torch.empty((num_tokens, topk), dtype=torch.int32)
        bt = torch.empty((num_seqs, 3), dtype=torch.int32)
        cu = torch.empty((num_seqs + 1,), dtype=torch.int32)
        q = torch.empty((num_tokens, num_heads, HEAD_DIM), dtype=torch.bfloat16)
        sinks = torch.empty((num_heads,), dtype=torch.float32)
        sl = torch.empty((num_seqs,), dtype=torch.int32)
        if swa_mode == "3d":
            swa_kv = torch.empty(
                (num_tokens, swa_width, HEAD_DIM), dtype=torch.bfloat16
            )
        elif swa_mode == "2d":
            swa_kv = torch.empty(
                (num_seqs * swa_width + num_tokens, HEAD_DIM), dtype=torch.bfloat16
            )
        else:
            swa_kv = None
        min_pos = (
            torch.empty((num_seqs,), dtype=torch.int32)
            if with_min_pos and swa_mode != "none"
            else None
        )

        nope, rope, out = compiled(
            kv_pool, rope_pool, topk_idx, bt, cu, q, sinks, sl, swa_kv, min_pos
        )

        assert counter.frame_count == 1
        assert isinstance(nope, FakeTensor) and nope.fake_mode is mode
        assert isinstance(rope, FakeTensor) and rope.fake_mode is mode
        assert isinstance(out, FakeTensor) and out.fake_mode is mode
        assert nope.shape == (num_tokens, topk, ROW_WORDS)
        assert nope.dtype == torch.int32
        assert rope.shape == (num_tokens, topk // ROPE_TOKENS_PER_ROW, ROW_WORDS)
        assert rope.dtype == torch.int32
        assert out.shape == (num_tokens, num_heads, HEAD_DIM)
        assert out.dtype == torch.bfloat16


@pytest.mark.parametrize("is_causal", [True, False])
def test_should_trace_fake_sparse_mla_with_is_causal_flag(is_causal: bool) -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(
        lambda q, nope, rope, topk_idx, sinks, sl, cu: dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            is_causal=is_causal,
        ),
        backend=counter,
        fullgraph=True,
    )
    with FakeTensorMode() as mode:
        q = torch.empty((5, 8, HEAD_DIM), dtype=torch.bfloat16)
        nope = torch.empty((5, 16, ROW_WORDS), dtype=torch.int32)
        rope = torch.empty((5, 4, ROW_WORDS), dtype=torch.int32)
        topk_idx = torch.empty((5, 16), dtype=torch.int32)
        sinks = torch.empty((8,), dtype=torch.float32)
        sl = torch.empty((2,), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)
        out = compiled(q, nope, rope, topk_idx, sinks, sl, cu)
        assert counter.frame_count == 1
        assert isinstance(out, FakeTensor) and out.fake_mode is mode
        assert out.shape == (5, 8, HEAD_DIM)
        assert out.dtype == torch.bfloat16


@pytest.mark.parametrize("swa_mode", ["3d", "2d"])
@pytest.mark.parametrize("with_min_pos", [False, True])
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("num_tokens", [0, 5])
def test_should_trace_fake_swa_attention_with_fullgraph_compile(
    swa_mode: str,
    with_min_pos: bool,
    is_causal: bool,
    num_tokens: int,
) -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")
    num_seqs, num_heads, swa_width = 2, 8, 8

    def _run(
        q: torch.Tensor,
        swa_kv: torch.Tensor,
        sinks: torch.Tensor,
        sl: torch.Tensor,
        cu: torch.Tensor,
        min_pos: torch.Tensor | None,
    ) -> torch.Tensor:
        return dsv41_swa_attention(
            q,
            swa_kv,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_min_pos=min_pos,
            is_causal=is_causal,
        )

    compiled = torch.compile(_run, backend=counter, fullgraph=True)
    with FakeTensorMode() as mode:
        q = torch.empty((num_tokens, num_heads, HEAD_DIM), dtype=torch.bfloat16)
        swa_shape = (
            (num_tokens, swa_width, HEAD_DIM)
            if swa_mode == "3d"
            else (num_seqs * swa_width + num_tokens, HEAD_DIM)
        )
        swa_kv = torch.empty(swa_shape, dtype=torch.bfloat16)
        sinks = torch.empty((num_heads,), dtype=torch.float32)
        sl = torch.empty((num_seqs,), dtype=torch.int32)
        cu = torch.empty((num_seqs + 1,), dtype=torch.int32)
        min_pos = torch.empty((num_seqs,), dtype=torch.int32) if with_min_pos else None

        out = compiled(q, swa_kv, sinks, sl, cu, min_pos)
        assert counter.frame_count == 1
        assert isinstance(out, FakeTensor) and out.fake_mode is mode
        assert out.shape == (num_tokens, num_heads, HEAD_DIM)
        assert out.dtype == torch.bfloat16


def test_should_trace_swa_attention_with_dynamic_token_count() -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")

    compiled = torch.compile(
        lambda q, swa_kv, sinks, sl, cu: dsv41_swa_attention(
            q,
            swa_kv,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=8,
            is_causal=False,
        ),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    with FakeTensorMode():
        sinks = torch.empty((8,), dtype=torch.float32)
        sl = torch.empty((2,), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)
        for num_tokens in (3, 7):
            q = torch.empty((num_tokens, 8, HEAD_DIM), dtype=torch.bfloat16)
            swa_kv = torch.empty((num_tokens, 8, HEAD_DIM), dtype=torch.bfloat16)
            mark_dynamic(q, 0)
            mark_dynamic(swa_kv, 0)
            out = compiled(q, swa_kv, sinks, sl, cu)
            assert out.shape == (num_tokens, 8, HEAD_DIM)
            assert out.dtype == torch.bfloat16
    assert counter.frame_count == 1


def test_should_trace_gather_and_sparse_mla_with_dynamic_token_count() -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")

    def _run(
        kv_pool: torch.Tensor,
        rope_pool: torch.Tensor,
        topk_idx: torch.Tensor,
        bt: torch.Tensor,
        cu: torch.Tensor,
        q: torch.Tensor,
        sinks: torch.Tensor,
        sl: torch.Tensor,
        swa_kv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nope, rope = dsv41_gather_sparse_fp8_kv(
            kv_pool, rope_pool, topk_idx, bt, cu, page_size=16
        )
        out = dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=8,
            swa_kv=swa_kv,
        )
        return nope, rope, out

    compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
    with FakeTensorMode():
        kv_pool = torch.empty((4, 16, ROW_WORDS), dtype=torch.int32)
        rope_pool = torch.empty((4, 4, ROW_WORDS), dtype=torch.int32)
        bt = torch.empty((2, 3), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)
        sinks = torch.empty((8,), dtype=torch.float32)
        sl = torch.empty((2,), dtype=torch.int32)
        for num_tokens in (3, 7):
            topk_idx = torch.empty((num_tokens, 16), dtype=torch.int32)
            q = torch.empty((num_tokens, 8, HEAD_DIM), dtype=torch.bfloat16)
            swa_kv = torch.empty((num_tokens, 8, HEAD_DIM), dtype=torch.bfloat16)
            for tensor in (topk_idx, q, swa_kv):
                mark_dynamic(tensor, 0)
            nope, rope, out = compiled(
                kv_pool, rope_pool, topk_idx, bt, cu, q, sinks, sl, swa_kv
            )
            assert nope.shape == (num_tokens, 16, ROW_WORDS)
            assert rope.shape == (num_tokens, 4, ROW_WORDS)
            assert out.shape == (num_tokens, 8, HEAD_DIM)
    assert counter.frame_count == 1


def test_should_forward_attention_jax_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_calls: list[dict[str, object]] = []
    attn_calls: list[dict[str, object]] = []
    swa_calls: list[dict[str, object]] = []
    nope_sentinel = jnp.zeros((4, 8, ROW_WORDS), dtype=jnp.int32)
    rope_sentinel = jnp.zeros((4, 2, ROW_WORDS), dtype=jnp.int32)
    out_sentinel = jnp.zeros((4, 8, HEAD_DIM), dtype=jnp.bfloat16)
    swa_sentinel = jnp.ones((4, 8, HEAD_DIM), dtype=jnp.bfloat16)

    def _spy_gather(
        kv_pool: jax.Array,
        rope_pool: jax.Array,
        topk_indices: jax.Array,
        block_tables: jax.Array,
        cu_q_lens: jax.Array,
        *,
        page_size: int,
    ) -> tuple[jax.Array, jax.Array]:
        gather_calls.append(
            {
                "kv_pool": kv_pool,
                "rope_pool": rope_pool,
                "topk_indices": topk_indices,
                "block_tables": block_tables,
                "cu_q_lens": cu_q_lens,
                "page_size": page_size,
            }
        )
        return nope_sentinel, rope_sentinel

    def _spy_attn(
        q: jax.Array,
        gathered_nope: jax.Array,
        gathered_rope: jax.Array,
        topk_indices: jax.Array,
        attention_sinks: jax.Array,
        seq_lens: jax.Array,
        cu_q_lens: jax.Array,
        *,
        sm_scale: float,
        swa_window: int,
        swa_kv: jax.Array | None,
        kv_compress_ratio: int,
        swa_min_pos: jax.Array | None,
        is_causal: bool,
    ) -> jax.Array:
        attn_calls.append(
            {
                "q": q,
                "gathered_nope": gathered_nope,
                "gathered_rope": gathered_rope,
                "topk_indices": topk_indices,
                "attention_sinks": attention_sinks,
                "seq_lens": seq_lens,
                "cu_q_lens": cu_q_lens,
                "sm_scale": sm_scale,
                "swa_window": swa_window,
                "swa_kv": swa_kv,
                "kv_compress_ratio": kv_compress_ratio,
                "swa_min_pos": swa_min_pos,
                "is_causal": is_causal,
            }
        )
        return out_sentinel

    def _spy_swa(
        q: jax.Array,
        swa_kv: jax.Array,
        attention_sinks: jax.Array,
        seq_lens: jax.Array,
        cu_q_lens: jax.Array,
        *,
        sm_scale: float,
        swa_window: int,
        swa_min_pos: jax.Array | None,
        is_causal: bool,
    ) -> jax.Array:
        swa_calls.append(
            {
                "q": q,
                "swa_kv": swa_kv,
                "attention_sinks": attention_sinks,
                "seq_lens": seq_lens,
                "cu_q_lens": cu_q_lens,
                "sm_scale": sm_scale,
                "swa_window": swa_window,
                "swa_min_pos": swa_min_pos,
                "is_causal": is_causal,
            }
        )
        return swa_sentinel

    monkeypatch.setattr(attention_op, "gather_sparse_fp8_kv", _spy_gather)
    monkeypatch.setattr(attention_op, "sparse_mla_swa_attention", _spy_attn)
    monkeypatch.setattr(attention_op, "swa_attention", _spy_swa)

    kv_pool = jnp.zeros((2, 16, ROW_WORDS), dtype=jnp.int32)
    rope_pool = jnp.zeros((2, 4, ROW_WORDS), dtype=jnp.int32)
    topk_idx = jnp.zeros((4, 8), dtype=jnp.int32)
    bt = jnp.zeros((1, 2), dtype=jnp.int32)
    cu = jnp.array([0, 4], dtype=jnp.int32)
    sl = jnp.array([4], dtype=jnp.int32)
    q = jnp.zeros((4, 8, HEAD_DIM), dtype=jnp.bfloat16)
    sinks = jnp.zeros((8,), dtype=jnp.float32)
    swa_2d = jnp.zeros((12, HEAD_DIM), dtype=jnp.bfloat16)
    min_pos = jnp.array([2], dtype=jnp.int32)

    gn, gr = attention_op._gather_sparse_fp8_kv_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        kv_pool, rope_pool, topk_idx, bt, cu, 16
    )
    out_default = attention_op._sparse_mla_swa_attention_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, gn, gr, topk_idx, sinks, sl, cu, 0.0625, 0, None, 1, None, True
    )
    out_2d = attention_op._sparse_mla_swa_attention_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, gn, gr, topk_idx, sinks, sl, cu, 0.125, 8, swa_2d, 2, min_pos, False
    )
    out_swa_causal = attention_op._swa_attention_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, swa_2d, sinks, sl, cu, 0.0625, 8, None, True
    )
    out_swa_noncausal = attention_op._swa_attention_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, swa_2d, sinks, sl, cu, 0.125, 8, min_pos, False
    )

    assert gn is nope_sentinel and gr is rope_sentinel
    assert out_default is out_sentinel and out_2d is out_sentinel
    assert out_swa_causal is swa_sentinel and out_swa_noncausal is swa_sentinel
    assert gather_calls == [
        {
            "kv_pool": kv_pool,
            "rope_pool": rope_pool,
            "topk_indices": topk_idx,
            "block_tables": bt,
            "cu_q_lens": cu,
            "page_size": 16,
        }
    ]

    # Verify root-pool folding inside the JAX bridge for both folded 3D and 2D
    # root pools, and fail-fast validation on non-divisible pools.
    folded_kv = jnp.arange(4 * 32 * ROW_WORDS, dtype=jnp.int32).reshape(
        4, 32, ROW_WORDS
    )
    folded_rope = jnp.arange(4 * 8 * ROW_WORDS, dtype=jnp.int32).reshape(
        4, 8, ROW_WORDS
    )
    gather_calls.clear()
    attention_op._gather_sparse_fp8_kv_jax(  # noqa: SLF001 -- test JAX-side root-pool reshape
        folded_kv, folded_rope, topk_idx, bt, cu, 16
    )
    assert cast(jax.Array, gather_calls[-1]["kv_pool"]).shape == (8, 16, ROW_WORDS)
    assert cast(jax.Array, gather_calls[-1]["rope_pool"]).shape == (8, 4, ROW_WORDS)
    np.testing.assert_array_equal(
        np.asarray(gather_calls[-1]["kv_pool"]),
        np.asarray(folded_kv).reshape(8, 16, ROW_WORDS),
    )
    np.testing.assert_array_equal(
        np.asarray(gather_calls[-1]["rope_pool"]),
        np.asarray(folded_rope).reshape(8, 4, ROW_WORDS),
    )

    flat_kv = jnp.zeros((32, ROW_WORDS), dtype=jnp.int32)
    flat_rope = jnp.zeros((8, ROW_WORDS), dtype=jnp.int32)
    attention_op._gather_sparse_fp8_kv_jax(  # noqa: SLF001 -- test 2D pool reshape
        flat_kv, flat_rope, topk_idx, bt, cu, 16
    )
    assert cast(jax.Array, gather_calls[-1]["kv_pool"]).shape == (2, 16, ROW_WORDS)
    assert cast(jax.Array, gather_calls[-1]["rope_pool"]).shape == (2, 4, ROW_WORDS)

    with pytest.raises(ValueError, match="kv_pool total rows"):
        attention_op._gather_sparse_fp8_kv_jax(  # noqa: SLF001 -- test page_size divisibility check
            jnp.zeros((3, 10, ROW_WORDS), dtype=jnp.int32),
            rope_pool,
            topk_idx,
            bt,
            cu,
            16,
        )
    with pytest.raises(ValueError, match="rope_pool total rows"):
        attention_op._gather_sparse_fp8_kv_jax(  # noqa: SLF001 -- test rope_pool divisibility check
            kv_pool,
            jnp.zeros((3, 3, ROW_WORDS), dtype=jnp.int32),
            topk_idx,
            bt,
            cu,
            16,
        )
    assert attn_calls == [
        {
            "q": q,
            "gathered_nope": gn,
            "gathered_rope": gr,
            "topk_indices": topk_idx,
            "attention_sinks": sinks,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "sm_scale": 0.0625,
            "swa_window": 0,
            "swa_kv": None,
            "kv_compress_ratio": 1,
            "swa_min_pos": None,
            "is_causal": True,
        },
        {
            "q": q,
            "gathered_nope": gn,
            "gathered_rope": gr,
            "topk_indices": topk_idx,
            "attention_sinks": sinks,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "sm_scale": 0.125,
            "swa_window": 8,
            "swa_kv": swa_2d,
            "kv_compress_ratio": 2,
            "swa_min_pos": min_pos,
            "is_causal": False,
        },
    ]
    assert swa_calls == [
        {
            "q": q,
            "swa_kv": swa_2d,
            "attention_sinks": sinks,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "sm_scale": 0.0625,
            "swa_window": 8,
            "swa_min_pos": None,
            "is_causal": True,
        },
        {
            "q": q,
            "swa_kv": swa_2d,
            "attention_sinks": sinks,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "sm_scale": 0.125,
            "swa_window": 8,
            "swa_min_pos": min_pos,
            "is_causal": False,
        },
    ]


def test_should_fail_fast_when_attention_op_inputs_or_device_are_invalid() -> None:
    kv_pool = torch.zeros((2, 16, ROW_WORDS), dtype=torch.int32)
    rope_pool = torch.zeros((2, 4, ROW_WORDS), dtype=torch.int32)
    topk_idx = torch.zeros((4, 8), dtype=torch.int32)
    bt = torch.zeros((1, 2), dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)

    with pytest.raises(ValueError, match="page_size"):
        dsv41_gather_sparse_fp8_kv(kv_pool, rope_pool, topk_idx, bt, cu, page_size=6)
    with pytest.raises(ValueError, match="topk_indices"):
        dsv41_gather_sparse_fp8_kv(
            kv_pool,
            rope_pool,
            torch.zeros((4, 6), dtype=torch.int32),
            bt,
            cu,
            page_size=16,
        )

    q = torch.zeros((4, 8, HEAD_DIM), dtype=torch.bfloat16)
    nope = torch.zeros((4, 8, ROW_WORDS), dtype=torch.int32)
    rope = torch.zeros((4, 2, ROW_WORDS), dtype=torch.int32)
    sinks = torch.zeros((8,), dtype=torch.float32)
    sl = torch.tensor([4], dtype=torch.int32)
    swa_3d = torch.zeros((4, 4, HEAD_DIM), dtype=torch.bfloat16)
    min_pos = torch.tensor([1], dtype=torch.int32)

    with pytest.raises(ValueError, match="q"):
        dsv41_sparse_mla_swa_attention(
            torch.zeros((4, 8, 64), dtype=torch.bfloat16),
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=0,
        )
    with pytest.raises(ValueError, match="topk_indices"):
        dsv41_sparse_mla_swa_attention(
            q,
            torch.zeros((4, 0, ROW_WORDS), dtype=torch.int32),
            torch.zeros((4, 0, ROW_WORDS), dtype=torch.int32),
            torch.zeros((4, 0), dtype=torch.int32),
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=0,
        )
    with pytest.raises(ValueError, match="swa_window"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=-1,
            swa_kv=None,
        )
    with pytest.raises(ValueError, match="swa_window"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=8,
            swa_kv=None,
        )
    with pytest.raises(ValueError, match="swa_min_pos"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=0,
            swa_kv=None,
            swa_min_pos=min_pos,
        )
    with pytest.raises(ValueError, match="swa_window"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=0,
            swa_kv=swa_3d,
        )
    with pytest.raises(ValueError, match="swa_kv"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=4,
            swa_kv=torch.zeros((4, 0, HEAD_DIM), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="ratio"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=0,
            kv_compress_ratio=3,
        )
    with pytest.raises(TypeError, match="is_causal"):
        dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_idx,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=0,
            is_causal=cast(Any, 1),
        )

    with pytest.raises(ValueError, match="q"):
        dsv41_swa_attention(
            torch.zeros((4, 8, 64), dtype=torch.bfloat16),
            swa_3d,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=4,
        )
    with pytest.raises(ValueError, match="swa_window"):
        dsv41_swa_attention(q, swa_3d, sinks, sl, cu, sm_scale=0.1, swa_window=0)
    with pytest.raises(ValueError, match="swa_kv"):
        dsv41_swa_attention(
            q,
            torch.zeros((4, 0, HEAD_DIM), dtype=torch.bfloat16),
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=4,
        )
    with pytest.raises(TypeError, match="is_causal"):
        dsv41_swa_attention(
            q,
            swa_3d,
            sinks,
            sl,
            cu,
            sm_scale=0.1,
            swa_window=4,
            is_causal=cast(Any, 1),
        )

    v6e_mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU v6e", 1, "tpu"))
    with use_abstract_mesh(v6e_mesh), pytest.raises(RuntimeError, match="TPU7x"):
        dsv41_gather_sparse_fp8_kv(kv_pool, rope_pool, topk_idx, bt, cu, page_size=16)
    with use_abstract_mesh(v6e_mesh), pytest.raises(RuntimeError, match="TPU7x"):
        dsv41_sparse_mla_swa_attention(
            q, nope, rope, topk_idx, sinks, sl, cu, sm_scale=0.1, swa_window=0
        )
    with use_abstract_mesh(v6e_mesh), pytest.raises(RuntimeError, match="TPU7x"):
        dsv41_swa_attention(q, swa_3d, sinks, sl, cu, sm_scale=0.1, swa_window=4)


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_tpu_should_run_single_bank_gather_and_mla_swa_under_tpu_compile(
    compiled: bool,
) -> None:
    device = torch.device("tpu")
    rng = np.random.default_rng(909)
    num_pages, page_size, num_tokens, topk, num_heads, swa_width = 6, 16, 6, 16, 8, 8
    num_seqs = 2

    latents = torch.from_numpy(
        rng.normal(scale=0.5, size=(num_pages * page_size, HEAD_DIM)).astype(np.float32)
    ).to(dtype=torch.bfloat16, device=device)
    packed_nope, packed_rope = dsv41_pack_fp8_kv_rows(latents)

    kv_pool = torch.zeros(
        (num_pages, page_size, ROW_WORDS), dtype=torch.int32, device=device
    )
    rope_pool = torch.zeros(
        (num_pages, page_size // ROPE_TOKENS_PER_ROW, ROW_WORDS),
        dtype=torch.int32,
        device=device,
    )
    slots = torch.arange(num_pages * page_size, dtype=torch.int32, device=device)
    dsv41_write_sub_rows_in_place(kv_pool, packed_nope, slots, page_tokens=page_size)
    dsv41_write_sub_rows_in_place(rope_pool, packed_rope, slots, page_tokens=page_size)

    topk_cpu = torch.from_numpy(
        rng.integers(-2, 44, size=(num_tokens, topk), dtype=np.int32)
    )
    bt_cpu = torch.tensor([[1, 3, -1], [2, 4, 5]], dtype=torch.int32)
    cu_cpu = torch.tensor([0, 3, 5], dtype=torch.int32)
    sl_cpu = torch.tensor([60, 88], dtype=torch.int32)
    q_cpu = torch.from_numpy(
        rng.normal(scale=0.4, size=(num_tokens, num_heads, HEAD_DIM)).astype(np.float32)
    ).to(torch.bfloat16)
    sinks_cpu = torch.from_numpy(
        rng.normal(scale=0.5, size=(num_heads,)).astype(np.float32)
    )
    swa_cpu = torch.from_numpy(
        rng.normal(scale=0.4, size=(num_tokens, swa_width, HEAD_DIM)).astype(np.float32)
    ).to(torch.bfloat16)
    swa_2d_cpu = torch.from_numpy(
        rng.normal(
            scale=0.4, size=(num_seqs * swa_width + num_tokens, HEAD_DIM)
        ).astype(np.float32)
    ).to(torch.bfloat16)
    min_pos_cpu = torch.tensor([58, 86], dtype=torch.int32)

    def _run_attn(
        kv_p: torch.Tensor,
        rope_p: torch.Tensor,
        topk_i: torch.Tensor,
        bt: torch.Tensor,
        cu: torch.Tensor,
        sl: torch.Tensor,
        q: torch.Tensor,
        sinks: torch.Tensor,
        swa_3d: torch.Tensor,
        swa_2d: torch.Tensor,
        min_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        nope, rope = dsv41_gather_sparse_fp8_kv(
            kv_p, rope_p, topk_i, bt, cu, page_size=page_size
        )
        out = dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_i,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_kv=swa_3d,
            kv_compress_ratio=2,
        )
        out_min = dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_i,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_kv=swa_3d,
            kv_compress_ratio=2,
            swa_min_pos=min_pos,
        )
        out_2d = dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_i,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_kv=swa_2d,
            kv_compress_ratio=2,
            swa_min_pos=min_pos,
        )
        out_2d_noncausal = dsv41_sparse_mla_swa_attention(
            q,
            nope,
            rope,
            topk_i,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_kv=swa_2d,
            kv_compress_ratio=2,
            swa_min_pos=min_pos,
            is_causal=False,
        )
        swa_out_3d = dsv41_swa_attention(
            q,
            swa_3d,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_min_pos=min_pos,
        )
        swa_out_2d = dsv41_swa_attention(
            q,
            swa_2d,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_min_pos=min_pos,
        )
        swa_out_2d_noncausal = dsv41_swa_attention(
            q,
            swa_2d,
            sinks,
            sl,
            cu,
            sm_scale=0.0625,
            swa_window=swa_width,
            swa_min_pos=min_pos,
            is_causal=False,
        )
        return (
            nope,
            rope,
            out,
            out_min,
            out_2d,
            out_2d_noncausal,
            swa_out_3d,
            swa_out_2d,
            swa_out_2d_noncausal,
        )

    topk_tpu = topk_cpu.to(device)
    bt_tpu = bt_cpu.to(device)
    cu_tpu = cu_cpu.to(device)
    sl_tpu = sl_cpu.to(device)
    q_tpu = q_cpu.to(device)
    sinks_tpu = sinks_cpu.to(device)
    swa_3d_tpu = swa_cpu.to(device)
    swa_2d_tpu = swa_2d_cpu.to(device)
    min_pos_tpu = min_pos_cpu.to(device)

    if compiled:
        torch.compiler.reset()
        step_fn = torch.compile(_run_attn, backend="tpu", fullgraph=True)
        (
            nope,
            rope,
            out,
            out_min,
            out_2d,
            out_2d_noncausal,
            swa_out_3d,
            swa_out_2d,
            swa_out_2d_noncausal,
        ) = step_fn(
            kv_pool,
            rope_pool,
            topk_tpu,
            bt_tpu,
            cu_tpu,
            sl_tpu,
            q_tpu,
            sinks_tpu,
            swa_3d_tpu,
            swa_2d_tpu,
            min_pos_tpu,
        )
        torch.accelerator.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            (
                nope,
                rope,
                out,
                out_min,
                out_2d,
                out_2d_noncausal,
                swa_out_3d,
                swa_out_2d,
                swa_out_2d_noncausal,
            ) = step_fn(
                kv_pool,
                rope_pool,
                topk_tpu,
                bt_tpu,
                cu_tpu,
                sl_tpu,
                q_tpu,
                sinks_tpu,
                swa_3d_tpu,
                swa_2d_tpu,
                min_pos_tpu,
            )
            torch.accelerator.synchronize()
        assert not any(
            "tt_jit_execute_as_strided" in evt.key for evt in prof.key_averages()
        )
    else:
        (
            nope,
            rope,
            out,
            out_min,
            out_2d,
            out_2d_noncausal,
            swa_out_3d,
            swa_out_2d,
            swa_out_2d_noncausal,
        ) = _run_attn(
            kv_pool,
            rope_pool,
            topk_tpu,
            bt_tpu,
            cu_tpu,
            sl_tpu,
            q_tpu,
            sinks_tpu,
            swa_3d_tpu,
            swa_2d_tpu,
            min_pos_tpu,
        )
        torch.accelerator.synchronize()

    ref_gn, ref_gr = gather_sparse_fp8_kv(
        jnp.asarray(kv_pool.cpu().numpy()),
        jnp.asarray(rope_pool.cpu().numpy()),
        jnp.asarray(topk_cpu.numpy()),
        jnp.asarray(bt_cpu.numpy()),
        jnp.asarray(cu_cpu.numpy()),
        page_size=page_size,
        interpret=True,
    )
    q_j = jnp.asarray(q_cpu.float().numpy(), dtype=jnp.bfloat16)
    tk_j = jnp.asarray(topk_cpu.numpy())
    sinks_j = jnp.asarray(sinks_cpu.numpy())
    sl_j = jnp.asarray(sl_cpu.numpy())
    cu_j = jnp.asarray(cu_cpu.numpy())
    swa_j = jnp.asarray(swa_cpu.float().numpy(), dtype=jnp.bfloat16)
    swa_2d_j = jnp.asarray(swa_2d_cpu.float().numpy(), dtype=jnp.bfloat16)
    min_pos_j = jnp.asarray(min_pos_cpu.numpy())

    ref_out = sparse_mla_swa_attention(
        q_j,
        ref_gn,
        ref_gr,
        tk_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_kv=swa_j,
        kv_compress_ratio=2,
        interpret=True,
    )
    ref_min = sparse_mla_swa_attention(
        q_j,
        ref_gn,
        ref_gr,
        tk_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_kv=swa_j,
        kv_compress_ratio=2,
        swa_min_pos=min_pos_j,
        interpret=True,
    )
    ref_2d = sparse_mla_swa_attention(
        q_j,
        ref_gn,
        ref_gr,
        tk_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_kv=swa_2d_j,
        kv_compress_ratio=2,
        swa_min_pos=min_pos_j,
        interpret=True,
    )
    ref_2d_noncausal = sparse_mla_swa_attention(
        q_j,
        ref_gn,
        ref_gr,
        tk_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_kv=swa_2d_j,
        kv_compress_ratio=2,
        swa_min_pos=min_pos_j,
        is_causal=False,
        interpret=True,
    )
    ref_swa_3d = swa_attention(
        q_j,
        swa_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_min_pos=min_pos_j,
        interpret=True,
    )
    ref_swa_2d = swa_attention(
        q_j,
        swa_2d_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_min_pos=min_pos_j,
        interpret=True,
    )
    ref_swa_2d_noncausal = swa_attention(
        q_j,
        swa_2d_j,
        sinks_j,
        sl_j,
        cu_j,
        sm_scale=0.0625,
        swa_window=swa_width,
        swa_min_pos=min_pos_j,
        is_causal=False,
        interpret=True,
    )

    np.testing.assert_array_equal(nope.cpu().numpy(), np.asarray(ref_gn))
    np.testing.assert_array_equal(rope.cpu().numpy(), np.asarray(ref_gr))
    for actual, expected in (
        (out, ref_out),
        (out_min, ref_min),
        (out_2d, ref_2d),
        (out_2d_noncausal, ref_2d_noncausal),
        (swa_out_3d, ref_swa_3d),
        (swa_out_2d, ref_swa_2d),
        (swa_out_2d_noncausal, ref_swa_2d_noncausal),
    ):
        np.testing.assert_allclose(
            actual.cpu().float().numpy(),
            np.asarray(expected, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
    assert not np.allclose(
        out_min.cpu().float().numpy()[:5],
        out.cpu().float().numpy()[:5],
        rtol=1e-3,
        atol=1e-3,
    )
    assert not np.allclose(
        out_2d_noncausal.cpu().float().numpy()[:5],
        out_2d.cpu().float().numpy()[:5],
        rtol=1e-3,
        atol=1e-3,
    )
    assert not np.allclose(
        swa_out_2d_noncausal.cpu().float().numpy()[:5],
        swa_out_2d.cpu().float().numpy()[:5],
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_array_equal(out.cpu().float().numpy()[5:], 0.0)
    np.testing.assert_array_equal(out_2d.cpu().float().numpy()[5:], 0.0)
    np.testing.assert_array_equal(swa_out_3d.cpu().float().numpy()[5:], 0.0)
    np.testing.assert_array_equal(swa_out_2d.cpu().float().numpy()[5:], 0.0)

    if compiled:
        scale_bt = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
        scale_sl = torch.tensor([32], dtype=torch.int32, device=device)
        scale_sinks = torch.zeros((8,), dtype=torch.float32, device=device)
        for bucket_tokens in (8, 48, 288):
            scale_q = torch.zeros(
                (bucket_tokens, 8, HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            scale_cu = torch.tensor(
                [0, bucket_tokens], dtype=torch.int32, device=device
            )
            for topk_k in (512, 2048):
                scale_topk = torch.full(
                    (bucket_tokens, topk_k), -1, dtype=torch.int32, device=device
                )
                gn, gr = dsv41_gather_sparse_fp8_kv(
                    kv_pool,
                    rope_pool,
                    scale_topk,
                    scale_bt,
                    scale_cu,
                    page_size=page_size,
                )
                scaled_attn = dsv41_sparse_mla_swa_attention(
                    scale_q,
                    gn,
                    gr,
                    scale_topk,
                    scale_sinks,
                    scale_sl,
                    scale_cu,
                    sm_scale=0.0625,
                    swa_window=0,
                )
                assert scaled_attn.shape == (bucket_tokens, 8, HEAD_DIM)
                assert scaled_attn.dtype == torch.bfloat16
