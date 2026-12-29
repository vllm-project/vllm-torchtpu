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
"""FakeTensor, bridge forwarding, and TPU7x tests for DSv4.1 indexer op."""

import inspect
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from torch._dynamo import mark_dynamic
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

import vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 as dsv41_ops
from vllm_torchtpu.kernels.experimental.deepseek_v41.indexer import (
    paged_indexer_topk,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
    dsv41_paged_indexer_topk,
    dsv41_paged_indexer_topk_with_candidates,
    dsv41_write_sub_rows_in_place,
    indexer_op,
)

INDEXER_DIM = 128
ROW_WORDS = 128
KEY_WORDS = 64
KEYS_PER_ROW = ROW_WORDS // KEY_WORDS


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


def _pack_split_bf16_keys_to_words(split_keys_bf16: jax.Array) -> np.ndarray:
    u16 = np.asarray(jax.lax.bitcast_convert_type(split_keys_bf16, jnp.uint16))
    return (
        u16[..., :KEY_WORDS].astype(np.uint32)
        | (u16[..., KEY_WORDS:].astype(np.uint32) << 16)
    ).astype(np.int32)


def test_should_export_single_bank_indexer_op_with_expected_signature() -> None:
    assert indexer_op.__all__ == [
        "dsv41_paged_indexer_topk",
        "dsv41_paged_indexer_topk_with_candidates",
    ]
    assert "dsv41_paged_indexer_topk" in dsv41_ops.__all__
    assert "dsv41_paged_indexer_topk_with_candidates" in dsv41_ops.__all__
    assert dsv41_ops.dsv41_paged_indexer_topk is dsv41_paged_indexer_topk
    assert (
        dsv41_ops.dsv41_paged_indexer_topk_with_candidates
        is dsv41_paged_indexer_topk_with_candidates
    )

    sig = inspect.signature(dsv41_paged_indexer_topk)
    assert list(sig.parameters) == [
        "q",
        "weights",
        "k_pool",
        "block_tables",
        "seq_lens",
        "cu_q_lens",
        "topk",
        "candidate_indices",
        "compress_ratio",
        "page_rows",
    ]
    assert sig.parameters["candidate_indices"].default is None
    assert sig.parameters["compress_ratio"].default == 1
    assert sig.parameters["page_rows"].default == 0

    cand_sig = inspect.signature(dsv41_paged_indexer_topk_with_candidates)
    assert list(cand_sig.parameters) == [
        "q",
        "weights",
        "k_pool",
        "block_tables",
        "seq_lens",
        "cu_q_lens",
        "topk",
        "candidate_block_size",
        "candidate_topk_blocks",
        "compress_ratio",
        "page_rows",
    ]
    assert (
        cand_sig.parameters["candidate_block_size"].default is inspect.Parameter.empty
    )
    assert (
        cand_sig.parameters["candidate_topk_blocks"].default is inspect.Parameter.empty
    )
    assert cand_sig.parameters["compress_ratio"].default == 1
    assert cand_sig.parameters["page_rows"].default == 0


def test_should_not_donate_inputs_on_paged_indexer_op() -> None:
    op = indexer_op._paged_indexer_topk_op  # noqa: SLF001 -- check jax_op donate config
    cand_op = indexer_op._paged_indexer_topk_with_candidates_op  # noqa: SLF001 -- check jax_op donate config
    assert list(op._init_fn.donate_argnums) == []  # noqa: SLF001 -- JaxCustomOpDef holds JaxCallable
    assert list(cand_op._init_fn.donate_argnums) == []  # noqa: SLF001 -- JaxCustomOpDef holds JaxCallable


@pytest.mark.parametrize("with_candidates", [False, True])
@pytest.mark.parametrize("num_tokens", [0, 7])
@pytest.mark.parametrize("topk", [16, 2048])
def test_should_trace_fake_paged_indexer_topk_with_fullgraph_compile(
    with_candidates: bool,
    num_tokens: int,
    topk: int,
) -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")

    def _run(
        q: torch.Tensor,
        w: torch.Tensor,
        k_pool: torch.Tensor,
        bt: torch.Tensor,
        sl: torch.Tensor,
        cu: torch.Tensor,
        cand: torch.Tensor | None,
    ) -> torch.Tensor:
        return dsv41_paged_indexer_topk(
            q,
            w,
            k_pool,
            bt,
            sl,
            cu,
            topk=topk,
            candidate_indices=cand,
            compress_ratio=2,
        )

    compiled = torch.compile(_run, backend=counter, fullgraph=True)
    with FakeTensorMode() as mode:
        q = torch.empty((num_tokens, 8, INDEXER_DIM), dtype=torch.bfloat16)
        w = torch.empty((num_tokens, 8, 1), dtype=torch.float32)
        k_pool = torch.empty((4, 8, ROW_WORDS), dtype=torch.int32)
        bt = torch.empty((2, 3), dtype=torch.int32)
        sl = torch.empty((2,), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)
        cand = (
            torch.empty((num_tokens, 32), dtype=torch.int32)
            if with_candidates
            else None
        )

        out = compiled(q, w, k_pool, bt, sl, cu, cand)

        assert counter.frame_count == 1
        assert isinstance(out, FakeTensor) and out.fake_mode is mode
        assert out.shape == (num_tokens, topk)
        assert out.dtype == torch.int32


def test_should_trace_paged_indexer_topk_with_dynamic_token_count() -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")

    compiled = torch.compile(
        lambda q, w, k_pool, bt, sl, cu, cand: dsv41_paged_indexer_topk(
            q, w, k_pool, bt, sl, cu, topk=64, candidate_indices=cand, compress_ratio=2
        ),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    with FakeTensorMode():
        k_pool = torch.empty((4, 8, ROW_WORDS), dtype=torch.int32)
        bt = torch.empty((2, 3), dtype=torch.int32)
        sl = torch.empty((2,), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)
        for num_tokens in (3, 7):
            q = torch.empty((num_tokens, 8, INDEXER_DIM), dtype=torch.bfloat16)
            w = torch.empty((num_tokens, 8, 1), dtype=torch.float32)
            cand = torch.empty((num_tokens, 16), dtype=torch.int32)
            for tensor in (q, w, cand):
                mark_dynamic(tensor, 0)
            out = compiled(q, w, k_pool, bt, sl, cu, cand)
            assert out.shape == (num_tokens, 64)
            assert out.dtype == torch.int32
    assert counter.frame_count == 1


@pytest.mark.parametrize("num_tokens", [0, 7])
@pytest.mark.parametrize("topk", [16, 2048])
def test_should_trace_fake_paged_indexer_topk_with_candidates_fullgraph_compile(
    num_tokens: int,
    topk: int,
) -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(
        lambda q, w, k_pool, bt, sl, cu: dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            k_pool,
            bt,
            sl,
            cu,
            topk=topk,
            candidate_block_size=16,
            candidate_topk_blocks=8,
            compress_ratio=2,
        ),
        backend=counter,
        fullgraph=True,
    )
    with FakeTensorMode() as mode:
        q = torch.empty((num_tokens, 8, INDEXER_DIM), dtype=torch.bfloat16)
        w = torch.empty((num_tokens, 8, 1), dtype=torch.float32)
        k_pool = torch.empty((4, 8, ROW_WORDS), dtype=torch.int32)
        bt = torch.empty((2, 3), dtype=torch.int32)
        sl = torch.empty((2,), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)

        topk_out, cand_blocks = compiled(q, w, k_pool, bt, sl, cu)

        assert counter.frame_count == 1
        assert isinstance(topk_out, FakeTensor) and topk_out.fake_mode is mode
        assert isinstance(cand_blocks, FakeTensor) and cand_blocks.fake_mode is mode
        assert topk_out.shape == (num_tokens, topk)
        assert topk_out.dtype == torch.int32
        assert cand_blocks.shape == (num_tokens, 8)
        assert cand_blocks.dtype == torch.int32


def test_should_trace_paged_indexer_topk_with_candidates_dynamic_token_count() -> None:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(
        lambda q, w, k_pool, bt, sl, cu: dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            k_pool,
            bt,
            sl,
            cu,
            topk=64,
            candidate_block_size=16,
            candidate_topk_blocks=8,
            compress_ratio=2,
        ),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    with FakeTensorMode():
        k_pool = torch.empty((4, 8, ROW_WORDS), dtype=torch.int32)
        bt = torch.empty((2, 3), dtype=torch.int32)
        sl = torch.empty((2,), dtype=torch.int32)
        cu = torch.empty((3,), dtype=torch.int32)
        for num_tokens in (3, 7):
            q = torch.empty((num_tokens, 8, INDEXER_DIM), dtype=torch.bfloat16)
            w = torch.empty((num_tokens, 8, 1), dtype=torch.float32)
            mark_dynamic(q, 0)
            mark_dynamic(w, 0)
            topk_out, cand_blocks = compiled(q, w, k_pool, bt, sl, cu)
            assert topk_out.shape == (num_tokens, 64)
            assert topk_out.dtype == torch.int32
            assert cand_blocks.shape == (num_tokens, 8)
            assert cand_blocks.dtype == torch.int32
    assert counter.frame_count == 1


def test_should_forward_paged_indexer_topk_jax_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    sentinel = jnp.full((4, 6), 11, dtype=jnp.int32)
    cand_blocks_sentinel = jnp.full((4, 4), 7, dtype=jnp.int32)

    def _spy_paged_indexer(
        q: jax.Array,
        weights: jax.Array,
        k_pool: jax.Array,
        block_tables: jax.Array,
        seq_lens: jax.Array,
        cu_q_lens: jax.Array,
        *,
        topk: int,
        candidate_indices: jax.Array | None = None,
        compress_ratio: int = 1,
        candidate_block_size: int = 0,
        candidate_topk_blocks: int = 0,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        calls.append(
            {
                "q": q,
                "weights": weights,
                "k_pool": k_pool,
                "block_tables": block_tables,
                "seq_lens": seq_lens,
                "cu_q_lens": cu_q_lens,
                "topk": topk,
                "candidate_indices": candidate_indices,
                "compress_ratio": compress_ratio,
                "candidate_block_size": candidate_block_size,
                "candidate_topk_blocks": candidate_topk_blocks,
            }
        )
        if candidate_block_size > 0 and candidate_topk_blocks > 0:
            return sentinel, cand_blocks_sentinel
        return sentinel

    monkeypatch.setattr(indexer_op, "paged_indexer_topk", _spy_paged_indexer)

    q = jnp.zeros((4, 4, INDEXER_DIM), dtype=jnp.bfloat16)
    w = jnp.ones((4, 4, 1), dtype=jnp.float32)
    k_pool = jnp.zeros((2, 8, ROW_WORDS), dtype=jnp.int32)
    bt = jnp.zeros((1, 2), dtype=jnp.int32)
    sl = jnp.array([4], dtype=jnp.int32)
    cu = jnp.array([0, 4], dtype=jnp.int32)
    cand = jnp.zeros((4, 8), dtype=jnp.int32)

    out_full = indexer_op._paged_indexer_topk_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, w, k_pool, bt, sl, cu, 6, None, 1
    )
    out_cand = indexer_op._paged_indexer_topk_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, w, k_pool, bt, sl, cu, 6, cand, 2
    )
    out_with_topk, out_with_blocks = indexer_op._paged_indexer_topk_with_candidates_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        q, w, k_pool, bt, sl, cu, 6, 16, 4, 2
    )

    assert out_full is sentinel
    assert out_cand is sentinel
    assert out_with_topk is sentinel and out_with_blocks is cand_blocks_sentinel
    assert calls == [
        {
            "q": q,
            "weights": w,
            "k_pool": k_pool,
            "block_tables": bt,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "topk": 6,
            "candidate_indices": None,
            "compress_ratio": 1,
            "candidate_block_size": 0,
            "candidate_topk_blocks": 0,
        },
        {
            "q": q,
            "weights": w,
            "k_pool": k_pool,
            "block_tables": bt,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "topk": 6,
            "candidate_indices": cand,
            "compress_ratio": 2,
            "candidate_block_size": 0,
            "candidate_topk_blocks": 0,
        },
        {
            "q": q,
            "weights": w,
            "k_pool": k_pool,
            "block_tables": bt,
            "seq_lens": sl,
            "cu_q_lens": cu,
            "topk": 6,
            "candidate_indices": None,
            "compress_ratio": 2,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
        },
    ]
    with pytest.raises(ValueError, match="candidate_block_size"):
        indexer_op._paged_indexer_topk_with_candidates_jax(  # noqa: SLF001 -- test internal JAX bridge guard directly
            q, w, k_pool, bt, sl, cu, 6, 0, 0, 1
        )

    # Verify root-pool folding inside the JAX bridge for both 3D folded pools
    # and 2D pools, and fail-fast validation on bad page_rows / ndim.
    folded_3d = jnp.arange(4 * 64 * ROW_WORDS, dtype=jnp.int32).reshape(
        4, 64, ROW_WORDS
    )
    calls.clear()
    indexer_op._paged_indexer_topk_jax(  # noqa: SLF001 -- test JAX-side root-pool reshape
        q, w, folded_3d, bt, sl, cu, 6, None, 1, 16
    )
    assert calls[-1]["k_pool"].shape == (16, 16, ROW_WORDS)
    np.testing.assert_array_equal(
        np.asarray(calls[-1]["k_pool"]),
        np.asarray(folded_3d).reshape(16, 16, ROW_WORDS),
    )

    indexer_op._paged_indexer_topk_with_candidates_jax(  # noqa: SLF001 -- test JAX-side root-pool reshape
        q, w, folded_3d, bt, sl, cu, 6, 16, 4, 2, 16
    )
    assert calls[-1]["k_pool"].shape == (16, 16, ROW_WORDS)

    flat_2d = jnp.zeros((32, ROW_WORDS), dtype=jnp.int32)
    indexer_op._paged_indexer_topk_jax(  # noqa: SLF001 -- test 2D pool reshape
        q, w, flat_2d, bt, sl, cu, 6, None, 1, 16
    )
    assert calls[-1]["k_pool"].shape == (2, 16, ROW_WORDS)

    with pytest.raises(ValueError, match="divisible by page_rows"):
        indexer_op._paged_indexer_topk_jax(  # noqa: SLF001 -- test page_rows divisibility check
            q,
            w,
            jnp.zeros((3, 10, ROW_WORDS), dtype=jnp.int32),
            bt,
            sl,
            cu,
            6,
            None,
            1,
            16,
        )
    with pytest.raises(ValueError, match="2D or 3D"):
        indexer_op._paged_indexer_topk_jax(  # noqa: SLF001 -- test ndim check
            q, w, jnp.zeros((16,), dtype=jnp.int32), bt, sl, cu, 6, None, 1, 8
        )


def test_should_fail_fast_when_paged_indexer_inputs_or_device_are_invalid() -> None:
    q = torch.zeros((4, 8, INDEXER_DIM), dtype=torch.bfloat16)
    w = torch.ones((4, 8, 1), dtype=torch.float32)
    pool = torch.zeros((2, 8, ROW_WORDS), dtype=torch.int32)
    bt = torch.zeros((1, 2), dtype=torch.int32)
    sl = torch.tensor([4], dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)

    with pytest.raises(ValueError, match="q"):
        dsv41_paged_indexer_topk(
            torch.zeros((4, 8, 64), dtype=torch.bfloat16), w, pool, bt, sl, cu, topk=4
        )
    with pytest.raises(ValueError, match="k_pool"):
        dsv41_paged_indexer_topk(
            q, w, torch.zeros((2, 8, 64), dtype=torch.int32), bt, sl, cu, topk=4
        )
    with pytest.raises(ValueError, match="k_pool"):
        dsv41_paged_indexer_topk(
            q, w, torch.zeros((2, 4, ROW_WORDS), dtype=torch.int32), bt, sl, cu, topk=4
        )
    with pytest.raises(ValueError, match="topk"):
        dsv41_paged_indexer_topk(q, w, pool, bt, sl, cu, topk=0)
    with pytest.raises(ValueError, match="compress_ratio"):
        dsv41_paged_indexer_topk(q, w, pool, bt, sl, cu, topk=4, compress_ratio=3)
    with pytest.raises(ValueError, match="candidate_indices"):
        dsv41_paged_indexer_topk(
            q,
            w,
            pool,
            bt,
            sl,
            cu,
            topk=4,
            candidate_indices=torch.zeros((3, 8), dtype=torch.int32),
        )

    for bad_block_size, bad_topk_blocks in ((0, 0), (-1, 4), (4, 0), (16, -1)):
        with pytest.raises(ValueError, match="candidate_block_size"):
            dsv41_paged_indexer_topk_with_candidates(
                q,
                w,
                pool,
                bt,
                sl,
                cu,
                topk=4,
                candidate_block_size=bad_block_size,
                candidate_topk_blocks=bad_topk_blocks,
            )
    with pytest.raises(ValueError, match="topk"):
        dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            pool,
            bt,
            sl,
            cu,
            topk=0,
            candidate_block_size=16,
            candidate_topk_blocks=4,
        )
    with pytest.raises(ValueError, match="compress_ratio"):
        dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            pool,
            bt,
            sl,
            cu,
            topk=4,
            candidate_block_size=16,
            candidate_topk_blocks=4,
            compress_ratio=3,
        )

    # Public wrappers must forward page_rows and preserve trailing width so
    # indivisible pools, negative page_rows, and malformed widths fail fast.
    with pytest.raises(ValueError, match="divisible by page_rows"):
        dsv41_paged_indexer_topk(
            q,
            w,
            torch.zeros((3, 16, ROW_WORDS), dtype=torch.int32),
            bt,
            sl,
            cu,
            topk=4,
            page_rows=32,
        )
    with pytest.raises(ValueError, match="divisible by page_rows"):
        dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            torch.zeros((3, 16, ROW_WORDS), dtype=torch.int32),
            bt,
            sl,
            cu,
            topk=4,
            candidate_block_size=16,
            candidate_topk_blocks=4,
            page_rows=32,
        )
    with pytest.raises(ValueError, match="k_pool"):
        dsv41_paged_indexer_topk(
            q,
            w,
            torch.zeros((2, 16, 64), dtype=torch.int32),
            bt,
            sl,
            cu,
            topk=4,
            page_rows=8,
        )
    with pytest.raises(ValueError, match="k_pool"):
        dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            torch.zeros((2, 16, 64), dtype=torch.int32),
            bt,
            sl,
            cu,
            topk=4,
            candidate_block_size=16,
            candidate_topk_blocks=4,
            page_rows=8,
        )
    with pytest.raises(ValueError, match="page_rows"):
        dsv41_paged_indexer_topk(q, w, pool, bt, sl, cu, topk=4, page_rows=-8)
    with pytest.raises(ValueError, match="page_rows"):
        dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            pool,
            bt,
            sl,
            cu,
            topk=4,
            candidate_block_size=16,
            candidate_topk_blocks=4,
            page_rows=-8,
        )

    v6e_mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU v6e", 1, "tpu"))
    with use_abstract_mesh(v6e_mesh), pytest.raises(RuntimeError, match="TPU7x"):
        dsv41_paged_indexer_topk(q, w, pool, bt, sl, cu, topk=4)
    with use_abstract_mesh(v6e_mesh), pytest.raises(RuntimeError, match="TPU7x"):
        dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            pool,
            bt,
            sl,
            cu,
            topk=4,
            candidate_block_size=16,
            candidate_topk_blocks=4,
        )


@pytest.mark.parametrize(
    ("bad_block_size", "bad_topk_blocks"),
    [(0, 0), (-1, 4), (4, 0), (16, -1)],
)
def test_should_fail_fast_on_invalid_candidate_block_args_in_fake_and_compile(
    bad_block_size: int,
    bad_topk_blocks: int,
) -> None:
    def _call(
        q: torch.Tensor,
        w: torch.Tensor,
        pool: torch.Tensor,
        bt: torch.Tensor,
        sl: torch.Tensor,
        cu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            pool,
            bt,
            sl,
            cu,
            topk=4,
            candidate_block_size=bad_block_size,
            candidate_topk_blocks=bad_topk_blocks,
        )

    with FakeTensorMode():
        q = torch.empty((4, 8, INDEXER_DIM), dtype=torch.bfloat16)
        w = torch.empty((4, 8, 1), dtype=torch.float32)
        pool = torch.empty((2, 8, ROW_WORDS), dtype=torch.int32)
        bt = torch.empty((1, 2), dtype=torch.int32)
        sl = torch.empty((1,), dtype=torch.int32)
        cu = torch.empty((2,), dtype=torch.int32)

        with pytest.raises(ValueError, match="candidate_block_size"):
            _call(q, w, pool, bt, sl, cu)

        torch.compiler.reset()
        compile_counter = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(_call, backend=compile_counter)
        with pytest.raises(ValueError, match="candidate_block_size"):
            compiled(q, w, pool, bt, sl, cu)
        assert compile_counter.frame_count == 0

        torch.compiler.reset()
        fullgraph_counter = CompileCounterWithBackend("aot_eager")
        compiled_fullgraph = torch.compile(
            _call, backend=fullgraph_counter, fullgraph=True
        )
        with pytest.raises(Unsupported, match="ValueError.*candidate_block_size"):
            compiled_fullgraph(q, w, pool, bt, sl, cu)
        assert fullgraph_counter.frame_count == 0


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_tpu_should_execute_single_bank_paged_indexer_topk_under_tpu_compile(
    compiled: bool,
) -> None:
    device = torch.device("tpu")
    rng = np.random.default_rng(808)
    num_tokens, num_heads, num_pages, page_rows = 6, 8, 6, 16
    keys_per_page = page_rows * KEYS_PER_ROW

    q_cpu = torch.from_numpy(
        rng.normal(size=(num_tokens, num_heads, INDEXER_DIM)).astype(np.float32)
    ).to(torch.bfloat16)
    weights_cpu = torch.from_numpy(
        rng.uniform(0.1, 1.5, size=(num_tokens, num_heads, 1)).astype(np.float32)
    )
    keys_bf16 = jnp.asarray(
        rng.normal(size=(num_pages * keys_per_page, INDEXER_DIM)), dtype=jnp.bfloat16
    )
    packed_subrows = _pack_split_bf16_keys_to_words(keys_bf16)  # [P*page_rows*2, 64]

    pool_tpu = torch.zeros(
        (num_pages, page_rows, ROW_WORDS), dtype=torch.int32, device=device
    )
    updates_tpu = torch.from_numpy(packed_subrows).to(device)
    slots_tpu = torch.arange(
        num_pages * keys_per_page, dtype=torch.int32, device=device
    )
    dsv41_write_sub_rows_in_place(
        pool_tpu, updates_tpu, slots_tpu, page_tokens=keys_per_page
    )
    pool_cpu = pool_tpu.cpu()

    block_tables_cpu = torch.tensor([[1, -1, 4], [2, 5, 0]], dtype=torch.int32)
    seq_lens_cpu = torch.tensor([60, 140], dtype=torch.int32)
    cu_q_lens_cpu = torch.tensor([0, 3, 5], dtype=torch.int32)
    candidates_cpu = torch.from_numpy(
        rng.integers(-2, 100, size=(num_tokens, 32), dtype=np.int32)
    )

    def _run_indexer(
        q: torch.Tensor,
        w: torch.Tensor,
        k_pool: torch.Tensor,
        bt: torch.Tensor,
        sl: torch.Tensor,
        cu: torch.Tensor,
        cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        full_topk = dsv41_paged_indexer_topk(
            q, w, k_pool, bt, sl, cu, topk=16, compress_ratio=2
        )
        cand_topk = dsv41_paged_indexer_topk(
            q,
            w,
            k_pool,
            bt,
            sl,
            cu,
            topk=16,
            candidate_indices=cand,
            compress_ratio=2,
        )
        with_cand_topk, with_cand_blocks = dsv41_paged_indexer_topk_with_candidates(
            q,
            w,
            k_pool,
            bt,
            sl,
            cu,
            topk=16,
            candidate_block_size=16,
            candidate_topk_blocks=4,
            compress_ratio=2,
        )
        return full_topk, cand_topk, with_cand_topk, with_cand_blocks

    q_tpu = q_cpu.to(device)
    w_tpu = weights_cpu.to(device)
    bt_tpu = block_tables_cpu.to(device)
    sl_tpu = seq_lens_cpu.to(device)
    cu_tpu = cu_q_lens_cpu.to(device)
    cand_tpu = candidates_cpu.to(device)

    if compiled:
        torch.compiler.reset()
        step_fn = torch.compile(_run_indexer, backend="tpu", fullgraph=True)
        full_tpu, cand_tpu_out, with_topk_tpu, with_blocks_tpu = step_fn(
            q_tpu, w_tpu, pool_tpu, bt_tpu, sl_tpu, cu_tpu, cand_tpu
        )
        torch.accelerator.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            full_tpu, cand_tpu_out, with_topk_tpu, with_blocks_tpu = step_fn(
                q_tpu, w_tpu, pool_tpu, bt_tpu, sl_tpu, cu_tpu, cand_tpu
            )
            torch.accelerator.synchronize()
        assert not any(
            "tt_jit_execute_as_strided" in evt.key for evt in prof.key_averages()
        )
    else:
        full_tpu, cand_tpu_out, with_topk_tpu, with_blocks_tpu = _run_indexer(
            q_tpu, w_tpu, pool_tpu, bt_tpu, sl_tpu, cu_tpu, cand_tpu
        )
        torch.accelerator.synchronize()

    q_j = jnp.asarray(q_cpu.float().numpy(), dtype=jnp.bfloat16)
    w_j = jnp.asarray(weights_cpu.numpy())
    pool_j = jnp.asarray(pool_cpu.numpy())
    bt_j = jnp.asarray(block_tables_cpu.numpy())
    sl_j = jnp.asarray(seq_lens_cpu.numpy())
    cu_j = jnp.asarray(cu_q_lens_cpu.numpy())

    ref_full = np.asarray(
        paged_indexer_topk(
            q_j,
            w_j,
            pool_j,
            bt_j,
            sl_j,
            cu_j,
            topk=16,
            compress_ratio=2,
            interpret=True,
        )
    )
    ref_cand = np.asarray(
        paged_indexer_topk(
            q_j,
            w_j,
            pool_j,
            bt_j,
            sl_j,
            cu_j,
            topk=16,
            candidate_indices=jnp.asarray(candidates_cpu.numpy()),
            compress_ratio=2,
            interpret=True,
        )
    )
    ref_with_topk, ref_with_blocks = paged_indexer_topk(
        q_j,
        w_j,
        pool_j,
        bt_j,
        sl_j,
        cu_j,
        topk=16,
        candidate_block_size=16,
        candidate_topk_blocks=4,
        compress_ratio=2,
        interpret=True,
    )
    np.testing.assert_array_equal(
        np.sort(full_tpu.cpu().numpy(), axis=1), np.sort(ref_full, axis=1)
    )
    np.testing.assert_array_equal(
        np.sort(cand_tpu_out.cpu().numpy(), axis=1), np.sort(ref_cand, axis=1)
    )
    np.testing.assert_array_equal(
        np.sort(with_topk_tpu.cpu().numpy(), axis=1),
        np.sort(np.asarray(ref_with_topk), axis=1),
    )
    np.testing.assert_array_equal(
        np.sort(with_blocks_tpu.cpu().numpy(), axis=1),
        np.sort(np.asarray(ref_with_blocks), axis=1),
    )
    np.testing.assert_array_equal(with_blocks_tpu.cpu().numpy()[5:], -1)

    if compiled:
        scale_pool = torch.zeros((4, 32, ROW_WORDS), dtype=torch.int32, device=device)
        scale_bt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        scale_sl = torch.tensor([256], dtype=torch.int32, device=device)
        for bucket_tokens in (8, 48, 288):
            scale_q = torch.zeros(
                (bucket_tokens, 8, INDEXER_DIM), dtype=torch.bfloat16, device=device
            )
            scale_w = torch.ones(
                (bucket_tokens, 8, 1), dtype=torch.float32, device=device
            )
            scale_cu = torch.tensor(
                [0, bucket_tokens], dtype=torch.int32, device=device
            )
            for topk in (512, 2048):
                scaled = dsv41_paged_indexer_topk(
                    scale_q,
                    scale_w,
                    scale_pool,
                    scale_bt,
                    scale_sl,
                    scale_cu,
                    topk=topk,
                )
                assert scaled.shape == (bucket_tokens, topk)
                assert scaled.dtype == torch.int32
