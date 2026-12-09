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
"""TPU_SC_TOPK_ONE_SUBCORE_CAPACITY is bitwise identical to the default
SparseCore top-k: same indices in the same order, same keys.

A call whose row width splits every row over P > 1 subcores also holds the
P = 1 body and runs it when no row is longer than the capacity. The rows below
reach the capacity exactly (the P = 1 body, its slice buffer full) or pass it
by one word (the P > 1 body), and carry ties, empty rows and a fence of 1e30
after each row's end that would win if a row were read past its length.
Which calls hold both bodies is decided before any kernel is built, so that
part runs on CPU.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4 import sparsecore_topk as sc_topk

K = 2048
N = 131072  # one DCP8 rank's width at --max-model-len 1M
CAPACITY = 2 * sc_topk.MAX_SLICE_WORDS


@pytest.mark.parametrize(
    "b,n,capacity,expected",
    [
        (256, N, CAPACITY, CAPACITY),
        (32, N, CAPACITY, CAPACITY),
        (17, N, CAPACITY, CAPACITY),
        (16, N, CAPACITY, 0),
        (256, N // 2, CAPACITY, 0),
        (256, N, 0, 0),
    ],
    ids=["prefill-chunk", "one-wave", "17-rows", "16-rows", "already-p1", "off"],
)
def test_which_calls_hold_the_one_subcore_body(b, n, capacity, expected):
    assert sc_topk._one_subcore_capacity(b, n, K, capacity) == expected


@pytest.mark.parametrize("capacity", [-sc_topk.LANES, 8, CAPACITY + sc_topk.LANES])
def test_capacity_must_fit_one_subcore(capacity):
    with pytest.raises(ValueError):
        sc_topk._one_subcore_capacity(256, N, K, capacity)


def _require_sparsecore():
    try:
        if pltpu.get_tpu_info().sparse_core is not None:
            return
    except Exception:  # noqa: S110
        pass
    pytest.skip("needs SparseCore")


def _same(a, b) -> str | None:
    """None if the outputs are bit-identical, else where they first differ."""
    for i, (x, y) in enumerate(zip(a, b)):
        x, y = np.asarray(x), np.asarray(y)
        d = np.argwhere(x != y)
        if d.size:
            r, c = d[0]
            return (
                f"output {i}: {len(set(d[:, 0]))} rows differ, "
                f"first [{r},{c}] {x[r, c]} != {y[r, c]}"
            )
    return None


def _case(b, longest, seed):
    rng = np.random.default_rng(seed)
    lens = rng.integers(0, longest + 1, size=b).astype(np.int32)
    lens[:6] = [0, 1, K - 1, K, K + 1, longest]
    s = np.full((b, N), -np.inf, np.float32)
    for r, ln in enumerate(lens):
        s[r, :ln] = np.round(np.abs(rng.standard_normal(ln)) * 8) / 8
        s[r, ln : ln + 64] = 1e30
    return jnp.asarray(s), jnp.asarray(lens)


@pytest.mark.tpu_test
@pytest.mark.parametrize("b", [32, 48, 256])
@pytest.mark.parametrize("longest", [CAPACITY, CAPACITY + 1])
def test_one_subcore_capacity_is_bitwise(b, longest):
    _require_sparsecore()
    scores, lens = _case(b, longest, seed=b + longest)
    want = sc_topk.sparsecore_topk(
        scores, K, lens, return_scores=True, one_subcore_capacity=0
    )
    got = sc_topk.sparsecore_topk(
        scores, K, lens, return_scores=True, one_subcore_capacity=CAPACITY
    )
    assert _same(got, want) is None, _same(got, want)


@pytest.mark.tpu_test
def test_kernel_name_shows_the_one_subcore_body():
    _require_sparsecore()
    scores = jnp.zeros((256, N), jnp.float32)
    lens = jnp.full((256,), 4096, jnp.int32)

    def text(capacity):
        return (
            jax.jit(
                lambda s, ln: sc_topk.sparsecore_topk(
                    s, K, ln, one_subcore_capacity=capacity
                )
            )
            .lower(scores, lens)
            .as_text()
        )

    assert f"sc_topk_direct_b256_n{N}_k{K}_p2_p1upto{CAPACITY}" in text(CAPACITY)
    assert "p1upto" not in text(0)


def test_per_block_one_subcore_env_default_off(monkeypatch):
    monkeypatch.delenv("TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE", raising=False)
    assert envs.TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE is False


@pytest.mark.parametrize(
    "b,capacity,per_block,expect_pblk",
    [
        (32, CAPACITY, True, False),  # single 32-row block: no per-block loop
        (48, CAPACITY, True, True),  # non-multiple-of-32 multi-block (clamped waves)
        (256, CAPACITY, True, True),  # multi-block prefill chunk
        (256, CAPACITY, False, False),  # default off
        (256, 0, True, False),  # capacity off
    ],
    ids=["single-block", "b48-clamped", "b256-on", "b256-off", "cap-off"],
)
def test_per_block_one_subcore_tpu7x_mlir_export(
    monkeypatch, b, capacity, per_block, expect_pblk
):
    """Deviceless TPU7x SparseCore MLIR export checks _pblk activation and
    verifies multi-block (including non-multiple-of-32 b=48) lowering."""
    # Setting the env var must not leak into sparsecore_topk inside kernels/.
    monkeypatch.setenv("TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE", "1")
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=2, platform="tpu"
        ),
    )
    scores = jax.ShapeDtypeStruct((b, N), jnp.float32)
    lens = jax.ShapeDtypeStruct((b,), jnp.int32)
    with jax.sharding.use_abstract_mesh(mesh):
        exp = jax.export.export(
            jax.jit(
                lambda s, ln: sc_topk.sparsecore_topk(
                    s,
                    K,
                    ln,
                    return_scores=True,
                    one_subcore_capacity=capacity,
                    per_block_one_subcore=per_block,
                )
            ),
            platforms=("tpu",),
        )(scores, lens)
    mlir = exp.mlir_module()
    assert ("_pblk" in mlir) is expect_pblk
    if capacity:
        assert f"sc_topk_direct_b{b}_n{N}_k{K}_p2_p1upto{capacity}" in mlir


def test_per_block_dispatch_uses_one_subcore_for_short_blocks_and_checks_both_halves(
    monkeypatch,
):
    """Verify per-block dispatch routes short 32-row blocks to 1-wave P = 1
    and routes blocks with a long row in either the first (l0) or second (l1)
    16-row half to cooperative P > 1."""

    def _sync_copy(src, dst):
        dst[:] = src

    def _parallel_loop(lo, hi, *, unroll=1, carry=0):
        def _run(fn):
            acc = carry
            for i in range(lo, hi):
                acc = fn(i, acc)
            return acc

        return _run

    def _fori_loop(lo, hi, body, init):
        acc = init
        for i in range(lo, hi):
            acc = body(i, acc)
        return acc

    def _when(cond):
        def _run(fn):
            if bool(cond):
                fn()

        return _run

    monkeypatch.setattr(sc_topk.pltpu, "sync_copy", _sync_copy)
    monkeypatch.setattr(sc_topk.plsc, "parallel_loop", _parallel_loop)
    monkeypatch.setattr(
        sc_topk.plsc,
        "all_reduce_population_count",
        lambda mask: np.array([int(np.sum(mask))], dtype=np.int32),
    )
    monkeypatch.setattr(sc_topk.pl, "when", _when)
    monkeypatch.setattr(sc_topk.pl, "multiple_of", lambda x, _: x)
    monkeypatch.setattr(
        sc_topk.pl, "ds", lambda start, size: slice(start, start + size)
    )
    monkeypatch.setattr(sc_topk.lax, "fori_loop", _fori_loop)

    def _run_dispatch(lens_arr, *, per_block: bool):
        one_calls = []
        split_calls = []

        def _one(*args, wave_start=None, wave_count=None, **kwargs):
            one_calls.append((wave_start, wave_count))

        def _split(*args, wave_start=None, wave_count=None, **kwargs):
            split_calls.append((wave_start, wave_count))

        vmem = np.zeros_like(lens_arr)
        sc_topk._one_subcore_when_rows_fit(
            None,
            lens_arr,
            vmem,
            num_rows=len(lens_arr),
            capacity=CAPACITY,
            one_subcore=_one,
            split=_split,
            per_block=per_block,
            p_split=2,
        )
        return one_calls, split_calls

    # All-short batch keeps the single multi-wave P = 1 fast path.
    all_short = np.full(128, CAPACITY, dtype=np.int32)
    assert _run_dispatch(all_short, per_block=True) == ([(None, None)], [])

    # Mixed 4-block batch: blocks 0 & 2 short (P = 1); block 1 long in l0
    # (offset 0); block 3 long ONLY in l1 (offset 20).
    mixed = np.full(128, CAPACITY, dtype=np.int32)
    mixed[32] = CAPACITY + 1
    mixed[96 + 20] = CAPACITY + 1
    one_calls, split_calls = _run_dispatch(mixed, per_block=True)
    assert one_calls == [(0, 1), (2, 1)]
    assert split_calls == [(2, 2), (6, 2)]

    # With per_block=False, any long row sends the whole batch to split once.
    assert _run_dispatch(mixed, per_block=False) == ([], [(None, None)])


def test_per_block_one_subcore_env_threads_through_indexer_adapters(monkeypatch):
    """TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE is read by indexer op builders (not
    kernels/) and threaded to streamindex_topk as a static argument."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm_torchtpu import utils
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
        deepseek_v4_indexer,
    )

    def _freevars(fn) -> dict[str, object]:
        return dict(
            zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__))
        )

    # Non-DCP streamidx op builder: distinct cache keys and captured bool.
    monkeypatch.setattr(utils, "_shared_jax_ops", {})
    built: list[tuple[str, bool]] = []

    def _fake_jax_op(name, fn, **kwargs):
        built.append((name, bool(_freevars(fn)["per_block_one_subcore"])))
        return MagicMock()

    monkeypatch.setattr(mla_attention_op.pallas, "jax_op", _fake_jax_op)
    for flag in ("0", "1"):
        monkeypatch.setenv("TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE", flag)
        indexer = SimpleNamespace(
            topk_tokens=K,
            k_cache=SimpleNamespace(prefix="model.layers.0.self_attn.indexer.k_cache"),
            _shared_meta=False,
        )
        mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(indexer)
    assert len(built) == 2 and built[0][0] != built[1][0]
    assert [flag for _, flag in built] == [False, True]

    # DCP streamidx op builder: captures TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE.
    dcp_flags: list[bool] = []
    monkeypatch.setattr(
        mla_attention_op,
        "get_or_create_dcp_mesh",
        lambda axis_name: SimpleNamespace(size=2),
    )
    monkeypatch.setattr(
        mla_attention_op,
        "pcp_streaming_jax_op",
        lambda name, fn, **kw: (
            dcp_flags.append(
                bool(
                    _freevars(_freevars(fn)["_streamidx_topk_dcp_impl"])[
                        "per_block_one_subcore"
                    ]
                )
            ),
            MagicMock(),
        )[1],
    )
    for flag in ("0", "1"):
        monkeypatch.setenv("TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE", flag)
        indexer = SimpleNamespace(
            topk_tokens=K,
            k_cache=SimpleNamespace(prefix="model.layers.0.self_attn.indexer.k_cache"),
            _shared_meta=False,
        )
        mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op(
            indexer, dcp_size=2, interleave_size=1
        )
    assert dcp_flags == [False, True]

    # DeepseekV4Indexer._build_indexer_op also binds per_block_one_subcore.
    dsv4_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(deepseek_v4_indexer, "_indexer_op_cache", {})
    monkeypatch.setattr(deepseek_v4_indexer, "get_pallas_op_mesh", lambda: None)
    monkeypatch.setattr(
        deepseek_v4_indexer.pallas,
        "jax_op",
        lambda name, fn, **kw: (
            dsv4_calls.append((name, fn.keywords["per_block_one_subcore"])),
            MagicMock(),
        )[1],
    )
    stub = SimpleNamespace(
        topk_tokens=K, compress_ratio=1, softmax_scale=1.0, n_head=64
    )
    for flag in ("0", "1"):
        monkeypatch.setenv("TPU_SC_TOPK_PER_BLOCK_ONE_SUBCORE", flag)
        deepseek_v4_indexer.VllmDeepseekV4Indexer._build_indexer_op(stub)
    assert len(dsv4_calls) == 2
    assert dsv4_calls[0][1] is False and "_pblk" not in dsv4_calls[0][0]
    assert dsv4_calls[1][1] is True and dsv4_calls[1][0].endswith("_pblk")


@pytest.mark.tpu_test
@pytest.mark.parametrize("b", [48, 64, 256])
def test_per_block_one_subcore_is_bitwise(b):
    """Mixed calls where some 32-row blocks fit P = 1 and others exceed
    CAPACITY (in either the first or second 16-row half) must match the
    default P > 1 kernel bit for bit."""
    _require_sparsecore()
    rng = np.random.default_rng(1000 + b)
    lens = rng.integers(0, CAPACITY + 1, size=b).astype(np.int32)
    # Block 0 stays <= CAPACITY (P = 1). For b = 48, block 1 only has 16 rows
    # (first half); for b >= 64, block 1's only long row sits in its second
    # 16-row half (l1). For b = 256, alternate short even blocks (0, 2, 4, 6)
    # and long odd blocks (1, 3, 5, 7) covering both l0 and l1-only long rows.
    lens[0:4] = [0, 1, K, CAPACITY]
    if b == 48:
        lens[32] = CAPACITY + 1
    else:
        lens[32 + 16] = CAPACITY + 1
    if b >= 256:
        lens[96] = CAPACITY + 128
        lens[160 + 20] = N
        lens[224] = CAPACITY + 64
    s = np.full((b, N), -np.inf, np.float32)
    for r, ln in enumerate(lens):
        s[r, :ln] = np.round(np.abs(rng.standard_normal(ln)) * 8) / 8
        s[r, ln : ln + 64] = 1e30
    scores, row_lens = jnp.asarray(s), jnp.asarray(lens)
    want = sc_topk.sparsecore_topk(
        scores, K, row_lens, return_scores=True, one_subcore_capacity=0
    )
    got = sc_topk.sparsecore_topk(
        scores,
        K,
        row_lens,
        return_scores=True,
        one_subcore_capacity=CAPACITY,
        per_block_one_subcore=True,
    )
    assert _same(got, want) is None, _same(got, want)
