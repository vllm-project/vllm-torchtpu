# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Unit and TPU tests for the DeepSeek-V4.1 CSA2 custom-op adapter."""

import dataclasses
import inspect
from collections.abc import Iterator
from typing import Any, get_args, get_origin, get_type_hints

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import AbstractMesh, Mesh
from jax.sharding import PartitionSpec as P
from torch._subclasses.fake_tensor import FakeTensorMode
from torch_tpu._internal import pallas

import vllm_torchtpu.models.deepseek_v41.experimental.adapter as dsv41_ops
from vllm_torchtpu.models.deepseek_v41.experimental.adapter import csa2_adapter
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.cache import (
    encode_csa2_kv,
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.csa2 import csa2
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.paged_swa import (
    swa_word_pages,
    write_swa_word_pool,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@dataclasses.dataclass
class _DummyCache:
    raw: torch.Tensor
    shape: tuple[int, ...]
    raw_hi: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    scale_hi: torch.Tensor | None = None
    page_stride: int = 64
    row_offset: int = 0
    total_rows: int = 256


@pytest.fixture(autouse=True)
def _restore_adapter_ops() -> Iterator[None]:
    """Keep module-global ``_ops`` and ``_ops_by_mesh`` isolated across tests."""
    prev_ops = dict(csa2_adapter._ops)
    prev_by_mesh = {k: dict(v) for k, v in csa2_adapter._ops_by_mesh.items()}
    yield
    csa2_adapter._ops.clear()
    csa2_adapter._ops.update(prev_ops)
    csa2_adapter._ops_by_mesh.clear()
    csa2_adapter._ops_by_mesh.update(prev_by_mesh)


def _ensure_tpu_ops_initialized() -> Mesh:
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU hardware backend")
    mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=mesh):
        csa2_adapter.initialize_csa2_ops()
    return mesh


def test_exports_and_inverse_rope_layout_and_signs():
    assert dsv41_ops.csa2_adapter is csa2_adapter
    assert "csa2_adapter" in dsv41_ops.__all__
    for name in (
        "GatheredKVCache",
        "PagedCacheView",
        "attention",
        "initialize_csa2_ops",
        "prepare_publish_swa",
        "prepare_swa",
        "prepare_swa_tables",
        "publish_main",
        "publish_swa",
        "reuse_gathered_kv",
    ):
        assert name in csa2_adapter.__all__

    tokens = 4
    cos_half = np.linspace(0.1, 0.9, tokens * 32, dtype=np.float32).reshape(tokens, 32)
    sin_half = np.linspace(-0.5, 0.5, tokens * 32, dtype=np.float32).reshape(tokens, 32)
    rope_rows = jnp.asarray(np.concatenate((cos_half, sin_half), axis=1))

    table = np.asarray(csa2_adapter._inverse_rope(rope_rows))
    assert table.shape == (tokens, 2, 128)
    np.testing.assert_array_equal(table[:, 0, :64], 1.0)
    np.testing.assert_array_equal(table[:, 1, :64], 0.0)
    np.testing.assert_allclose(table[:, 0, 64:], np.repeat(cos_half, 2, axis=1))
    expected_sin = np.repeat(sin_half, 2, axis=1) * np.where(
        np.arange(64) % 2 == 0, 1.0, -1.0
    )
    np.testing.assert_allclose(table[:, 1, 64:], expected_sin)


def test_fake_kernels_preserve_shapes():
    q = torch.empty((16, 8, 512), dtype=torch.bfloat16)
    raw = torch.empty((128, 128), dtype=torch.int32)
    raw_hi = torch.empty((128, 128), dtype=torch.int32)
    scales = torch.empty((128,), dtype=torch.float32)
    selected = torch.empty((16, 512), dtype=torch.int32)
    pages = torch.empty((4, 8), dtype=torch.int32)
    starts = torch.empty((5,), dtype=torch.int32)
    positions = torch.empty((16,), dtype=torch.int32)
    sink = torch.empty((8,), dtype=torch.float32)
    rope_rows = torch.empty((16, 64), dtype=torch.float32)
    metadata = torch.empty((4, 6), dtype=torch.int32)
    bounds = torch.empty((4, 2), dtype=torch.int32)

    out, words, out_scales, counts = csa2_adapter._fake_gather_attend(
        q,
        raw,
        None,
        scales,
        None,
        selected,
        pages,
        starts,
        raw,
        None,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        64,
        64,
        2,
        1.0,
        False,
        6,
    )
    assert out.shape == q.shape
    assert words.shape == (16, 512, 128)
    assert out_scales.shape == (16, 512)
    assert counts.shape == (16,)

    table = torch.empty((4, 8), dtype=torch.int32)
    minimum = torch.empty((4,), dtype=torch.int32)
    values = torch.empty((16, 512), dtype=torch.bfloat16)

    for page_size in (32, 64, 128):
        expected_cols = (16 + 128 + page_size - 1) // page_size + 1
        meta, bnds, records = csa2_adapter._fake_metadata(
            table, starts, positions, minimum, page_size, page_size, 0, False
        )
        assert meta.shape == (4, 2 + expected_cols)
        assert bnds.shape == (4, 2)
        assert records.shape == (16,)

        g_meta, g_bounds, g_records = csa2_adapter._fake_metadata_tables(
            [table, table, table],
            starts,
            positions,
            minimum,
            page_size,
            page_size,
            0,
            False,
        )
        assert g_meta.shape == (3, *meta.shape)
        assert g_bounds.shape == (4, 2)
        assert g_records.shape == (3, 16)

        p_raw, p_meta, p_bounds, p_recs = csa2_adapter._fake_prepare_publish_swa(
            raw, table, starts, positions, minimum, values, page_size, page_size, 0
        )
        assert p_raw.shape == raw.shape
        assert p_meta.shape == meta.shape
        assert p_bounds.shape == bnds.shape
        assert p_recs.shape == records.shape

        (
            b_raw,
            b_hi,
            b_meta,
            b_bounds,
            b_recs,
        ) = csa2_adapter._fake_prepare_publish_swa_banked(
            raw,
            raw_hi,
            table,
            starts,
            positions,
            minimum,
            values,
            page_size,
            page_size,
            0,
        )
        assert b_raw.shape == raw.shape and b_hi.shape == raw_hi.shape
        assert b_meta.shape == meta.shape
        assert b_bounds.shape == bnds.shape
        assert b_recs.shape == records.shape


@pytest.mark.parametrize("row_offset", [0, 64])
@pytest.mark.parametrize("non_causal", [False, True])
def test_metadata_tables_matches_per_table_metadata(
    row_offset: int, non_causal: bool
) -> None:
    """Plain-JAX CPU check comparing ``_metadata_tables`` to per-table ``_metadata``."""
    page_size = 32
    page_stride = 96
    # Use start position 159 (= 127 + page_size) for request 1 so
    # non_causal=True (left=31, first_page=0) differs from non_causal=False
    # (left=32, first_page=1) in both bounds and metadata.
    tables = [
        jnp.array(
            [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]], jnp.int32
        ),
        jnp.array(
            [[2, 4, 6, 8, 10, 12, 14, 16], [1, 3, 5, 7, 9, 11, 13, 15]], jnp.int32
        ),
        jnp.array(
            [[17, 18, 19, 20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 30, 31, 32]],
            jnp.int32,
        ),
    ]
    starts = jnp.array([0, 3, 6], dtype=jnp.int32)
    positions = jnp.array([0, 1, 2, 159, 160, 161, 0, 0], dtype=jnp.int32)
    minimum = jnp.array([0, 10], dtype=jnp.int32)

    batched_meta, shared_bounds, batched_records = csa2_adapter._metadata_tables(
        tables,
        starts,
        positions,
        minimum,
        page_size,
        page_stride,
        row_offset,
        non_causal,
    )
    assert batched_meta.shape[0] == len(tables)
    assert batched_records.shape == (len(tables), positions.shape[0])

    for idx, table in enumerate(tables):
        exp_meta, exp_bounds, exp_records = csa2_adapter._metadata(
            table,
            starts,
            positions,
            minimum,
            page_size,
            page_stride,
            row_offset,
            non_causal,
        )
        np.testing.assert_array_equal(
            np.asarray(batched_meta[idx]), np.asarray(exp_meta)
        )
        np.testing.assert_array_equal(np.asarray(shared_bounds), np.asarray(exp_bounds))
        np.testing.assert_array_equal(
            np.asarray(batched_records[idx]), np.asarray(exp_records)
        )

    other_meta, other_bounds, _ = csa2_adapter._metadata_tables(
        tables,
        starts,
        positions,
        minimum,
        page_size,
        page_stride,
        row_offset,
        not non_causal,
    )
    assert not np.array_equal(np.asarray(batched_meta), np.asarray(other_meta))
    assert not np.array_equal(np.asarray(shared_bounds), np.asarray(other_bounds))

    if row_offset != 0:
        zero_meta, _, zero_records = csa2_adapter._metadata_tables(
            tables,
            starts,
            positions,
            minimum,
            page_size,
            page_stride,
            0,
            non_causal,
        )
        assert not np.array_equal(np.asarray(batched_meta), np.asarray(zero_meta))
        assert not np.array_equal(np.asarray(batched_records), np.asarray(zero_records))


def test_sharded_op_wrappers_have_explicit_typed_signatures_and_derived_specs():
    mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    wrappers = csa2_adapter._build_sharded_op_wrappers(mesh)
    assert len(wrappers) == 11

    expected_spec_counts: dict[str, tuple[int, int, int]] = {
        # name: (num_tensor_specs, num_static_specs, num_outputs)
        "metadata": (4, 4, 3),
        "metadata_tables": (4, 4, 3),
        "prepare_publish_swa": (6, 4, 4),
        "prepare_publish_swa_banked": (7, 4, 5),
        "publish_main": (5, 0, 2),
        "publish_main_banked": (7, 0, 4),
        "publish_swa": (3, 4, 1),
        "publish_swa_banked": (4, 4, 2),
        "attend": (12, 5, 1),
        "attend_swa": (9, 4, 1),
        "gather_attend": (16, 7, 4),
    }

    for name, wrapper, donated, fake in wrappers:
        sig = inspect.signature(wrapper)
        fake_sig = inspect.signature(fake)
        hints = get_type_hints(wrapper)
        for param in sig.parameters.values():
            assert param.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ), f"{name} wrapper uses *args/**kwargs"
            assert param.annotation is not inspect.Parameter.empty, (
                f"{name}.{param.name} missing annotation"
            )
        for param in fake_sig.parameters.values():
            assert param.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ), f"{name} fake uses *args/**kwargs"
        assert len(sig.parameters) == len(fake_sig.parameters), (
            f"{name} wrapper/fake arity mismatch"
        )
        in_specs, out_specs = csa2_adapter._derive_op_specs(wrapper)
        n_tensors, n_statics, n_outputs = expected_spec_counts[name]
        assert in_specs == (P(),) * n_tensors + (None,) * n_statics
        expected_out = P() if n_outputs == 1 else (P(),) * n_outputs
        assert out_specs == expected_out
        ret_hint = hints["return"]
        if n_outputs == 1:
            assert ret_hint is jax.Array
        else:
            assert (
                get_origin(ret_hint) is tuple and len(get_args(ret_hint)) == n_outputs
            )
        for arg_idx in donated:
            assert in_specs[arg_idx] == P(), (
                f"{name} donated arg {arg_idx} must be a tensor operand"
            )


def test_initialize_csa2_ops_multi_device_mesh_specs_and_fake_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-device registration passes derived specs and caches per mesh."""
    csa2_adapter._ops.clear()
    csa2_adapter._ops_by_mesh.clear()

    recorded: list[dict[str, Any]] = []
    real_jax_op = pallas.jax_op

    def _spy_jax_op(name: str, fn: Any, **kwargs: Any):
        recorded.append({"name": name, "fn": fn, **kwargs})
        return real_jax_op(name, fn, **kwargs)

    monkeypatch.setattr(pallas, "jax_op", _spy_jax_op)

    expected_donated: dict[str, tuple[int, ...]] = {
        "metadata": (),
        "metadata_tables": (),
        "prepare_publish_swa": (0,),
        "prepare_publish_swa_banked": (0, 1),
        "publish_main": (0, 1),
        "publish_main_banked": (0, 1, 2, 3),
        "publish_swa": (0,),
        "publish_swa_banked": (0, 1),
        "attend": (),
        "attend_swa": (),
        "gather_attend": (),
    }

    multi_mesh = AbstractMesh((2,), ("data",))
    with set_vllm_model_wrapper_context(mesh=multi_mesh):
        csa2_adapter.initialize_csa2_ops()
        assert len(csa2_adapter._ops) == 11
        assert len(recorded) == 11
        for reg in recorded:
            assert reg["name"].startswith("pallas::deepseek_v41_csa2_")
            assert reg["name"].endswith("_mesh_data2")
            base_name = (
                reg["name"]
                .removeprefix("pallas::deepseek_v41_csa2_")
                .removesuffix("_mesh_data2")
            )
            assert reg["mesh"] is multi_mesh
            assert reg["donate_argnums"] == expected_donated[base_name]
            expected_in_specs, _ = csa2_adapter._derive_op_specs(reg["fn"])
            assert reg["input_partition_specs"] == expected_in_specs

        first_multi_ops = dict(csa2_adapter._ops)
        # Re-initializing under the same mesh hits _ops_by_mesh without re-registering.
        csa2_adapter._ops.clear()
        csa2_adapter.initialize_csa2_ops()
        assert len(recorded) == 11
        assert csa2_adapter._ops == first_multi_ops

        with FakeTensorMode():
            table = torch.empty((2, 8), dtype=torch.int32)
            starts = torch.tensor([0, 4, 8], dtype=torch.int32)
            positions = torch.empty((8,), dtype=torch.int32)
            minimum = torch.empty((2,), dtype=torch.int32)
            cache = _DummyCache(
                raw=torch.empty((256, 128), dtype=torch.int32),
                scale=torch.empty((256,), dtype=torch.float32),
                shape=(4, 64),
            )
            meta, bounds, recs = csa2_adapter.prepare_swa_tables(
                (table, table), starts, positions, minimum, cache, non_causal=True
            )
            assert (
                meta.shape[0] == 2 and bounds.shape == (2, 2) and recs.shape == (2, 8)
            )
            out = csa2_adapter.attention(
                torch.empty((8, 8, 512), dtype=torch.bfloat16),
                cache,
                cache,
                torch.empty((8, 512), dtype=torch.int32),
                torch.empty((2, 4), dtype=torch.int32),
                starts,
                starts,
                positions,
                torch.empty((8,), dtype=torch.float32),
                torch.empty((8, 64), dtype=torch.float32),
                meta[0],
                bounds,
                ratio=2,
                scale=1.0,
                non_causal=True,
            )
            assert out.shape == (8, 8, 512)

    # Single-device mesh registers unsuffixed ops with mesh=None / specs=None,
    # and switching back to multi_mesh restores the cached multi-device ops.
    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh):
        csa2_adapter.initialize_csa2_ops()
        assert len(recorded) == 22
        for reg in recorded[11:]:
            assert "_mesh_" not in reg["name"]
            base_name = reg["name"].removeprefix("pallas::deepseek_v41_csa2_")
            assert reg["mesh"] is None
            assert reg["input_partition_specs"] is None
            assert reg["donate_argnums"] == expected_donated[base_name]
        single_ops = dict(csa2_adapter._ops)
        assert single_ops["metadata"] is not first_multi_ops["metadata"]

    with set_vllm_model_wrapper_context(mesh=multi_mesh):
        csa2_adapter.initialize_csa2_ops()
        assert len(recorded) == 22
        assert csa2_adapter._ops == first_multi_ops


def test_attention_reuses_gathered_kv_and_dispatches_swa_only(monkeypatch):
    calls: list[tuple[str, int, bool]] = []

    def fake_attend_swa(q, *args):
        calls.append(("attend_swa", args[-1], args[-2]))
        return torch.full_like(q, 1.0)

    def fake_gather_attend(q, raw, *args):
        calls.append(("gather_attend", args[-2], args[-3]))
        return (
            torch.full_like(q, 2.0),
            torch.zeros((q.shape[0], 512, 128), dtype=torch.int32),
            torch.zeros((q.shape[0], 512), dtype=torch.float32),
            torch.full((q.shape[0],), 512, dtype=torch.int32),
        )

    def fake_attend(q, *args):
        calls.append(("attend", args[-1], args[-2]))
        return torch.full_like(q, 3.0)

    monkeypatch.setattr(
        csa2_adapter,
        "_ops",
        {
            "attend_swa": fake_attend_swa,
            "gather_attend": fake_gather_attend,
            "attend": fake_attend,
        },
    )

    q = torch.zeros((8, 4, 512), dtype=torch.bfloat16)
    swa = _DummyCache(raw=torch.zeros((256, 128), dtype=torch.int32), shape=(4, 64))
    main = _DummyCache(
        raw=torch.zeros((256, 128), dtype=torch.int32),
        scale=torch.zeros((256,), dtype=torch.float32),
        shape=(4, 64),
    )
    pages = torch.zeros((1, 4), dtype=torch.int32)
    starts = torch.tensor([0, 8], dtype=torch.int32)
    positions = torch.arange(8, dtype=torch.int32)
    sink = torch.zeros((4,), dtype=torch.float32)
    rope_rows = torch.zeros((8, 64), dtype=torch.float32)
    metadata = torch.zeros((1, 6), dtype=torch.int32)
    bounds = torch.zeros((1, 2), dtype=torch.int32)

    # SWA-only path (zero selected main records, non_causal=True)
    empty_records = torch.zeros((8, 0), dtype=torch.int32)
    out_swa = csa2_adapter.attention(
        q,
        swa,
        main,
        empty_records,
        pages,
        starts,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        ratio=0,
        scale=1.0,
        non_causal=True,
    )
    assert out_swa.eq(1.0).all()

    # First call gathers and caches; second call inside reuse_gathered_kv reuses it.
    records = torch.zeros((8, 512), dtype=torch.int32)
    with csa2_adapter.reuse_gathered_kv():
        out1 = csa2_adapter.attention(
            q,
            swa,
            main,
            records,
            pages,
            starts,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            ratio=2,
            scale=1.0,
            non_causal=False,
        )
        out2 = csa2_adapter.attention(
            q,
            swa,
            main,
            records,
            pages,
            starts,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            ratio=2,
            scale=1.0,
            non_causal=True,
        )
    assert out1.eq(2.0).all()
    assert out2.eq(3.0).all()

    # Prefill bucket (> 384 tokens) selects _PREFILL_BQ (16).
    q_prefill = torch.zeros((512, 4, 512), dtype=torch.bfloat16)
    csa2_adapter.attention(
        q_prefill,
        swa,
        main,
        torch.zeros((512, 0), dtype=torch.int32),
        pages,
        torch.tensor([0, 512], dtype=torch.int32),
        torch.tensor([0, 512], dtype=torch.int32),
        torch.arange(512, dtype=torch.int32),
        sink,
        torch.zeros((512, 64), dtype=torch.float32),
        metadata,
        bounds,
        ratio=0,
        scale=1.0,
        non_causal=False,
    )

    assert calls == [
        ("attend_swa", csa2_adapter._DECODE_VERIFY_BQ, True),
        ("gather_attend", csa2_adapter._DECODE_VERIFY_BQ, False),
        ("attend", csa2_adapter._DECODE_VERIFY_BQ, True),
        ("attend_swa", csa2_adapter._PREFILL_BQ, False),
    ]


@pytest.mark.parametrize("banked", [False, True])
def test_attention_pages_none_builds_synthetic_page_table(
    monkeypatch: pytest.MonkeyPatch, banked: bool
) -> None:
    captured: list[dict[str, Any]] = []

    def spy_gather_attend(
        q,
        raw,
        high,
        scales,
        high_scales,
        selected,
        pages,
        main_starts,
        swa,
        swa_high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        main_page_size,
        swa_page_size,
        ratio,
        scale,
        non_causal,
        bq,
        fusion_mode,
    ):
        captured.append(
            {
                "pages": pages.clone(),
                "main_starts": main_starts.clone(),
                "main_page_size": main_page_size,
                "fusion_mode": fusion_mode,
            }
        )
        return (
            torch.full_like(q, 2.0),
            torch.zeros((q.shape[0], 512, 128), dtype=torch.int32),
            torch.zeros((q.shape[0], 512), dtype=torch.float32),
            torch.full((q.shape[0],), 512, dtype=torch.int32),
        )

    monkeypatch.setattr(csa2_adapter, "_ops", {"gather_attend": spy_gather_attend})

    bank0_rows, bank1_rows = (192, 128) if banked else (256, 0)
    total_rows = bank0_rows + bank1_rows
    main = _DummyCache(
        raw=torch.zeros((bank0_rows, 128), dtype=torch.int32),
        raw_hi=torch.zeros((bank1_rows, 128), dtype=torch.int32) if banked else None,
        scale=torch.zeros((bank0_rows,), dtype=torch.float32),
        scale_hi=torch.zeros((bank1_rows,), dtype=torch.float32) if banked else None,
        shape=(total_rows // 64, 64),
        total_rows=total_rows,
    )
    swa = _DummyCache(raw=torch.zeros((256, 128), dtype=torch.int32), shape=(4, 64))
    q = torch.zeros((8, 4, 512), dtype=torch.bfloat16)
    records = torch.zeros((8, 512), dtype=torch.int32)
    starts = torch.tensor([0, 3, 8], dtype=torch.int32)

    out = csa2_adapter.attention(
        q,
        swa,
        main,
        records,
        None,
        None,
        starts,
        torch.arange(8, dtype=torch.int32),
        torch.zeros((4,), dtype=torch.float32),
        torch.zeros((8, 64), dtype=torch.float32),
        torch.zeros((2, 6), dtype=torch.int32),
        torch.zeros((2, 2), dtype=torch.int32),
        ratio=2,
        scale=1.0,
        non_causal=False,
        fusion_mode="off",
    )
    assert out.eq(2.0).all()
    assert len(captured) == 1
    expected_page_size = 64 if banked else 256
    expected_pages = torch.arange(total_rows // expected_page_size, dtype=torch.int32)[
        None, :
    ]
    assert captured[0]["main_page_size"] == expected_page_size
    assert torch.equal(captured[0]["pages"], expected_pages)
    assert torch.equal(
        captured[0]["main_starts"], torch.tensor([0, 8], dtype=torch.int32)
    )
    assert captured[0]["fusion_mode"] == "off"

    # pages=None rejects non-zero main.row_offset.
    offset_main = _DummyCache(
        raw=main.raw,
        raw_hi=main.raw_hi,
        scale=main.scale,
        scale_hi=main.scale_hi,
        shape=main.shape,
        row_offset=64,
        total_rows=total_rows,
    )
    with pytest.raises(ValueError, match="row_offset"):
        csa2_adapter.attention(
            q,
            swa,
            offset_main,
            records,
            None,
            None,
            starts,
            torch.arange(8, dtype=torch.int32),
            torch.zeros((4,), dtype=torch.float32),
            torch.zeros((8, 64), dtype=torch.float32),
            torch.zeros((2, 6), dtype=torch.int32),
            torch.zeros((2, 2), dtype=torch.int32),
            ratio=2,
            scale=1.0,
            non_causal=False,
        )


def test_attention_maps_main_page_stride_and_row_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_pages: list[torch.Tensor] = []

    def spy_gather_attend(q, raw, high, scales, high_scales, selected, pages, *args):
        captured_pages.append(pages.clone())
        return (
            torch.full_like(q, 2.0),
            torch.zeros((q.shape[0], 512, 128), dtype=torch.int32),
            torch.zeros((q.shape[0], 512), dtype=torch.float32),
            torch.full((q.shape[0],), 512, dtype=torch.int32),
        )

    monkeypatch.setattr(csa2_adapter, "_ops", {"gather_attend": spy_gather_attend})

    q = torch.zeros((4, 4, 512), dtype=torch.bfloat16)
    swa = _DummyCache(raw=torch.zeros((256, 128), dtype=torch.int32), shape=(4, 64))
    main = _DummyCache(
        raw=torch.zeros((1024, 128), dtype=torch.int32),
        scale=torch.zeros((1024,), dtype=torch.float32),
        shape=(8, 64),
        page_stride=128,
        row_offset=64,
        total_rows=1024,
    )
    pages = torch.tensor([[0, 2, 3]], dtype=torch.int32)
    starts = torch.tensor([0, 4], dtype=torch.int32)

    csa2_adapter.attention(
        q,
        swa,
        main,
        torch.zeros((4, 512), dtype=torch.int32),
        pages,
        starts,
        starts,
        torch.arange(4, dtype=torch.int32),
        torch.zeros((4,), dtype=torch.float32),
        torch.zeros((4, 64), dtype=torch.float32),
        torch.zeros((1, 6), dtype=torch.int32),
        torch.zeros((1, 2), dtype=torch.int32),
        ratio=2,
        scale=1.0,
        non_causal=False,
    )
    # pages * (128 // 64) + (64 // 64) == [[1, 5, 7]]
    assert len(captured_pages) == 1
    assert torch.equal(captured_pages[0], torch.tensor([[1, 5, 7]], dtype=torch.int32))

    # Unaligned page_stride or row_offset raises ValueError.
    for bad_stride, bad_offset in ((96, 0), (128, 32), (64, 32)):
        bad_main = _DummyCache(
            raw=main.raw,
            scale=main.scale,
            shape=(8, 64),
            page_stride=bad_stride,
            row_offset=bad_offset,
            total_rows=1024,
        )
        with pytest.raises(ValueError, match="multiples of page_size"):
            csa2_adapter.attention(
                q,
                swa,
                bad_main,
                torch.zeros((4, 512), dtype=torch.int32),
                pages,
                starts,
                starts,
                torch.arange(4, dtype=torch.int32),
                torch.zeros((4,), dtype=torch.float32),
                torch.zeros((4, 64), dtype=torch.float32),
                torch.zeros((1, 6), dtype=torch.int32),
                torch.zeros((1, 2), dtype=torch.int32),
                ratio=2,
                scale=1.0,
                non_causal=False,
            )


def test_publish_helpers_update_single_and_banked_caches(monkeypatch):
    seen: list[tuple[str, int]] = []

    def make_op(name, fn):
        def call(*args):
            seen.append((name, len(args)))
            return fn(*args)

        return call

    monkeypatch.setattr(
        csa2_adapter,
        "_ops",
        {
            "publish_main": make_op("publish_main", lambda r, s, *_: (r + 1, s + 2.0)),
            "publish_main_banked": make_op(
                "publish_main_banked",
                lambda r, h, s, hs, *_: (r + 1, h + 1, s + 2.0, hs + 3.0),
            ),
            "publish_swa": make_op("publish_swa", lambda r, *_: r + 3),
            "publish_swa_banked": make_op(
                "publish_swa_banked", lambda r, h, *_: (r + 3, h + 3)
            ),
        },
    )

    records = torch.arange(4, dtype=torch.int32)
    words = torch.zeros((4, 128), dtype=torch.int32)
    scales = torch.zeros((4,), dtype=torch.float32)

    single = _DummyCache(
        raw=torch.zeros((8, 128), dtype=torch.int32),
        scale=torch.zeros((8,), dtype=torch.float32),
        shape=(1, 64),
    )
    csa2_adapter.publish_main(single, records, words, scales)
    assert single.raw.eq(1).all() and single.scale is not None
    assert single.scale.eq(2.0).all()

    csa2_adapter.publish_swa(single, records, torch.zeros((4, 512)))
    assert single.raw.eq(4).all()

    banked = _DummyCache(
        raw=torch.zeros((8, 128), dtype=torch.int32),
        raw_hi=torch.zeros((8, 128), dtype=torch.int32),
        scale=torch.zeros((8,), dtype=torch.float32),
        scale_hi=torch.zeros((8,), dtype=torch.float32),
        shape=(1, 64),
    )
    csa2_adapter.publish_main(banked, records, words, scales)
    assert banked.raw.eq(1).all() and banked.raw_hi is not None
    assert banked.raw_hi.eq(1).all()
    assert banked.scale is not None and banked.scale.eq(2.0).all()
    assert banked.scale_hi is not None and banked.scale_hi.eq(3.0).all()

    csa2_adapter.publish_swa(banked, records, torch.zeros((4, 512)), fusion_mode="off")
    assert banked.raw.eq(4).all() and banked.raw_hi.eq(4).all()
    assert [name for name, _ in seen] == [
        "publish_main",
        "publish_swa",
        "publish_main_banked",
        "publish_swa_banked",
    ]
    with pytest.raises(ValueError):
        csa2_adapter.publish_swa(
            single, records, torch.zeros((4, 512)), fusion_mode="invalid"
        )


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("page_size", [32, 64, 128])
def test_prepare_publish_swa_forwards_page_size_and_updates_pool(
    monkeypatch, banked: bool, page_size: int
):
    seen_static: list[tuple[int, int, int, str]] = []

    def fake_single(r, t, st, pos, mn, vals, ps, stride, offset, mode):
        seen_static.append((ps, stride, offset, mode))
        return (
            r + 5,
            torch.ones((1, 4), dtype=torch.int32),
            torch.ones((1, 2), dtype=torch.int32),
            torch.ones((4,), dtype=torch.int32),
        )

    def fake_banked(r, h, t, st, pos, mn, vals, ps, stride, offset, mode):
        seen_static.append((ps, stride, offset, mode))
        return (
            r + 5,
            h + 6,
            torch.ones((1, 4), dtype=torch.int32),
            torch.ones((1, 2), dtype=torch.int32),
            torch.ones((4,), dtype=torch.int32),
        )

    monkeypatch.setattr(
        csa2_adapter,
        "_ops",
        {
            "prepare_publish_swa": fake_single,
            "prepare_publish_swa_banked": fake_banked,
        },
    )
    cache = _DummyCache(
        raw=torch.zeros((8, 128), dtype=torch.int32),
        raw_hi=torch.zeros((8, 128), dtype=torch.int32) if banked else None,
        shape=(1, page_size),
        page_stride=page_size * 2,
        row_offset=page_size,
    )
    meta, bounds, recs = csa2_adapter.prepare_publish_swa(
        torch.zeros((1, 2), dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        cache,
        torch.zeros((4, 512)),
        fusion_mode="off",
    )
    assert cache.raw.eq(5).all()
    if banked:
        assert cache.raw_hi is not None and cache.raw_hi.eq(6).all()
    assert meta.shape == (1, 4) and bounds.shape == (1, 2) and recs.shape == (4,)
    assert seen_static == [(page_size, page_size * 2, page_size, "off")]


def test_prepare_swa_tables_forwards_row_offset_and_rejects_empty(monkeypatch):
    seen: list[tuple[Any, ...]] = []

    def spy_metadata_tables(
        tables, starts, positions, minimum, page_size, page_stride, row_offset, nc
    ):
        seen.append((type(tables), len(tables), page_size, page_stride, row_offset, nc))
        return (
            torch.zeros((len(tables), 2, 5), dtype=torch.int32),
            torch.zeros((2, 2), dtype=torch.int32),
            torch.zeros((len(tables), 4), dtype=torch.int32),
        )

    monkeypatch.setattr(csa2_adapter, "_ops", {"metadata_tables": spy_metadata_tables})
    cache = _DummyCache(
        raw=torch.zeros((16, 128), dtype=torch.int32),
        shape=(2, 32),
        page_stride=96,
        row_offset=64,
    )
    t0 = torch.zeros((2, 4), dtype=torch.int32)
    t1 = torch.ones((2, 4), dtype=torch.int32)
    csa2_adapter.prepare_swa_tables(
        (t0, t1),
        torch.tensor([0, 2, 4], dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        cache,
        non_causal=True,
    )
    assert seen == [(list, 2, 32, 96, 64, True)]

    with pytest.raises(ValueError, match="at least one block table"):
        csa2_adapter.prepare_swa_tables(
            (),
            torch.tensor([0, 2], dtype=torch.int32),
            torch.arange(2, dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            cache,
            non_causal=False,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("row_offset", [0, 64])
@pytest.mark.parametrize("non_causal", [False, True])
def test_tpu_prepare_swa_and_tables_match_direct_kernel(
    row_offset: int, non_causal: bool
) -> None:
    _ensure_tpu_ops_initialized()
    device = torch.device("tpu")
    page_size, page_stride = 64, 128
    # Request 1 starts at position 191 (= 127 + page_size) so non_causal=True
    # (left=63, first_page=0) differs from non_causal=False (left=64,
    # first_page=1) in both bounds and metadata.
    tables_np = [
        np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=np.int32),
        np.array([[2, 4, 6, 8, 10, 12], [1, 3, 5, 7, 9, 11]], dtype=np.int32),
    ]
    starts_np = np.array([0, 4, 8], dtype=np.int32)
    positions_np = np.array([0, 1, 2, 3, 191, 192, 193, 194], dtype=np.int32)
    minimum_np = np.array([0, 10], dtype=np.int32)

    cache = _DummyCache(
        raw=torch.zeros((2048, 128), dtype=torch.int32, device=device),
        shape=(16, page_size),
        page_stride=page_stride,
        row_offset=row_offset,
        total_rows=1024,
    )
    starts_t = torch.from_numpy(starts_np).to(device)
    positions_t = torch.from_numpy(positions_np).to(device)
    minimum_t = torch.from_numpy(minimum_np).to(device)
    tables_t = [torch.from_numpy(t).to(device) for t in tables_np]

    meta_single, bounds_single, recs_single = csa2_adapter.prepare_swa(
        tables_t[0], starts_t, positions_t, minimum_t, cache, non_causal
    )
    meta_multi, bounds_multi, recs_multi = csa2_adapter.prepare_swa_tables(
        tuple(tables_t), starts_t, positions_t, minimum_t, cache, non_causal
    )
    other_meta, other_bounds, _ = csa2_adapter.prepare_swa(
        tables_t[0], starts_t, positions_t, minimum_t, cache, not non_causal
    )
    torch.accelerator.synchronize()

    assert not np.array_equal(meta_single.cpu().numpy(), other_meta.cpu().numpy())
    assert not np.array_equal(bounds_single.cpu().numpy(), other_bounds.cpu().numpy())

    for idx, table_np in enumerate(tables_np):
        exp_meta, exp_bounds, exp_recs = prepare_swa_metadata(
            jnp.asarray(table_np),
            jnp.asarray(starts_np),
            jnp.asarray(positions_np),
            jnp.asarray(minimum_np),
            page_size=page_size,
            page_stride=page_stride,
            row_offset=row_offset,
            non_causal=non_causal,
        )
        if idx == 0:
            np.testing.assert_array_equal(
                meta_single.cpu().numpy(), np.asarray(exp_meta)
            )
            np.testing.assert_array_equal(
                bounds_single.cpu().numpy(), np.asarray(exp_bounds)
            )
            np.testing.assert_array_equal(
                recs_single.cpu().numpy(), np.asarray(exp_recs)
            )
        np.testing.assert_array_equal(
            meta_multi[idx].cpu().numpy(), np.asarray(exp_meta)
        )
        np.testing.assert_array_equal(
            bounds_multi.cpu().numpy(), np.asarray(exp_bounds)
        )
        np.testing.assert_array_equal(
            recs_multi[idx].cpu().numpy(), np.asarray(exp_recs)
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
def test_tpu_publish_main_and_swa_match_direct_kernels(banked: bool) -> None:
    _ensure_tpu_ops_initialized()
    device = torch.device("tpu")
    rng = np.random.default_rng(101 + int(banked))

    # 1. publish_main (single and banked, checking both words and scales)
    bank0_rows, bank1_rows = 2048, 1024
    total_rows = bank0_rows + bank1_rows if banked else bank0_rows
    orig_words = rng.integers(-(1 << 30), 1 << 30, (total_rows, 128), dtype=np.int32)
    orig_scales = rng.uniform(0.1, 2.0, (total_rows,)).astype(np.float32)
    records_np = np.array(
        [0, 17, bank0_rows - 1, bank0_rows, total_rows - 1]
        if banked
        else [0, 17, 512, bank0_rows - 1],
        dtype=np.int32,
    )
    latents_bf16 = jnp.asarray(
        rng.standard_normal((len(records_np), 512)) * 0.25, dtype=jnp.bfloat16
    )
    enc_words_j, enc_scales_j = encode_csa2_kv(latents_bf16)
    enc_words_np = np.asarray(enc_words_j).copy()
    enc_scales_np = np.asarray(enc_scales_j).copy()

    main_cache = _DummyCache(
        raw=torch.from_numpy(orig_words[:bank0_rows].copy()).to(device),
        raw_hi=(
            torch.from_numpy(orig_words[bank0_rows:].copy()).to(device)
            if banked
            else None
        ),
        scale=torch.from_numpy(orig_scales[:bank0_rows].copy()).to(device),
        scale_hi=(
            torch.from_numpy(orig_scales[bank0_rows:].copy()).to(device)
            if banked
            else None
        ),
        shape=(total_rows // 64, 64),
        total_rows=total_rows,
    )
    csa2_adapter.publish_main(
        main_cache,
        torch.from_numpy(records_np).to(device),
        torch.from_numpy(enc_words_np).to(device),
        torch.from_numpy(enc_scales_np).to(device),
    )
    torch.accelerator.synchronize()

    jax_words_in = (
        (jnp.asarray(orig_words[:bank0_rows]), jnp.asarray(orig_words[bank0_rows:]))
        if banked
        else jnp.asarray(orig_words)
    )
    jax_scales_in = (
        (jnp.asarray(orig_scales[:bank0_rows]), jnp.asarray(orig_scales[bank0_rows:]))
        if banked
        else jnp.asarray(orig_scales)
    )
    exp_words, exp_scales = publish_csa2_kv(
        jax_words_in, jax_scales_in, jnp.asarray(records_np), enc_words_j, enc_scales_j
    )
    if banked:
        assert main_cache.raw_hi is not None
        assert main_cache.scale is not None and main_cache.scale_hi is not None
        assert isinstance(exp_words, tuple) and isinstance(exp_scales, tuple)
        np.testing.assert_array_equal(
            main_cache.raw.cpu().numpy(), np.asarray(exp_words[0])
        )
        np.testing.assert_array_equal(
            main_cache.raw_hi.cpu().numpy(), np.asarray(exp_words[1])
        )
        np.testing.assert_array_equal(
            main_cache.scale.cpu().numpy(), np.asarray(exp_scales[0])
        )
        np.testing.assert_array_equal(
            main_cache.scale_hi.cpu().numpy(), np.asarray(exp_scales[1])
        )
    else:
        assert main_cache.scale is not None
        np.testing.assert_array_equal(
            main_cache.raw.cpu().numpy(), np.asarray(exp_words)
        )
        np.testing.assert_array_equal(
            main_cache.scale.cpu().numpy(), np.asarray(exp_scales)
        )

    # 2. publish_swa (single and banked)
    page_size = 64
    swa_bank_rows = 2048
    swa_total_raw = swa_bank_rows * (2 if banked else 1)
    swa_orig = rng.integers(-(1 << 30), 1 << 30, (swa_total_raw, 128), dtype=np.int32)
    swa_recs = np.array(
        [64, 65, 130, swa_bank_rows // 2 + 2, swa_bank_rows // 2 + 3]
        if banked
        else [64, 65, 130, 511],
        dtype=np.int32,
    )
    swa_vals_np = np.asarray(
        jnp.asarray(rng.standard_normal((len(swa_recs), 512)) * 0.2, dtype=jnp.bfloat16)
    )
    swa_cache = _DummyCache(
        raw=torch.from_numpy(swa_orig[:swa_bank_rows].copy()).to(device),
        raw_hi=(
            torch.from_numpy(swa_orig[swa_bank_rows:].copy()).to(device)
            if banked
            else None
        ),
        shape=(swa_total_raw // (2 * page_size), page_size),
        page_stride=page_size,
        total_rows=swa_total_raw // 2,
    )
    csa2_adapter.publish_swa(
        swa_cache,
        torch.from_numpy(swa_recs).to(device),
        torch.from_numpy(swa_vals_np.astype(np.float32)).to(
            device=device, dtype=torch.bfloat16
        ),
        shift=0,
        adjacent=False,
    )
    torch.accelerator.synchronize()

    jax_swa_in = (
        (jnp.asarray(swa_orig[:swa_bank_rows]), jnp.asarray(swa_orig[swa_bank_rows:]))
        if banked
        else jnp.asarray(swa_orig)
    )
    exp_swa = write_swa_word_pool(
        jax_swa_in,
        jnp.asarray(swa_recs),
        jnp.asarray(swa_vals_np, dtype=jnp.bfloat16),
        page_size=page_size,
        shift=0,
        adjacent=False,
    )
    if banked:
        assert swa_cache.raw_hi is not None and isinstance(exp_swa, tuple)
        np.testing.assert_array_equal(
            swa_cache.raw.cpu().numpy(), np.asarray(exp_swa[0])
        )
        np.testing.assert_array_equal(
            swa_cache.raw_hi.cpu().numpy(), np.asarray(exp_swa[1])
        )
    else:
        np.testing.assert_array_equal(swa_cache.raw.cpu().numpy(), np.asarray(exp_swa))


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("page_size", [32, 64])
def test_tpu_prepare_publish_swa_matches_direct_kernels(
    banked: bool, page_size: int
) -> None:
    _ensure_tpu_ops_initialized()
    device = torch.device("tpu")
    rng = np.random.default_rng(202 + page_size + int(banked))
    bank_rows = 2048
    total_raw = bank_rows * (2 if banked else 1)
    swa_orig = rng.integers(-(1 << 30), 1 << 30, (total_raw, 128), dtype=np.int32)
    pages_per_bank = bank_rows // (2 * page_size)
    # Place request 0 in bank 0 and request 1 in bank 1 when banked.
    table_np = np.array(
        [
            [1, 2, 3, 4],
            [pages_per_bank + 1, pages_per_bank + 2, 5, 6] if banked else [5, 6, 7, 8],
        ],
        dtype=np.int32,
    )
    starts_np = np.array([0, 4, 8], dtype=np.int32)
    positions_np = np.array(
        [0, 1, 2, 3, page_size - 2, page_size - 1, page_size, page_size + 1],
        dtype=np.int32,
    )
    minimum_np = np.array([0, 0], dtype=np.int32)
    vals_f32 = (rng.standard_normal((8, 512)) * 0.2).astype(np.float32)

    cache = _DummyCache(
        raw=torch.from_numpy(swa_orig[:bank_rows].copy()).to(device),
        raw_hi=(
            torch.from_numpy(swa_orig[bank_rows:].copy()).to(device) if banked else None
        ),
        shape=(total_raw // (2 * page_size), page_size),
        page_stride=page_size,
        row_offset=0,
        total_rows=total_raw // 2,
    )
    meta, bounds, recs = csa2_adapter.prepare_publish_swa(
        torch.from_numpy(table_np).to(device),
        torch.from_numpy(starts_np).to(device),
        torch.from_numpy(positions_np).to(device),
        torch.from_numpy(minimum_np).to(device),
        cache,
        torch.from_numpy(vals_f32).to(device=device, dtype=torch.bfloat16),
    )
    torch.accelerator.synchronize()

    exp_meta, exp_bounds, exp_recs = prepare_swa_metadata(
        jnp.asarray(table_np),
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(minimum_np),
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
        non_causal=False,
    )
    jax_swa_in = (
        (jnp.asarray(swa_orig[:bank_rows]), jnp.asarray(swa_orig[bank_rows:]))
        if banked
        else jnp.asarray(swa_orig)
    )
    exp_owner = write_swa_word_pool(
        jax_swa_in,
        exp_recs,
        jnp.asarray(vals_f32, dtype=jnp.bfloat16),
        page_size=page_size,
        adjacent=True,
    )
    np.testing.assert_array_equal(meta.cpu().numpy(), np.asarray(exp_meta))
    np.testing.assert_array_equal(bounds.cpu().numpy(), np.asarray(exp_bounds))
    np.testing.assert_array_equal(recs.cpu().numpy(), np.asarray(exp_recs))
    if banked:
        assert cache.raw_hi is not None and isinstance(exp_owner, tuple)
        np.testing.assert_array_equal(cache.raw.cpu().numpy(), np.asarray(exp_owner[0]))
        np.testing.assert_array_equal(
            cache.raw_hi.cpu().numpy(), np.asarray(exp_owner[1])
        )
    else:
        np.testing.assert_array_equal(cache.raw.cpu().numpy(), np.asarray(exp_owner))


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
def test_tpu_attention_swa_only_gather_reuse_and_pages_none(banked: bool) -> None:
    _ensure_tpu_ops_initialized()
    device = torch.device("tpu")
    rng = np.random.default_rng(303 + int(banked))
    tokens, heads, page_size = 12, 16, 64
    scale = float(512**-0.5)

    # Build main KV cache (single or two banks)
    main_bank0, main_bank1 = 1024, 1024
    main_total = main_bank0 + main_bank1 if banked else main_bank0
    main_latents = jnp.asarray(
        rng.standard_normal((main_total, 512)) * 0.2, dtype=jnp.bfloat16
    )
    main_words_j, main_scales_j = encode_csa2_kv(main_latents)
    main_words_np = np.asarray(main_words_j)
    main_scales_np = np.asarray(main_scales_j)

    main_cache = _DummyCache(
        raw=torch.from_numpy(main_words_np[:main_bank0].copy()).to(device),
        raw_hi=(
            torch.from_numpy(main_words_np[main_bank0:].copy()).to(device)
            if banked
            else None
        ),
        scale=torch.from_numpy(main_scales_np[:main_bank0].copy()).to(device),
        scale_hi=(
            torch.from_numpy(main_scales_np[main_bank0:].copy()).to(device)
            if banked
            else None
        ),
        shape=(main_total // page_size, page_size),
        page_stride=page_size,
        total_rows=main_total,
    )

    # Build SWA word pool (single or two banks) via packed BF16 pairs
    swa_bank_rows = 2048
    swa_total_raw = swa_bank_rows * (2 if banked else 1)
    swa_bf16 = jnp.asarray(
        rng.standard_normal((swa_total_raw // 2, 512)) * 0.2, dtype=jnp.bfloat16
    )
    swa_u16 = jax.lax.bitcast_convert_type(swa_bf16, jnp.uint16).astype(jnp.uint32)
    swa_packed = np.asarray(
        jax.lax.bitcast_convert_type(
            swa_u16[0::2] | (swa_u16[1::2] << 16), jnp.int32
        ).reshape(swa_total_raw, 128)
    )
    swa_cache = _DummyCache(
        raw=torch.from_numpy(swa_packed[:swa_bank_rows].copy()).to(device),
        raw_hi=(
            torch.from_numpy(swa_packed[swa_bank_rows:].copy()).to(device)
            if banked
            else None
        ),
        shape=(swa_total_raw // (2 * page_size), page_size),
        page_stride=page_size,
        total_rows=swa_total_raw // 2,
    )

    starts_np = np.array([0, 6, 12], dtype=np.int32)
    positions_np = np.array(
        [191, 192, 193, 194, 195, 196, 128, 129, 130, 131, 132, 133], np.int32
    )
    minimum_np = np.array([0, 0], dtype=np.int32)
    swa_pages_per_bank = swa_bank_rows // (2 * page_size)
    swa_table_np = np.array(
        [
            [1, 2, 3, 4, 5, 6],
            [swa_pages_per_bank + 1, swa_pages_per_bank + 2, 5, 6, 7, 8]
            if banked
            else [5, 6, 7, 8, 9, 10],
        ],
        dtype=np.int32,
    )
    meta_j, bounds_j, _ = prepare_swa_metadata(
        jnp.asarray(swa_table_np),
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(minimum_np),
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
        non_causal=False,
    )
    meta_nc_j, bounds_nc_j, _ = prepare_swa_metadata(
        jnp.asarray(swa_table_np),
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(minimum_np),
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
        non_causal=True,
    )

    q_f32 = (rng.standard_normal((tokens, heads, 512)) * 0.1).astype(np.float32)
    sink_np = np.linspace(-0.5, 0.5, heads, dtype=np.float32)
    angles = (rng.standard_normal((tokens, 32)) * 0.2).astype(np.float32)
    rope_rows_np = np.concatenate((np.cos(angles), np.sin(angles)), axis=1)

    q_t = torch.from_numpy(q_f32).to(device=device, dtype=torch.bfloat16)
    starts_t = torch.from_numpy(starts_np).to(device)
    positions_t = torch.from_numpy(positions_np).to(device)
    sink_t = torch.from_numpy(sink_np).to(device)
    rope_rows_t = torch.from_numpy(rope_rows_np).to(device)
    meta_t = torch.from_numpy(np.asarray(meta_j).copy()).to(device)
    bounds_t = torch.from_numpy(np.asarray(bounds_j).copy()).to(device)
    meta_nc_t = torch.from_numpy(np.asarray(meta_nc_j).copy()).to(device)
    bounds_nc_t = torch.from_numpy(np.asarray(bounds_nc_j).copy()).to(device)

    jax_swa_pages = swa_word_pages(
        (
            jnp.asarray(swa_packed[:swa_bank_rows]),
            jnp.asarray(swa_packed[swa_bank_rows:]),
        )
        if banked
        else jnp.asarray(swa_packed),
        page_size,
    )
    jax_main_words = (
        (
            jnp.asarray(main_words_np[:main_bank0]),
            jnp.asarray(main_words_np[main_bank0:]),
        )
        if banked
        else jnp.asarray(main_words_np)
    )
    jax_main_scales = (
        (
            jnp.asarray(main_scales_np[:main_bank0]),
            jnp.asarray(main_scales_np[main_bank0:]),
        )
        if banked
        else jnp.asarray(main_scales_np)
    )
    inv_rope_j = csa2_adapter._inverse_rope(jnp.asarray(rope_rows_np))
    bq = csa2_adapter._DECODE_VERIFY_BQ

    # 1. SWA-only path (causal and non_causal=True)
    empty_recs_t = torch.zeros((tokens, 0), dtype=torch.int32, device=device)
    pages_np = np.array(
        [
            [0, 1, 2, 3],
            [main_bank0 // page_size, main_bank0 // page_size + 1, 4, 5]
            if banked
            else [4, 5, 6, 7],
        ],
        dtype=np.int32,
    )
    pages_t = torch.from_numpy(pages_np).to(device)

    out_swa_t = csa2_adapter.attention(
        q_t,
        swa_cache,
        main_cache,
        empty_recs_t,
        pages_t,
        starts_t,
        starts_t,
        positions_t,
        sink_t,
        rope_rows_t,
        meta_t,
        bounds_t,
        ratio=0,
        scale=scale,
        non_causal=False,
    )
    out_swa_nc_t = csa2_adapter.attention(
        q_t,
        swa_cache,
        main_cache,
        empty_recs_t,
        pages_t,
        starts_t,
        starts_t,
        positions_t,
        sink_t,
        rope_rows_t,
        meta_nc_t,
        bounds_nc_t,
        ratio=0,
        scale=scale,
        non_causal=True,
    )
    torch.accelerator.synchronize()
    exp_swa = csa2(
        jnp.asarray(q_f32, dtype=jnp.bfloat16),
        None,
        None,
        jax_swa_pages,
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(sink_np),
        inv_rope_j,
        swa_metadata=meta_j,
        swa_bounds=None,
        scale=scale,
        bq=bq,
    )
    exp_swa_nc = csa2(
        jnp.asarray(q_f32, dtype=jnp.bfloat16),
        None,
        None,
        jax_swa_pages,
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(sink_np),
        inv_rope_j,
        swa_metadata=meta_nc_j,
        swa_bounds=bounds_nc_j,
        scale=scale,
        bq=bq,
    )
    np.testing.assert_allclose(
        out_swa_t.cpu().float().numpy(),
        np.asarray(exp_swa, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        out_swa_nc_t.cpu().float().numpy(),
        np.asarray(exp_swa_nc, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    assert not np.array_equal(
        out_swa_t.cpu().float().numpy(), out_swa_nc_t.cpu().float().numpy()
    )

    # 2. Gather + attend + reuse_gathered_kv() across two layers
    selected_np = rng.integers(0, 4 * page_size, size=(tokens, 512), dtype=np.int32)
    selected_np[:, 300:] = -1
    selected_t = torch.from_numpy(selected_np).to(device)

    with csa2_adapter.reuse_gathered_kv() as stage_cache:
        out_gather_t = csa2_adapter.attention(
            q_t,
            swa_cache,
            main_cache,
            selected_t,
            pages_t,
            starts_t,
            starts_t,
            positions_t,
            sink_t,
            rope_rows_t,
            meta_t,
            bounds_t,
            ratio=2,
            scale=scale,
            non_causal=False,
        )
        assert stage_cache.values is not None and stage_cache.valid_counts is not None
        out_reuse_t = csa2_adapter.attention(
            q_t,
            swa_cache,
            main_cache,
            selected_t,
            pages_t,
            starts_t,
            starts_t,
            positions_t,
            sink_t,
            rope_rows_t,
            meta_t,
            bounds_t,
            ratio=2,
            scale=scale,
            non_causal=False,
        )
    torch.accelerator.synchronize()

    exp_recs, exp_counts = prepare_main_records(
        jnp.asarray(selected_np),
        jnp.asarray(pages_np),
        jnp.asarray(starts_np),
        page_size=page_size,
    )
    exp_gather, exp_words, exp_scales = csa2_pipeline(
        jnp.asarray(q_f32, dtype=jnp.bfloat16),
        jax_main_words,
        jax_main_scales,
        exp_recs,
        jax_swa_pages,
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(sink_np),
        inv_rope_j,
        meta_j,
        None,
        exp_counts,
        chunk_size=csa2_gather_chunk_size(tokens),
        bq=bq,
        scale=scale,
        compress_ratio=2,
    )
    exp_reuse = csa2(
        jnp.asarray(q_f32, dtype=jnp.bfloat16),
        exp_words,
        exp_scales,
        jax_swa_pages,
        jnp.asarray(starts_np),
        jnp.asarray(positions_np),
        jnp.asarray(sink_np),
        inv_rope_j,
        swa_metadata=meta_j,
        swa_bounds=None,
        main_lengths=exp_counts,
        compress_ratio=2,
        scale=scale,
        bq=bq,
    )
    np.testing.assert_allclose(
        out_gather_t.cpu().float().numpy(),
        np.asarray(exp_gather, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        out_reuse_t.cpu().float().numpy(),
        np.asarray(exp_reuse, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    # 3. pages=None path (physical record IDs directly, under torch.compile)
    phys_records_np = np.asarray(exp_recs).copy()
    phys_records_t = torch.from_numpy(phys_records_np).to(device)
    torch.compiler.reset()
    compiled_attn = torch.compile(
        lambda q_in, rec_in: csa2_adapter.attention(
            q_in,
            swa_cache,
            main_cache,
            rec_in,
            None,
            None,
            starts_t,
            positions_t,
            sink_t,
            rope_rows_t,
            meta_t,
            bounds_t,
            ratio=2,
            scale=scale,
            non_causal=False,
        ),
        backend="tpu",
        fullgraph=True,
    )
    out_phys_t = compiled_attn(q_t, phys_records_t)
    torch.accelerator.synchronize()
    np.testing.assert_allclose(
        out_phys_t.cpu().float().numpy(),
        np.asarray(exp_gather, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
