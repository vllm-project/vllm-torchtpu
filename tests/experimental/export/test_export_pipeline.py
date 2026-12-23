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
"""Unit and integration tests for `vllm_torchtpu.experimental.export`."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn as nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import GateLinear

from vllm_torchtpu.experimental.export import (
    api,
    checkpoint,
    cli,
    exporter,
    sampling,
    tpu_lowering,
    universal_adapter,
    validator,
    weight_mapper,
)
from vllm_torchtpu.layers.adapter.gate_linear import BF16X3_WEIGHT_BUFFER, TpuGateLinear


@pytest.fixture(autouse=True)
def _tpu_accelerator_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gives these CPU tests a TPU generation: the export refuses to guess one."""
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")


def _mock_lower_torch_callable_to_mlir(
    fn: Any,
    arg_specs: Sequence[api.ShapeDtypeStruct],
    *,
    donate_argnums: Sequence[int] = (),
    module_name: str | None = None,
) -> str:
    """Test helper: traces `fn` on CPU tensors and emits matching StableHLO MLIR."""
    del module_name
    donated_set = {int(i) for i in donate_argnums}
    cpu_args = [
        torch.zeros(
            [int(d) for d in s.shape],
            dtype=tpu_lowering.torch_dtype(s.dtype),
            device="cpu",
        )
        for s in arg_specs
    ]
    with torch.no_grad():
        raw_out = fn(*[t.clone() for t in cpu_args])
    out_tensors = (
        [raw_out]
        if isinstance(raw_out, torch.Tensor)
        else [t for t in raw_out if isinstance(t, torch.Tensor)]
    )

    def _fmt(shape: Sequence[int], dt: Any) -> str:
        c = validator.canonical_dtype(tpu_lowering.dtype_name(dt))
        dims = "x".join(str(int(d)) for d in shape)
        return f"tensor<{dims}x{c}>" if dims else f"tensor<{c}>"

    arg_strs: list[str] = []
    for i, s in enumerate(arg_specs):
        attr = " {jax.buffer_donor = true}" if i in donated_set else ""
        arg_strs.append(f"%arg{i}: {_fmt(s.shape, s.dtype)}{attr}")
    out_strs = [_fmt(tuple(int(d) for d in t.shape), t.dtype) for t in out_tensors]
    ret_sig = f"({', '.join(out_strs)})" if len(out_strs) != 1 else out_strs[0]
    # Read every argument, as a traced graph reads every input it uses.
    body_lines: list[str] = [
        f'    %r{i} = "stablehlo.optimization_barrier"(%arg{i}) : ({t}) -> {t}'
        for i, t in enumerate(_fmt(s.shape, s.dtype) for s in arg_specs)
    ]
    ret_vals: list[str] = []
    for i, t_str in enumerate(out_strs):
        body_lines.append(f"    %c{i} = stablehlo.constant dense<0> : {t_str}")
        ret_vals.append(f"%c{i}")
    ret_stmt = (
        f"    return {', '.join(ret_vals)} : {', '.join(out_strs)}"
        if out_strs
        else "    return"
    )
    return "\n".join(
        [
            "module {",
            f"  func.func public @main({', '.join(arg_strs)}) -> {ret_sig} {{",
            *body_lines,
            ret_stmt,
            "  }",
            "}",
            "",
        ]
    )


class _TinyPyTorchBackbone(nn.Module):
    def __init__(
        self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 2
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[torch.Tensor] | None = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        del positions, kv_caches, attn_metadata
        x = self.embed_tokens(
            input_ids.clamp(min=0, max=self.embed_tokens.num_embeddings - 1)
        )
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class _TinyPyTorchCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 2,
        mrope_section: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.model = _TinyPyTorchBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if mrope_section is not None:
            from tests.test_rope_patch import _SyntheticRotaryEmbedding

            self.rotary_emb = _SyntheticRotaryEmbedding(
                head_size=32,
                rotary_dim=32,
                mrope_section=mrope_section,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[torch.Tensor] | None = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        # As a vLLM *ForCausalLM, whose forward the export calls, runs its decoder.
        return self.model(input_ids, positions, kv_caches, attn_metadata)


class _TinyTorchExportableLLM(api.ExportableTextOnlyLLM):
    """Minimal PyTorch-backed ExportableTextOnlyLLM for protocol testing."""

    def __init__(self, cfg: api.TextOnlyLLMExportConfig) -> None:
        self._cfg = cfg

    @property
    def pallas_interpret(self) -> bool:
        return False

    @property
    def export_config(self) -> api.TextOnlyLLMExportConfig:
        return self._cfg

    def abstract_params(self) -> Mapping[str, api.ShapeDtypeStruct]:
        cfg = self._cfg
        return {
            "model.embed_tokens.weight": api.ShapeDtypeStruct(
                (cfg.vocab_size, cfg.hidden_size), cfg.dtype
            ),
            "model.layers.0.self_attn.qkv_proj.weight": api.ShapeDtypeStruct(
                (cfg.hidden_size, cfg.hidden_size), cfg.dtype
            ),
            "lm_head.weight": api.ShapeDtypeStruct(
                (cfg.hidden_size, cfg.vocab_size), cfg.dtype
            ),
        }

    def forward(
        self,
        weights: Mapping[str, torch.Tensor],
        kv_caches: Sequence[torch.Tensor],
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        req_dist: torch.Tensor,
    ) -> tuple[Sequence[torch.Tensor], torch.Tensor]:
        del positions, kv_lens, block_tables, query_start_loc, req_dist
        emb = weights["model.embed_tokens.weight"]
        proj = weights["model.layers.0.self_attn.qkv_proj.weight"]
        hidden = torch.matmul(emb[input_ids.to(torch.int64)], proj)
        return list(kv_caches), hidden

    def compute_logits(
        self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor
    ) -> torch.Tensor:
        return torch.matmul(hidden_states, lm_head_weight)

    def sample_tokens(
        self,
        logits: torch.Tensor,
        *,
        temperature: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        min_p: torch.Tensor | None = None,
        uniform: torch.Tensor | None = None,
        repetition_penalty: torch.Tensor | None = None,
        presence_penalty: torch.Tensor | None = None,
        frequency_penalty: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        output_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return sampling.dispatch_sample_tokens(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            uniform=uniform,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            history=history,
            output_start=output_start,
        )


def test_exportable_protocol_completeness() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8, 16),
        req_buckets=(4, 8),
        emit_byte_tokenizer=True,
    )
    model = _TinyTorchExportableLLM(cfg)
    assert isinstance(model, api.ExportableModel)
    assert isinstance(model, api.ExportableTextOnlyLLM)

    logits = torch.tensor(
        [[0.1, 2.5, -1.0, 0.4], [3.0, 0.2, 0.1, -0.5]], dtype=torch.float32
    )
    greedy = model.sample_tokens(logits)
    assert greedy.shape == (2, 1)
    assert greedy.dtype == torch.int64
    assert greedy[:, 0].tolist() == [1, 0]

    temp = torch.tensor([1.0, 1.0], dtype=torch.float32)
    top_k = torch.tensor([1, 1], dtype=torch.int32)
    top_p = torch.tensor([1.0, 1.0], dtype=torch.float32)
    min_p = torch.tensor([0.0, 0.0], dtype=torch.float32)
    unif = torch.tensor([0.5, 0.5], dtype=torch.float32)
    stoch = model.sample_tokens(
        logits,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        uniform=unif,
    )
    assert stoch[:, 0].tolist() == [1, 0]

    pen = model.sample_tokens(
        logits,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        uniform=unif,
        repetition_penalty=torch.tensor([1.0, 1.0], dtype=torch.float32),
        presence_penalty=torch.tensor([10.0, 0.0], dtype=torch.float32),
        frequency_penalty=torch.tensor([0.0, 0.0], dtype=torch.float32),
        history=torch.tensor([[1, -1, -1, -1], [0, -1, -1, -1]], dtype=torch.int32),
        output_start=torch.tensor([0, 0], dtype=torch.int32),
    )
    assert pen.shape == (2, 1)
    assert int(pen[0, 0].item()) == 3


def test_end_to_end_export_writes_no_weights(tmp_path) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8, 16),
        req_buckets=(4, 8),
        emit_byte_tokenizer=True,
    )
    model = _TinyTorchExportableLLM(cfg)

    out_dir = str(tmp_path / "exported_torch")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(model, out_dir)
    validator.validate_exported_model_dir(out_dir)

    assert os.path.isfile(os.path.join(out_dir, "metadata.json"))
    assert not os.path.exists(os.path.join(out_dir, "config.json"))
    assert os.path.isfile(os.path.join(out_dir, "tokenizer.json"))
    assert os.path.isfile(os.path.join(out_dir, "subgraphs", "abstract_params.mlir"))
    assert os.path.isfile(os.path.join(out_dir, "subgraphs", "forward_bucket8.mlir"))
    assert os.path.isfile(os.path.join(out_dir, "subgraphs", "forward_bucket16.mlir"))
    assert os.path.isfile(
        os.path.join(out_dir, "subgraphs", "compute_logits_req4.mlir")
    )
    assert os.path.isfile(os.path.join(out_dir, "subgraphs", "sample_tokens_req4.mlir"))
    assert os.path.isfile(
        os.path.join(out_dir, "subgraphs", "sample_tokens_temperature_req4.mlir")
    )
    assert os.path.isfile(
        os.path.join(out_dir, "subgraphs", "sample_tokens_stochastic_req4.mlir")
    )
    assert os.path.isfile(
        os.path.join(out_dir, "subgraphs", "sample_tokens_penalized_req4.mlir")
    )
    # Weights ship only as the checkpoint of `--export-mode checkpoint|all`.
    assert not os.path.exists(os.path.join(out_dir, "serving_checkpoint"))


class _TinyRecurrentExportableLLM(_TinyTorchExportableLLM):
    """A tiny hybrid model: one paged attention layer and one recurrent layer."""

    def abstract_states(self) -> Sequence[api.ShapeDtypeStruct]:
        cfg = self._cfg
        return [
            api.ShapeDtypeStruct(
                (cfg.num_blocks, cfg.block_size, 2 * cfg.num_kv_heads, cfg.head_dim),
                cfg.dtype,
            ),
            api.ShapeDtypeStruct(
                (cfg.num_state_slots, 3, 1, 8),
                "f32",
                sharding=[None, None, None, "model"],
            ),
            api.ShapeDtypeStruct(
                (cfg.num_state_slots, 2, 4, 4),
                "f32",
                sharding=[None, "model", None, None],
            ),
        ]

    def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
        return [("mamba_state_indices", (self._cfg.max_num_seqs,))]

    def forward(  # type: ignore[override]
        self,
        weights: Mapping[str, torch.Tensor],
        kv_caches: Sequence[torch.Tensor],
        *,
        mamba_state_indices: torch.Tensor,
        **controls: torch.Tensor,
    ) -> tuple[Sequence[torch.Tensor], torch.Tensor]:
        kvs, hidden = super().forward(weights, kv_caches, **controls)
        kv, conv, recurrent = kvs
        rows = mamba_state_indices.to(torch.int64)
        return [kv, conv.index_fill(0, rows, 1.0), recurrent], hidden


def test_end_to_end_export_of_a_recurrent_model(tmp_path: Path) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-hybrid",
        vocab_size=32,
        hidden_size=16,
        num_layers=2,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        req_buckets=(4, 8),
        emit_byte_tokenizer=True,
    )
    out_dir = str(tmp_path / "exported_hybrid")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyRecurrentExportableLLM(cfg), out_dir)
    validator.validate_exported_model_dir(out_dir)

    meta = json.loads(Path(out_dir, "metadata.json").read_text())
    forward = meta["functions"]["forward"]["8"]
    states = [t for t in forward["inputs"] if t["argument_type"] == "state"]
    assert [(t["shape"], t["dtype"], t["sharding"]) for t in states] == [
        ([16, 8, 4, 8], "bf16", [None, None, None, None]),
        ([9, 3, 1, 8], "f32", [None, None, None, "model"]),
        ([9, 2, 4, 4], "f32", [None, "model", None, None]),
    ]
    # Recurrent state pools hold one slot per sequence plus null slot 0.
    assert meta["serving_config"]["num_state_slots"] == 9
    # The recurrent control input follows the state, which keeps its indices.
    last = forward["inputs"][-1]
    assert last["name"] == "mamba_state_indices"
    assert last["argument_type"] == "user_io" and last["shape"] == [8]
    assert last["arg_index"] == states[-1]["arg_index"] + 1
    outputs = forward["outputs"]
    assert [t["argument_type"] for t in outputs] == ["state"] * 3 + ["intermediate"]
    assert outputs[-1]["name"] == "hidden_states" and outputs[-1]["arg_index"] == 3
    mlir = Path(out_dir, forward["file_path"]).read_text()
    assert f"%arg{last['arg_index']}: tensor<8xi32>" in mlir


def test_lm_head_name_finds_a_nested_language_model_head() -> None:
    params = {
        "visual.blocks.0.attn.qkv.weight": None,
        "language_model.model.embed_tokens.weight": None,
        "language_model.lm_head.weight": None,
    }
    assert exporter._lm_head_name(params) == "language_model.lm_head.weight"
    del params["language_model.lm_head.weight"]
    assert exporter._lm_head_name(params) == "language_model.model.embed_tokens.weight"


@pytest.mark.parametrize(
    ("names", "alias"),
    [
        # A tied head is named after the embedding, nested or not.
        (
            ["model.embed_tokens.weight"],
            ("lm_head.weight", "model.embed_tokens.weight"),
        ),
        (
            [
                "language_model.model.embed_tokens.weight",
                "visual.patch_embed.proj.weight",
                "mtp.embed_tokens.weight",
            ],
            (
                "language_model.lm_head.weight",
                "language_model.model.embed_tokens.weight",
            ),
        ),
        # An untied head has its own weight.
        (["model.embed_tokens.weight", "lm_head.weight"], None),
        (
            [
                "language_model.model.embed_tokens.weight",
                "language_model.lm_head.weight",
            ],
            None,
        ),
    ],
)
def test_tied_lm_head_alias(names: list[str], alias: tuple[str, str] | None) -> None:
    assert weight_mapper.tied_lm_head_alias(names) == alias


def test_a_nested_tied_lm_head_keeps_the_embedding_a_forward_weight() -> None:
    # Qwen3.5-0.8B: a multimodal model whose language model ties lm_head to the
    # embedding.
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    embed = nn.Embedding(32, 8)
    model.language_model.model.embed_tokens = embed
    tensors = checkpoint.local_tensors(model)
    assert tensors["language_model.lm_head.weight"] is embed.weight
    # compute_logits projects with the alias, so forward keeps the embedding.
    assert exporter._lm_head_name(tensors) == "language_model.lm_head.weight"


class _FakeRecurrentLayer:
    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (3, 1, 64), (4, 16, 16)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return torch.float32, torch.bfloat16


@pytest.mark.parametrize("tp_size", [1, 2])
def test_recurrent_state_specs_split_conv_channels_and_value_heads(
    tp_size: int,
) -> None:
    with mock.patch(
        "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
        return_value=False,
    ):
        conv, recurrent = universal_adapter._recurrent_state_specs(
            _FakeRecurrentLayer(), num_slots=32, tp_size=tp_size
        )
    split = "model" if tp_size > 1 else None
    assert (conv.shape, conv.dtype, conv.sharding) == (
        (32, 3, 1, 64),
        "f32",
        [None, None, None, split],
    )
    assert (recurrent.shape, recurrent.dtype, recurrent.sharding) == (
        (32, 4, 16, 16),
        "bf16",
        [None, split, None, None],
    )


def test_metadata_has_one_serving_config_with_what_the_runtime_reads(tmp_path) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        req_buckets=(4, 8),
        emit_byte_tokenizer=True,
    )
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyTorchExportableLLM(cfg), out_dir)
    meta = json.loads(Path(out_dir, "metadata.json").read_text())
    assert "config" not in meta
    serving = meta["serving_config"]
    assert set(serving) == {
        "vocab_size",
        "eos_token_id",
        "max_num_seqs",
        "max_num_pages",
        "max_cu_seqs",
        "block_size",
        "num_blocks",
        "max_model_len",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "attention_decode_query_size",
        "tokenizer_config",
        "checkpoint_config",
    }
    assert (serving["vocab_size"], serving["num_blocks"]) == (32, 16)
    # A model without Pallas attention layers decodes one token per request.
    assert serving["attention_decode_query_size"] == 1
    # The checkpoint format every export writes (Zarr v2 arrays in an OCDBT database).
    assert serving["checkpoint_config"] == {"format": "zarr2_ocdbt"}


def test_metadata_declares_the_speculative_config_it_was_exported_with(
    tmp_path,
) -> None:
    speculative = {
        "method": "ngram",
        "num_speculative_tokens": 4,
        "prompt_lookup_max": 3,
        "prompt_lookup_min": 3,
    }
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        # 8 requests verifying 4 drafts each: 40 LM-head rows.
        req_buckets=(8, 40),
        emit_byte_tokenizer=True,
        speculative_config=speculative,
    )
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyTorchExportableLLM(cfg), out_dir)
    meta = json.loads(Path(out_dir, "metadata.json").read_text())
    assert meta["serving_config"]["speculative_config"] == speculative


@pytest.mark.parametrize(
    ("additional", "expected"),
    [
        (
            {"gaad": True, "hybrid_prefix_snapshots": 256},
            {"gaad": True, "hybrid_prefix_snapshots": 256},
        ),
        ({}, None),
        (None, None),
    ],
)
def test_metadata_additional_config(
    tmp_path,
    additional: dict[str, Any] | None,
    expected: dict[str, Any] | None,
) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        req_buckets=(8,),
        emit_byte_tokenizer=True,
        additional_config=additional,
    )
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyTorchExportableLLM(cfg), out_dir)
    meta = json.loads(Path(out_dir, "metadata.json").read_text())
    if expected is None:
        assert "additional_config" not in meta["serving_config"]
    else:
        assert meta["serving_config"]["additional_config"] == expected


def test_export_config_rejects_non_json_additional_config() -> None:
    with pytest.raises(TypeError, match="JSON-serializable"):
        api.TextOnlyLLMExportConfig(
            model_name="tiny-torch",
            additional_config={"bad": object()},
        )


class _TinyVerifyingExportableLLM(_TinyTorchExportableLLM):
    """The tiny model whose attention decodes 4-token verify windows."""

    def attention_decode_query_size(self) -> int:
        return 4


def test_metadata_records_the_attention_decode_width(tmp_path) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        req_buckets=(8, 32),
        emit_byte_tokenizer=True,
    )
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyVerifyingExportableLLM(cfg), out_dir)
    meta = json.loads(Path(out_dir, "metadata.json").read_text())
    assert meta["serving_config"]["attention_decode_query_size"] == 4


def _pallas_attention_layer(decode_query_size: int) -> Any:
    from vllm.model_executor.layers.attention import Attention

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

    impl = object.__new__(PallasAttentionBackendImpl)
    impl.decode_query_size = decode_query_size
    layer = object.__new__(Attention)
    layer.impl = impl
    return layer


@pytest.mark.parametrize(
    ("widths", "want"),
    [
        # Target and sharded draft layers decoding K + 1 = 4 tokens.
        ((4, 4), 4),
        # A tp=1 draft layer on the 1-wide local kernel.
        ((4, 4, 1), 1),
        # No Pallas attention layers.
        ((), 1),
    ],
)
def test_attention_decode_width_is_the_narrowest_pallas_decode_stage(
    widths: tuple[int, ...], want: int
) -> None:
    layers = {
        f"layers.{i}.self_attn.attn": _pallas_attention_layer(w)
        for i, w in enumerate(widths)
    }
    # A layer of another backend does not narrow the decode stage.
    other = _pallas_attention_layer(1)
    other.impl = SimpleNamespace(decode_query_size=1)
    layers["layers.9.self_attn.attn"] = other
    cfg = api.TextOnlyLLMExportConfig(model_name="tiny", num_layers=1)
    adapter = _adapter_without_model(cfg)
    adapter._vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers)
    )
    assert adapter.attention_decode_query_size() == want


def _export_metadata(tmp_path: Path) -> dict[str, Any]:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        req_buckets=(4, 8),
        emit_byte_tokenizer=True,
    )
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyTorchExportableLLM(cfg), out_dir)
    # Strict JSON: Python would otherwise accept NaN and Infinity.
    return json.loads(
        Path(out_dir, "metadata.json").read_text(),
        parse_constant=lambda name: pytest.fail(f"{name} is not JSON"),
    )


def test_metadata_declares_the_xla_flags_in_libtpu_init_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_use_dynamic_smem_negotiation=true"
        " --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=67108864"
        " --xla_tpu_scoped_vmem_limit_kib=0.5 --xla_tpu_mode=fast"
        " --xla_tpu_enable_foo --tpu_megacore=false --xla_jf_bar=false"
        " --xla_tpu_limit=inf",
    )
    overrides = _export_metadata(tmp_path)["compile_options"]["env_option_overrides"]
    # Typed JSON values; a bare flag is true; non-XLA libtpu flags are dropped.
    assert overrides == {
        "xla_tpu_use_dynamic_smem_negotiation": True,
        "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": 67108864,
        "xla_tpu_scoped_vmem_limit_kib": 0.5,
        "xla_tpu_mode": "fast",
        "xla_tpu_enable_foo": True,
        "xla_jf_bar": False,
        # JSON has no infinity or NaN; the runtime would fail to parse them.
        "xla_tpu_limit": "inf",
    }


def test_metadata_has_no_xla_flags_without_libtpu_init_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    assert "env_option_overrides" not in _export_metadata(tmp_path)["compile_options"]


def test_parse_args_takes_the_vllm_serve_command_line(capsys) -> None:
    # What a `vllm serve` benchmark config passes, model tag included: engine
    # arguments shape the artifact, frontend options are reported and ignored.
    parser = cli.build_arg_parser()
    if "model_tag" not in {a.dest for a in parser._actions}:
        pytest.skip(
            "vLLM cannot build its serve parser here (its platform's device is "
            "unavailable); run with VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS="
        )
    args = cli.parse_args(
        [
            "Qwen/Qwen3-0.6B",
            "--output-dir",
            "/tmp/out",
            "--max-model-len",
            "1024",
            "--block-size",
            "32",
            "--max-verify-tokens",
            "8",
            "--debug-taps",
            "model.layers.0",
            "--port",
            "8001",
            "--default-chat-template-kwargs",
            '{"enable_thinking": false}',
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
        ]
    )
    assert args.model == "Qwen/Qwen3-0.6B"
    assert (args.max_model_len, args.block_size, args.max_verify_tokens) == (
        1024,
        32,
        8,
    )
    ignored = capsys.readouterr().err
    for flag in [
        "--port",
        "--default-chat-template-kwargs",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
    ]:
        assert flag in ignored, ignored
    for flag in [
        "--max-model-len",
        "--block-size",
        "--output-dir",
        "--max-verify-tokens",
        "--debug-taps",
    ]:
        assert flag not in ignored, ignored


def test_export_options_are_never_reported_as_ignored_frontend_args() -> None:
    parser = cli.build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            "Qwen/Qwen3-0.6B",
            "--output-dir",
            "/tmp/out",
            "--target-tpu",
            "7x",
            "--token-buckets",
            "16,32",
            "--req-buckets",
            "8,16",
            "--num-blocks",
            "64",
            "--max-verify-tokens",
            "8",
            "--debug-taps",
            "model.layers.0",
            "--export-mode",
            "model",
        ]
    )
    assert cli.ignored_frontend_args(parser, args) == []


def test_artifact_model_name_records_the_model_id_not_its_location(
    tmp_path, capsys
) -> None:
    snapshot = tmp_path / "hub" / "models--Qwen--Qwen3-0.6B" / "snapshots" / "main"
    snapshot.mkdir(parents=True)
    local = tmp_path / "Qwen3.5-0.8B"
    local.mkdir()

    assert cli.artifact_model_name("Qwen/Qwen3-0.6B") == "Qwen/Qwen3-0.6B"
    assert cli.artifact_model_name(str(snapshot)) == "Qwen/Qwen3-0.6B"
    assert cli.artifact_model_name(str(snapshot) + "/") == "Qwen/Qwen3-0.6B"
    assert capsys.readouterr().err == ""
    assert cli.artifact_model_name(str(local)) == "Qwen3.5-0.8B"
    assert "--served-model-name" in capsys.readouterr().err
    assert cli.artifact_model_name("gs://bucket/ckpt/hf/Kimi-K3") == "Kimi-K3"
    assert cli.artifact_model_name(str(local), ["Qwen/Qwen3.5-0.8B"]) == (
        "Qwen/Qwen3.5-0.8B"
    )
    assert cli.artifact_model_name(str(snapshot), "my-model") == "my-model"
    assert cli.artifact_model_name(None) is None


def test_export_speculative_config_keeps_vllm_field_names() -> None:
    assert cli.export_speculative_config(None) is None
    assert cli.export_speculative_config(
        '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 3}'
    ) == {
        "method": "ngram",
        "num_speculative_tokens": 4,
        "prompt_lookup_max": 3,
        "prompt_lookup_min": 3,
    }
    assert cli.export_speculative_config(
        {"method": "mtp", "num_speculative_tokens": 2}
    ) == {"method": "mtp", "num_speculative_tokens": 2}


@pytest.mark.parametrize(
    "raw, error",
    [
        ({"method": "medusa", "num_speculative_tokens": 1}, "not supported"),
        ({"method": "eagle3", "num_speculative_tokens": 1}, "needs the draft model"),
        ({"method": "mtp", "num_speculative_tokens": 0}, "num_speculative_tokens"),
        (
            {"method": "mtp", "num_speculative_tokens": 1, "prompt_lookup_max": 3},
            "fields",
        ),
        ({"method": "ngram", "prompt_lookup_max": 3}, "num_speculative_tokens"),
        ({"method": "ngram", "num_speculative_tokens": 2}, "prompt_lookup_max"),
        (
            {"method": "ngram", "num_speculative_tokens": 0, "prompt_lookup_max": 3},
            "num_speculative_tokens",
        ),
        (
            {
                "method": "ngram",
                "num_speculative_tokens": 2,
                "prompt_lookup_max": 3,
                "model": "x",
            },
            "fields",
        ),
    ],
)
def test_export_speculative_config_rejects_what_the_runtime_cannot_run(
    raw: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        cli.export_speculative_config(raw)


def test_compute_logits_output_is_the_samplers_intermediate_input(tmp_path) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8,),
        req_buckets=(4, 8),
        emit_byte_tokenizer=True,
    )
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(_TinyTorchExportableLLM(cfg), out_dir)
    functions = json.loads(Path(out_dir, "metadata.json").read_text())["functions"]
    samplers = [
        "sample_tokens",
        "sample_tokens_temperature",
        "sample_tokens_stochastic",
        "sample_tokens_penalized",
    ]
    for req, spec in functions["compute_logits"].items():
        (logits,) = spec["outputs"]
        assert (logits["name"], logits["argument_type"]) == ("logits", "intermediate")
        for fn in samplers:
            inputs = {t["name"]: t for t in functions[fn][req]["inputs"]}
            assert inputs["logits"]["argument_type"] == "intermediate", (fn, req)
            assert inputs["logits"]["shape"] == logits["shape"], (fn, req)


@pytest.fixture
def single_rank_tp_group() -> Any:
    """A one-rank tensor-parallel group: gathering over it returns the input.

    This is what vLLM's all-gather does at world size 1, without needing a TPU
    process group on the CPU test host.
    """
    with mock.patch(
        "vllm.distributed.tensor_model_parallel_all_gather",
        lambda x, dim=-1: x,
    ):
        yield


@pytest.mark.usefixtures("single_rank_tp_group")
def test_universal_adapter_1d_and_2d_mrope_export_and_cli(tmp_path) -> None:
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (hf_dir / "tokenizer_config.json").write_text(json.dumps({}))
    with open(hf_dir / "config.json", "w") as f:
        json.dump(
            {
                "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                "vocab_size": 64,
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
            },
            f,
        )
    pt_model = _TinyPyTorchCausalLM(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        mrope_section=[4, 6, 6],
    ).to(torch.bfloat16)
    vllm_cfg = _mock_vllm_config(
        str(hf_dir),
        max_model_len=128,
        block_size=8,
        num_gpu_blocks=16,
        compile_sizes=[8, 16],
    )
    vllm_cfg.model_config.hf_config = SimpleNamespace(
        num_attention_heads=2,
        eos_token_id=[2, 0],
        architectures=["Qwen2_5_VLForConditionalGeneration"],
    )
    vllm_cfg.parallel_config.use_sequence_parallel_moe = False
    vllm_cfg.parallel_config.is_moe_model = False
    vllm_cfg.compilation_config.fast_moe_cold_start = False

    out_dir = str(tmp_path / "exported_mrope")
    args = cli.parse_args(
        [
            "--model",
            str(hf_dir),
            "--output-dir",
            out_dir,
            "--target-tpu",
            "v6e",
            "--token-buckets",
            "8,16",
            "--req-buckets",
            "4,8",
            "--export-mode",
            "model",
        ]
    )
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exported_cfg = cli.run_export_from_args(
            args, vllm_config=vllm_cfg, model=pt_model
        )
    assert exported_cfg.uses_mrope is True
    assert "cos_sin_cache" not in pt_model.rotary_emb._buffers

    with open(os.path.join(out_dir, "metadata.json")) as f:
        meta = json.load(f)
    fwd8_inputs = meta["functions"]["forward"]["8"]["inputs"]
    pos_entry = next(inp for inp in fwd8_inputs if inp["name"] == "positions")
    assert pos_entry["shape"] == [3, 8]

    assert meta["mlir_shapes"] == "shard_local"
    assert meta["mesh"] == {"mesh_shape": [1, 1], "axis_names": ["data", "model"]}
    assert not os.path.exists(os.path.join(out_dir, "serving_checkpoint"))


def _mock_vllm_config(
    model: str,
    *,
    max_model_len: int = 2048,
    max_num_seqs: int = 8,
    block_size: int = 16,
    num_gpu_blocks: int | None = None,
    compile_sizes: list[int] | None = None,
    static_forward_context: dict[str, Any] | None = None,
    speculative_config: Any = None,
    additional_config: dict[str, Any] | None = None,
    **model_config_fields: Any,
) -> Any:
    """A `VllmConfig` stand-in with every field the export reads."""
    hf_config = SimpleNamespace(num_attention_heads=2, eos_token_id=2)
    model_config = SimpleNamespace(
        model=model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        hf_config=hf_config,
        hf_text_config=hf_config,
        get_vocab_size=lambda: 64,
        get_hidden_size=lambda: 32,
        get_total_num_hidden_layers=lambda: 2,
        get_total_num_kv_heads=lambda: 2,
        get_head_size=lambda: 16,
        uses_mrope=False,
        try_get_generation_config=dict,
    )
    vars(model_config).update(model_config_fields)
    return SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            resolved_gpu_memory_utilization=0.9,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            compile_sizes=compile_sizes,
            static_forward_context=static_forward_context or {},
        ),
        speculative_config=speculative_config,
        additional_config={} if additional_config is None else additional_config,
    )


def test_build_export_config_requires_every_vllm_config_field(
    tmp_path: Path,
) -> None:
    build = universal_adapter.build_export_config_from_vllm
    cfg = build(_mock_vllm_config(str(tmp_path)))
    assert (cfg.vocab_size, cfg.hidden_size, cfg.num_layers) == (64, 32, 2)
    assert (cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim) == (2, 2, 16)
    assert (cfg.max_num_seqs, cfg.max_model_len, cfg.eos_token_id) == (8, 2048, 2)
    # A field vLLM renames or drops fails the export instead of taking a default.
    for section, field in (
        ("model_config", "max_model_len"),
        ("model_config", "get_vocab_size"),
        ("cache_config", "block_size"),
        ("scheduler_config", "max_num_seqs"),
        ("parallel_config", "decode_context_parallel_size"),
        ("compilation_config", "compile_sizes"),
    ):
        vllm_config = _mock_vllm_config(str(tmp_path))
        delattr(getattr(vllm_config, section), field)
        with pytest.raises(AttributeError, match=field):
            build(vllm_config)
    vllm_config = _mock_vllm_config(str(tmp_path))
    delattr(vllm_config, "additional_config")
    with pytest.raises(AttributeError, match="additional_config"):
        build(vllm_config)


@pytest.mark.parametrize(
    ("additional", "expected"),
    [
        (
            {"gaad": True, "hybrid_prefix_snapshots": 256},
            {"gaad": True, "hybrid_prefix_snapshots": 256},
        ),
        ({}, None),
    ],
)
def test_build_export_config_copies_additional_config(
    tmp_path: Path,
    additional: dict[str, Any],
    expected: dict[str, Any] | None,
) -> None:
    cfg = universal_adapter.build_export_config_from_vllm(
        _mock_vllm_config(str(tmp_path), additional_config=additional)
    )
    assert cfg.additional_config == expected


def test_build_export_config_sizes_an_unprofiled_kv_pool(tmp_path: Path) -> None:
    build = universal_adapter.build_export_config_from_vllm
    assert build(_mock_vllm_config(str(tmp_path))).num_blocks == 512
    assert build(_mock_vllm_config(str(tmp_path), num_gpu_blocks=40)).num_blocks == 40
    vllm_config = _mock_vllm_config(str(tmp_path))
    vllm_config.cache_config.num_gpu_blocks_override = 24
    assert build(vllm_config).num_blocks == 24


def test_build_export_config_reads_eos_from_the_generation_config(
    tmp_path: Path,
) -> None:
    build = universal_adapter.build_export_config_from_vllm
    for no_eos in (
        SimpleNamespace(num_attention_heads=2, eos_token_id=None),
        # PretrainedConfig subclasses such as Qwen3_5MoeConfig omit the attribute.
        SimpleNamespace(num_attention_heads=2),
    ):
        vllm_config = _mock_vllm_config(
            str(tmp_path),
            hf_config=no_eos,
            hf_text_config=no_eos,
            try_get_generation_config=lambda: {"eos_token_id": [200020, 200021]},
        )
        assert build(vllm_config).eos_token_id == 200020
        vllm_config.model_config.try_get_generation_config = dict
        with pytest.raises(ValueError, match="declares eos_token_id"):
            build(vllm_config)


def test_build_export_config_raises_block_size_to_fit_smem(tmp_path: Path) -> None:
    def cfg(max_num_seqs: int, max_model_len: int, block_size: int = 16) -> Any:
        return _mock_vllm_config(
            str(tmp_path),
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            block_size=block_size,
        )

    build = universal_adapter.build_export_config_from_vllm
    # 128 seqs x 40960 tokens at page 16 is a 1.25 MiB block table.
    assert build(cfg(128, 40960)).block_size == 64
    assert build(cfg(256, 40960)).block_size == 128
    assert build(cfg(8, 128, block_size=8)).block_size == 8
    big = build(cfg(128, 40960))
    assert big.max_num_pages * 4 <= 1024 * 1024 // 2


def test_build_export_config_reads_model_shape_from_vllm_model_config(
    tmp_path: Path,
) -> None:
    # Gemma 4 declares KV heads and head_dim per layer (sliding vs full
    # attention): transformers raises when they are read as one global value.
    # vLLM's ModelConfig resolves them, so the export reads its accessors.
    class AmbiguousPerLayerAttributeError(Exception):
        """Like transformers' error: not an AttributeError, so not defaulted."""

    class PerLayerHfConfig:
        num_attention_heads = 32
        eos_token_id = 1

        def __getattr__(self, name: str) -> Any:
            if name in ("num_key_value_heads", "head_dim"):
                raise AmbiguousPerLayerAttributeError(f"{name!r} is per layer")
            raise AttributeError(name)

    cfg = universal_adapter.build_export_config_from_vllm(
        _mock_vllm_config(
            str(tmp_path),
            hf_config=PerLayerHfConfig(),
            hf_text_config=PerLayerHfConfig(),
            get_total_num_kv_heads=lambda: 4,
            get_head_size=lambda: 512,
            get_total_num_hidden_layers=lambda: 60,
            get_vocab_size=lambda: 262144,
            get_hidden_size=lambda: 5376,
        )
    )

    assert (cfg.num_layers, cfg.num_q_heads) == (60, 32)
    assert (cfg.num_kv_heads, cfg.head_dim) == (4, 512)


def test_build_export_config_pages_kv_at_the_attention_kernels_block_size(
    tmp_path: Path,
) -> None:
    from vllm.model_executor.layers.attention import Attention

    class RpaBackend:
        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int]:
            return [128, 256]

        @staticmethod
        def get_name() -> str:
            return "RPA"

    attn = object.__new__(Attention)
    attn.attn_backend = RpaBackend

    def cfg(block_size: int) -> Any:
        return _mock_vllm_config(
            str(tmp_path),
            max_num_seqs=64,
            block_size=block_size,
            num_gpu_blocks=100,
            static_forward_context={"layers.3.self_attn.attn": attn},
        )

    build = universal_adapter.build_export_config_from_vllm
    # A unified block pool sizes a hybrid model's blocks to hold a recurrent
    # state; the runner splits each into kernel pages, the largest that divides.
    paged = build(cfg(1152))
    assert (paged.block_size, paged.num_blocks) == (128, 900)
    paged = build(cfg(1280))
    assert (paged.block_size, paged.num_blocks) == (256, 500)
    assert build(cfg(256)).block_size == 256
    with pytest.raises(ValueError, match="No common block size"):
        build(cfg(1000))


def test_build_export_config_req_buckets_cover_speculative_verify_rows(
    tmp_path: Path,
) -> None:
    def cfg(max_num_seqs: int, num_speculative_tokens: int | None) -> Any:
        spec = (
            None
            if num_speculative_tokens is None
            else SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
        )
        return _mock_vllm_config(
            str(tmp_path),
            max_model_len=128,
            max_num_seqs=max_num_seqs,
            speculative_config=spec,
        )

    build = universal_adapter.build_export_config_from_vllm
    tokens = (16, 256)
    # 8 requests verifying 2 drafts each run the LM head on 24 rows.
    assert build(cfg(8, 2), token_buckets=tokens).req_buckets == (8, 16, 24)
    assert build(cfg(8, None), token_buckets=tokens).req_buckets == (8,)
    # A step's LM-head rows are some of its tokens, so they stop at the largest
    # token bucket: 64 requests x 5 rows would be 320.
    assert build(cfg(64, 4), token_buckets=tokens).req_buckets == (
        8,
        16,
        32,
        64,
        128,
        256,
    )


def test_a_gate_weight_split_is_laid_out_as_a_replicated_weight(
    tensor_parallel_group,
) -> None:
    """A loaded TpuGateLinear's split, too large for a constant, is laid out as a
    replicated weight in a tensor-parallel export."""
    # The gate is built at one rank; the export lays it out over two.
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        gate = GateLinear(
            256, 32, bias=False, params_dtype=torch.float32,
            out_dtype=torch.float32, prefix="gate",
        )  # fmt: skip
    assert type(gate) is TpuGateLinear
    gate.weight.weight_loader(
        gate.weight, torch.randn(32, 256, generator=torch.Generator().manual_seed(0))
    )
    gate.quant_method.process_weights_after_loading(gate)
    name = f"gate.{BF16X3_WEIGHT_BUFFER}"
    model = nn.Module()
    model.gate = gate
    model.register_buffer("rank", torch.zeros(1, dtype=torch.int32))
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, num_partitions=2
    )
    adapter = object.__new__(universal_adapter.UniversalVllmExportableLLM)
    adapter._export_config = cfg
    adapter._model = model

    assert adapter.constant_names() == {"rank"}
    params = {
        n: s for n, s in adapter.abstract_params().items() if n.startswith("gate.")
    }
    layouts = exporter._tensor_layouts(
        adapter, params, frozenset(adapter.constant_names()), exporter._axis_sizes(cfg)
    )
    assert math.prod(params[name].shape) > universal_adapter._MAX_CONSTANT_ELEMENTS
    assert layouts[name] == exporter._TensorLayout(
        shape=[3, 32, 256], sharding=[None, None, None], lowered_shape=(3, 32, 256)
    )


def _adapter_without_model(cfg: api.TextOnlyLLMExportConfig) -> Any:
    adapter = object.__new__(universal_adapter.UniversalVllmExportableLLM)
    adapter._export_config = cfg
    adapter._vllm_config = None
    adapter._model = nn.Module()
    return adapter


@pytest.mark.parametrize("tp", [1, 4])
def test_greedy_tokens_match_the_argmax_of_the_gathered_logits(tp: int) -> None:
    """Each rank's shard maximum, gathered, names the full argmax, ties included."""
    shard = 5
    vocab = shard * tp
    full = torch.zeros(4, vocab, dtype=torch.bfloat16)
    full[0, vocab - 1] = 3  # the maximum in the last shard
    full[1, [vocab - 2, 1]] = 2  # tied across shards (at tp > 1): the lower index wins
    full[2, [vocab - 3, vocab - 1]] = 1  # tied within a shard
    full[3] = -1  # every logit negative and equal
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=shard * tp, num_partitions=tp
    )

    def greedy(rank: int, gather: Any) -> torch.Tensor:
        adapter = _adapter_without_model(cfg)
        adapter._local_logits = lambda h, w: full[:, rank * shard : (rank + 1) * shard]
        with mock.patch(
            "vllm.distributed.tensor_model_parallel_all_gather", side_effect=gather
        ):
            return adapter.greedy_tokens(torch.zeros(4, 1), torch.zeros(1))

    # Record what each rank contributes to each gather, then gather it.
    sent: list[list[torch.Tensor]] = []
    for rank in range(tp):
        sent.append([])
        greedy(rank, lambda t, dim=-1, out=sent[-1]: out.append(t) or t.repeat(1, tp))
    for rank in range(tp):
        gathered = [torch.cat(ts, dim=-1) for ts in zip(*sent)]
        tokens = greedy(rank, gathered)
        assert tokens.dtype == torch.int32
        assert torch.equal(tokens, full.argmax(dim=-1).to(torch.int32))


def test_fit_num_blocks_to_hbm_fills_the_budget_with_exported_kv_blocks() -> None:
    from vllm_torchtpu import utils

    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        num_layers=2,
        num_kv_heads=4,
        head_dim=128,
        block_size=128,
        num_blocks=512,
    )
    adapter = _adapter_without_model(cfg)
    # Two layers of [block, block_size, kv_heads * 2, head_dim] bf16 states.
    block_bytes = 2 * 128 * 4 * 2 * 128 * 2
    budget = utils.HbmBudget(
        total_limit=100 * block_bytes,
        total_used=20 * block_bytes,
        cap=90 * block_bytes,
        available=70 * block_bytes + 7,
    )
    with mock.patch.object(utils, "compute_hbm_budget", return_value=budget) as hbm:
        assert (
            adapter.fit_num_blocks_to_hbm(
                0.9, devices=["tpu:0"], rvllm_runtime_reserve_bytes=0
            )
            == 70
        )
    assert hbm.call_args.args == (["tpu:0"], 0.9)
    assert adapter.export_config.num_blocks == 70
    assert adapter.abstract_states()[0].shape[0] == 70


def test_fit_num_blocks_to_hbm_uses_kv_cache_memory_bytes_without_the_device() -> None:
    from vllm_torchtpu import utils

    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", num_layers=2, num_kv_heads=4, head_dim=128, block_size=128
    )
    adapter = _adapter_without_model(cfg)
    block_bytes = 2 * 128 * 4 * 2 * 128 * 2
    with mock.patch.object(utils, "compute_hbm_budget") as hbm:
        assert (
            adapter.fit_num_blocks_to_hbm(
                0.9, 33 * block_bytes + 1, rvllm_runtime_reserve_bytes=0
            )
            == 33
        )
    hbm.assert_not_called()
    assert adapter.export_config.num_blocks == 33


def test_fit_num_blocks_to_hbm_takes_recurrent_state_off_the_budget_first() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", num_layers=1, num_kv_heads=4, head_dim=128, block_size=128
    )
    adapter = _adapter_without_model(cfg)
    state_bytes = 1000
    kv_block_bytes = 128 * 4 * 2 * 128 * 2

    def abstract_states() -> list[api.ShapeDtypeStruct]:
        c = adapter.export_config
        return [
            api.ShapeDtypeStruct((c.num_blocks, 128, 8, 128), "bf16"),
            # A recurrent state pool: one f32 slot of `state_bytes` per sequence.
            api.ShapeDtypeStruct((c.num_state_slots, state_bytes // 4), "f32"),
        ]

    adapter.abstract_states = abstract_states
    fixed = cfg.num_state_slots * state_bytes
    assert (
        adapter.fit_num_blocks_to_hbm(
            0.9, fixed + 33 * kv_block_bytes + 1, rvllm_runtime_reserve_bytes=0
        )
        == 33
    )
    assert adapter.abstract_states()[1].shape[0] == cfg.num_state_slots


def test_fit_num_blocks_to_hbm_counts_the_mtp_draft_kv() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        num_layers=1,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )
    adapter = _adapter_without_model(cfg)
    adapter._mtp_draft = nn.Module()

    def kv() -> list[api.ShapeDtypeStruct]:
        return [api.ShapeDtypeStruct((adapter.export_config.num_blocks, 1024), "bf16")]

    adapter.abstract_states = kv
    adapter.mtp_abstract_states = kv
    # Each block is a target KV block and an MTP KV block: 2 x 2048 bytes.
    assert (
        adapter.fit_num_blocks_to_hbm(0.9, 10 * 4096 + 1, rvllm_runtime_reserve_bytes=0)
        == 10
    )


def test_a_speculating_recurrent_model_keeps_a_checkpoint_per_draft_token() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        num_layers=1,
        max_num_seqs=8,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )
    assert (cfg.recurrent_window, cfg.num_state_slots) == (3, 8 * 3 + 1)
    adapter = _adapter_without_model(cfg)
    adapter._has_recurrent_layers = lambda: True
    assert adapter.extra_user_inputs() == [
        ("mamba_state_indices", (8,)),
        ("mamba_slot_read_offsets", (25,)),
        ("mamba_ckpt_indices", (8, 3)),
    ]
    # Attention runs verify windows as mixed sequences, the recurrent kernels in
    # their windowed segment: each gets its own request distribution.
    assert exporter._req_dist_len(adapter) == 6
    plain = _adapter_without_model(dataclasses.replace(cfg, speculative_config=None))
    plain._has_recurrent_layers = lambda: True
    assert plain.export_config.num_state_slots == 9
    assert plain.extra_user_inputs() == [("mamba_state_indices", (8,))]
    assert exporter._req_dist_len(plain) == 3


def test_a_recurrent_model_verifying_without_a_drafter_keeps_its_checkpoints() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", num_layers=1, max_num_seqs=8, max_verify_tokens=3
    )
    assert (cfg.recurrent_window, cfg.num_state_slots) == (4, 8 * 4 + 1)
    adapter = _adapter_without_model(cfg)
    adapter._has_recurrent_layers = lambda: True
    assert adapter.extra_user_inputs() == [
        ("mamba_state_indices", (8,)),
        ("mamba_slot_read_offsets", (33,)),
        ("mamba_ckpt_indices", (8, 4)),
    ]
    assert exporter._req_dist_len(adapter) == 6
    # A drafter proposing 2 tokens leaves the window at 4 verify slots.
    mtp = {"method": "mtp", "num_speculative_tokens": 2}
    assert dataclasses.replace(cfg, speculative_config=mtp).recurrent_window == 4
    with pytest.raises(ValueError, match="must exceed"):
        dataclasses.replace(
            cfg, speculative_config={**mtp, "num_speculative_tokens": 3}
        )
    with pytest.raises(ValueError, match=">= 0"):
        dataclasses.replace(cfg, max_verify_tokens=-1)


def test_max_verify_tokens_loads_vllm_with_a_drafterless_speculative_config(
    tmp_path: Path,
) -> None:
    spec = cli.verify_window_speculative_config(3)
    assert spec["method"] == "ngram" and spec["num_speculative_tokens"] == 3
    assert cli.export_speculative_config(spec) == spec
    # The artifact declares none, and its forced verify rows skip the LM head, so
    # the request buckets cover one row per request.
    vllm_config = _mock_vllm_config(
        str(tmp_path),
        max_model_len=128,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    cfg = universal_adapter.build_export_config_from_vllm(
        vllm_config, token_buckets=(16, 256), max_verify_tokens=3
    )
    assert (cfg.speculative_config, cfg.max_verify_tokens) == (None, 3)
    assert cfg.req_buckets == (8,)
    # With MTP, vLLM loads the artifact's config with the wider window, and the
    # request buckets cover the drafter's rows only.
    mtp = {"method": "mtp", "num_speculative_tokens": 2}
    assert cli.verify_window_speculative_config(8, mtp) == {
        "method": "mtp",
        "num_speculative_tokens": 8,
    }
    vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=8)
    cfg = universal_adapter.build_export_config_from_vllm(
        vllm_config,
        token_buckets=(16, 256),
        max_verify_tokens=8,
        num_speculative_tokens=2,
    )
    assert cfg.req_buckets == (8, 16, 24)
    args = SimpleNamespace(
        speculative_config=mtp, tensor_parallel_size=1, max_verify_tokens=2
    )
    with pytest.raises(ValueError, match="must exceed"):
        cli.run_export_from_args(args, vllm_config=vllm_config)


def _target_with_mtp_draft() -> nn.Module:
    """A target with a tied LM head, and an MTP draft sharing its embedding and
    LM head, with its own `fc` and a buffer."""
    target = nn.Module()
    target.model = nn.Module()
    target.model.embed_tokens = nn.Embedding(8, 4)
    target.lm_head = nn.Linear(4, 8, bias=False)
    target.lm_head.weight = target.model.embed_tokens.weight
    draft = nn.Module()
    draft.model = nn.Module()
    draft.model.embed_tokens = target.model.embed_tokens
    draft.model.fc = nn.Linear(8, 4, bias=False)
    draft.model.register_buffer("scale", torch.ones(2))
    draft.lm_head = target.lm_head
    object.__setattr__(target, universal_adapter.MTP_DRAFT_ATTR, draft)
    return target


def test_mtp_draft_weights_keep_the_target_names_they_share() -> None:
    target = _target_with_mtp_draft()
    assert universal_adapter.mtp_draft_names(target) == {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.fc.weight": "mtp.fc.weight",
        "lm_head.weight": "model.embed_tokens.weight",
        "model.scale": "mtp.scale",
    }
    # The draft is not part of the target's module tree.
    assert not any("fc" in n for n, _ in target.named_parameters())
    tensors = checkpoint.local_tensors(target)
    assert tensors["mtp.fc.weight"] is target._export_mtp_draft.model.fc.weight
    assert set(tensors) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "mtp.fc.weight",
        "mtp.scale",
    }


def test_fit_num_blocks_to_hbm_rejects_a_budget_without_room_for_a_block() -> None:
    from vllm_torchtpu import utils

    adapter = _adapter_without_model(
        api.TextOnlyLLMExportConfig(model_name="tiny", num_layers=1)
    )
    budget = utils.HbmBudget(total_limit=100, total_used=95, cap=90, available=-5)
    with (
        mock.patch.object(utils, "compute_hbm_budget", return_value=budget),
        pytest.raises(ValueError, match="gpu-memory-utilization"),
    ):
        adapter.fit_num_blocks_to_hbm(0.9, devices=["tpu:0"])


def test_companion_files_are_copied_and_declared_in_serving_config(tmp_path) -> None:
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}))
    (hf_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (hf_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [2, 0], "do_sample": False})
    )
    (hf_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}))
    out_dir = tmp_path / "artifact"
    out_dir.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, hf_checkpoint_dir=str(hf_dir)
    )

    serving_config = exporter._emit_model_companion_files(cfg, str(out_dir))

    assert serving_config["tokenizer_config"] == {
        "source": {"TokenizerPath": {"path": "tokenizer.json"}}
    }
    assert serving_config["generation_config"] == {"path": "generation_config.json"}
    assert serving_config["hf_config"] == {"path": "config.json"}
    assert serving_config["hf_tokenizer_config"] == {"path": "tokenizer_config.json"}
    for name in (
        "tokenizer.json",
        "generation_config.json",
        "config.json",
        "tokenizer_config.json",
    ):
        assert (out_dir / name).read_text() == (hf_dir / name).read_text()


def test_generation_config_is_not_declared_when_the_checkpoint_has_none(
    tmp_path,
) -> None:
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}))
    (hf_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (hf_dir / "tokenizer_config.json").write_text(json.dumps({}))
    out_dir = tmp_path / "artifact"
    out_dir.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, hf_checkpoint_dir=str(hf_dir)
    )

    serving_config = exporter._emit_model_companion_files(cfg, str(out_dir))

    assert "generation_config" not in serving_config
    assert not (out_dir / "generation_config.json").exists()


@pytest.mark.parametrize("missing", ["config.json", "tokenizer_config.json"])
def test_companion_files_require_hf_config_files(tmp_path, missing: str) -> None:
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    for name in ("config.json", "tokenizer_config.json"):
        if name != missing:
            (hf_dir / name).write_text(json.dumps({}))
    out_dir = tmp_path / "artifact"
    out_dir.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, hf_checkpoint_dir=str(hf_dir)
    )

    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        exporter._emit_model_companion_files(cfg, str(out_dir))


def test_byte_tokenizer_artifact_declares_no_hf_config_files(tmp_path) -> None:
    out_dir = tmp_path / "artifact"
    out_dir.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, emit_byte_tokenizer=True
    )

    serving_config = exporter._emit_model_companion_files(cfg, str(out_dir))

    assert serving_config == {
        "tokenizer_config": {"source": {"TokenizerPath": {"path": "tokenizer.json"}}}
    }
    assert sorted(os.listdir(out_dir)) == ["tokenizer.json"]


@pytest.mark.parametrize(
    "files,expected",
    [
        (
            {
                "chat_template.jinja": "jinja file",
                "tokenizer_config.json": json.dumps({"chat_template": "config"}),
            },
            "jinja file",
        ),
        ({"tokenizer_config.json": json.dumps({"chat_template": "config"})}, "config"),
        (
            {
                "tokenizer_config.json": json.dumps(
                    {
                        "chat_template": [
                            {"name": "tool_use", "template": "tools"},
                            {"name": "default", "template": "named default"},
                        ]
                    }
                )
            },
            "named default",
        ),
        ({"tokenizer_config.json": json.dumps({"bos_token": "<s>"})}, None),
        ({}, None),
    ],
)
def test_chat_template_is_written_and_declared_like_huggingface_finds_it(
    tmp_path, files: dict[str, str], expected: str | None
) -> None:
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (hf_dir / "config.json").write_text(json.dumps({}))
    (hf_dir / "tokenizer_config.json").write_text(json.dumps({}))
    for name, text in files.items():
        (hf_dir / name).write_text(text)
    out_dir = tmp_path / "artifact"
    out_dir.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, hf_checkpoint_dir=str(hf_dir)
    )

    serving_config = exporter._emit_model_companion_files(cfg, str(out_dir))

    if expected is None:
        assert "chat_template" not in serving_config
        assert not (out_dir / "chat_template.jinja").exists()
    else:
        assert serving_config["chat_template"] == {"path": "chat_template.jinja"}
        assert (out_dir / "chat_template.jinja").read_text() == expected


def _parallel_vllm_cfg(tmp_path: Path, tp: int, dp: int, pp: int) -> Any:
    vllm_config = _mock_vllm_config(str(tmp_path), max_model_len=128)
    parallel_config = vllm_config.parallel_config
    parallel_config.tensor_parallel_size = tp
    parallel_config.data_parallel_size = dp
    parallel_config.pipeline_parallel_size = pp
    return vllm_config


@pytest.mark.parametrize(("dp", "pp"), [(1, 2), (2, 2)])
def test_build_export_config_rejects_pipeline_parallelism(
    tmp_path: Path, dp: int, pp: int
) -> None:
    with pytest.raises(NotImplementedError, match=f"pp={pp}"):
        universal_adapter.build_export_config_from_vllm(
            _parallel_vllm_cfg(tmp_path, 1, dp, pp)
        )


def test_build_export_config_fails_when_the_tpu_generation_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The kernels in the artifact are tuned for one TPU generation, so the
    # export must record the real one rather than guess.
    from vllm_torchtpu import tpu_info

    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: None)
    with pytest.raises(RuntimeError, match="--target-tpu"):
        universal_adapter.build_export_config_from_vllm(
            _parallel_vllm_cfg(tmp_path, 1, 1, 1)
        )

    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "foo-8")
    with pytest.raises(RuntimeError, match=r"foo-8.*--target-tpu"):
        universal_adapter.build_export_config_from_vllm(
            _parallel_vllm_cfg(tmp_path, 1, 1, 1)
        )


def test_build_export_config_records_the_detected_tpu_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_torchtpu import tpu_info

    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")
    cfg = universal_adapter.build_export_config_from_vllm(
        _parallel_vllm_cfg(tmp_path, 1, 1, 1)
    )
    assert cfg.target_tpu == "7x"
    # An explicit --target-tpu is kept as given, with no detection.
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: None)
    cfg = universal_adapter.build_export_config_from_vllm(
        _parallel_vllm_cfg(tmp_path, 1, 1, 1), target_tpu="v6e"
    )
    assert cfg.target_tpu == "v6e"


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_build_export_config_spans_one_partition_per_tp_rank(
    tmp_path: Path, tp: int
) -> None:
    cfg = universal_adapter.build_export_config_from_vllm(
        _parallel_vllm_cfg(tmp_path, tp, 1, 1)
    )
    assert (cfg.num_replicas, cfg.num_partitions) == (1, tp)
    assert cfg.tensor_parallel_size == tp
    assert cfg.use_spmd_partitioning is True


def test_main_args_read_finds_the_arguments_main_reads() -> None:
    args = ", ".join(f"%arg{i}: tensor<i64>" for i in range(11))
    mlir = "\n".join(
        [
            "module {",
            f"  func.func public @main({args}) -> tensor<i64> {{",
            "    %0 = stablehlo.add %arg2, %arg10 : tensor<i64>",
            "    return %0 : tensor<i64>",
            "  }",
            "  func.func private @helper(%arg1: tensor<i64>) -> tensor<i64> {",
            "    return %arg1 : tensor<i64>",
            "  }",
            "}",
        ]
    )
    # %arg10 does not count as %arg1, and @helper's own %arg1 is not @main's.
    assert exporter._main_args_read(mlir) == {2, 10}


def test_params_read_by_forward_drops_unread_forward_weights() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, token_buckets=(8, 16), num_layers=1
    )
    params = {
        "model.embed_tokens.weight": api.ShapeDtypeStruct((64, 8), "bf16"),
        "model.embed_tokens.org_vocab_start_index": api.ShapeDtypeStruct((), "i64"),
        "model.norm.weight": api.ShapeDtypeStruct((8,), "bf16"),
        "lm_head.weight": api.ShapeDtypeStruct((64, 8), "bf16"),
    }
    model = SimpleNamespace(
        export_config=cfg,
        abstract_states=lambda: [api.ShapeDtypeStruct((4, 8, 2, 2, 4), "bf16")],
    )
    num_user = len(exporter._user_inputs(cfg, 8))

    def fake_lower(_model: Any, *, forward_names: Sequence[str], **_: Any) -> str:
        assert "lm_head.weight" not in forward_names
        read = [
            num_user + forward_names.index(n)
            for n in ("model.embed_tokens.weight", "model.norm.weight")
        ]
        args = ", ".join(f"%arg{i}: tensor<i32>" for i in range(num_user + 4))
        uses = "\n".join(
            f"    %u{i} = stablehlo.abs %arg{i} : tensor<i32>" for i in read
        )
        header = f"  func.func public @main({args}) -> () {{"
        return "\n".join(["module {", header, uses, "  }", "}", ""])

    with mock.patch.object(tpu_lowering, "lower_torch_forward_to_mlir", fake_lower):
        kept = exporter._params_read_by_forward(model, params)
    assert list(kept) == [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    ]


def test_resolve_hf_checkpoint_dir_uses_cached_hub_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshots" / "main"
    snapshot.mkdir(parents=True)
    fetched = []

    def fake_cached_file(repo: str, filename: str, **kwargs: Any) -> str | None:
        if repo != "org/tiny":
            raise OSError(f"{repo} is not on the Hub")
        fetched.append((filename, kwargs.get("local_files_only", False)))
        if filename in ("generation_config.json", "tokenizer_config.json"):
            assert kwargs["_raise_exceptions_for_missing_entries"] is False
            return None
        return str(snapshot / filename)

    resolve = universal_adapter.resolve_hf_checkpoint_dir
    assert resolve(str(tmp_path)) == str(tmp_path)
    assert resolve(None) is None
    with mock.patch("transformers.utils.cached_file", fake_cached_file):
        assert resolve("org/tiny") == str(snapshot)
        with pytest.raises(FileNotFoundError, match="org/missing"):
            resolve("org/missing")
    # The companion files are fetched, not only looked up in the cache: a dummy
    # weight load caches config.json alone.
    assert fetched == [
        ("config.json", False),
        ("tokenizer.json", False),
        ("generation_config.json", False),
        ("tokenizer_config.json", False),
    ]


def test_companion_files_require_a_tokenizer(tmp_path: Path) -> None:
    hf_dir = tmp_path / "hf_ckpt"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}))
    out_dir = tmp_path / "artifact"
    out_dir.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, hf_checkpoint_dir=str(hf_dir)
    )
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        exporter._emit_model_companion_files(cfg, str(out_dir))


def _tp2_model(constant_values: Mapping[str, list[Any]]) -> Any:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", vocab_size=64, num_partitions=2
    )
    return SimpleNamespace(
        export_config=cfg,
        model=None,
        constant_axis_values=lambda name: constant_values[name],
    )


def test_tensor_layouts_declare_global_shapes_of_weights_and_constants() -> None:
    values = {
        "model.embed_tokens.org_vocab_start_index": [0, 32],
        "model.embed_tokens.added_vocab_start_index": [64, 64],
    }
    model = _tp2_model(values)
    # Rank-local shapes of a tensor-parallel size 2 export.
    params = {
        "model.embed_tokens.weight": api.ShapeDtypeStruct(
            (32, 8), "bf16", sharding=["tp", None]
        ),
        "model.embed_tokens.org_vocab_start_index": api.ShapeDtypeStruct((), "i64"),
        "model.embed_tokens.added_vocab_start_index": api.ShapeDtypeStruct((), "i64"),
    }
    layouts = exporter._tensor_layouts(
        model, params, frozenset(values), exporter._axis_sizes(model.export_config)
    )

    assert layouts["model.embed_tokens.weight"] == exporter._TensorLayout(
        shape=[64, 8], sharding=["model", None], lowered_shape=(32, 8)
    )
    # A per-device value is a sharded global array; each device holds `[1]`.
    assert layouts["model.embed_tokens.org_vocab_start_index"] == (
        exporter._TensorLayout(
            shape=[2], sharding=["model"], lowered_shape=(1,), reshape=()
        )
    )
    # A value shared by every device stays a replicated scalar.
    assert layouts["model.embed_tokens.added_vocab_start_index"] == (
        exporter._TensorLayout(shape=[], sharding=[], lowered_shape=())
    )


def test_set_aliasing_outputs_pairs_each_donor_with_its_result() -> None:
    mlir = (
        "module {\n"
        "  func.func public @main(%arg0: tensor<4xi32>, "
        "%arg1: tensor<2x4xbf16> {jax.buffer_donor = true}, "
        "%arg2: tensor<2x4xbf16> {jax.buffer_donor = true}) -> "
        "(tensor<2x4xbf16>, tensor<2x4xbf16>, tensor<4xbf16>) {\n"
        "  }\n}\n"
    )
    out = tpu_lowering.set_aliasing_outputs(mlir, {1: 0, 2: 1})
    assert "jax.buffer_donor" not in out
    assert "%arg1: tensor<2x4xbf16> {tf.aliasing_output = 0 : i32}" in out
    assert "%arg2: tensor<2x4xbf16> {tf.aliasing_output = 1 : i32}" in out
    with pytest.raises(ValueError, match="no aliased result"):
        tpu_lowering.set_aliasing_outputs(mlir, {1: 0})


def test_validator_rejects_a_donor_without_aliasing_output(tmp_path: Path) -> None:
    mlir = (
        "module {\n"
        "  func.func public @main(%arg0: tensor<2xbf16> {jax.buffer_donor = true}) "
        "-> tensor<2xbf16> {\n"
        "    return %arg0 : tensor<2xbf16>\n"
        "  }\n}\n"
    )
    (tmp_path / "abstract_params.mlir").write_text(mlir)
    entry = {
        "arg_index": 0,
        "index": 0,
        "name": "w",
        "shape": [2],
        "dtype": "bf16",
        "sharding": [None],
        "argument_type": "weight",
        "buffer_donor": True,
    }
    meta = {
        "format_version": 2,
        "mlir_shapes": "shard_local",
        "mesh": {"mesh_shape": [1, 1], "axis_names": ["data", "model"]},
        "functions": {
            "abstract_params": {
                "default": {
                    "file_path": "abstract_params.mlir",
                    "inputs": [entry],
                    "outputs": [dict(entry, buffer_donor=False)],
                }
            }
        },
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="has no tf.aliasing_output"):
        validator.validate_exported_model_dir(str(tmp_path))
    (tmp_path / "abstract_params.mlir").write_text(
        mlir.replace("jax.buffer_donor = true", "tf.aliasing_output = 0 : i32")
    )
    validator.validate_exported_model_dir(str(tmp_path))
    meta["functions"]["abstract_params"]["default"]["inputs"][0]["dtype"] = "bfloat16"
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="not a StableHLO element type"):
        validator.validate_exported_model_dir(str(tmp_path))


@pytest.mark.usefixtures("single_rank_tp_group")
def test_compute_logits_returns_the_vocabulary_without_padding() -> None:
    # The lm_head shard carries 2 padding rows past the 10-token vocabulary.
    exportable = SimpleNamespace(
        _export_config=SimpleNamespace(vocab_size=10),
        _local_logits=lambda h, w: torch.matmul(h, w.T),
        _model=nn.Module(),
        _vllm_config=None,
    )
    hidden = torch.ones(3, 4)
    lm_head = torch.arange(48.0).reshape(12, 4)
    logits = universal_adapter.UniversalVllmExportableLLM.compute_logits(
        exportable, hidden, lm_head
    )
    assert logits.shape == (3, 10)
    assert torch.equal(logits, torch.matmul(hidden, lm_head.T)[:, :10])


class _SoftCappedLM(nn.Module):
    """A vLLM-style LM whose `compute_logits` soft-caps after the projection."""

    def __init__(self, tied: bool) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(10, 4)
        if not tied:
            self.lm_head = nn.Linear(4, 10, bias=False)

    def head(self) -> torch.Tensor:
        return (getattr(self, "lm_head", None) or self.model.embed_tokens).weight

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.tanh(torch.matmul(hidden, self.head().T) / 2.0)


@pytest.mark.parametrize("tied", [False, True])
def test_compute_logits_runs_the_models_own_with_the_bound_head(tied: bool) -> None:
    """The model's post-projection steps are exported, with the weight input bound."""
    model = _SoftCappedLM(tied)
    adapter = _adapter_without_model(
        api.TextOnlyLLMExportConfig(model_name="tiny", vocab_size=10)
    )
    adapter._model = model
    adapter._vllm_config = SimpleNamespace()
    hidden = torch.randn(3, 4)
    # A weight other than the module's own, so the bound one must be the one used.
    weight = torch.randn(10, 4) * 5
    logits = adapter.compute_logits(hidden, weight)
    torch.testing.assert_close(logits, 2.0 * torch.tanh(hidden @ weight.T / 2.0))
    assert not torch.equal(model.head(), weight)


class _LlamaLikeBackbone(nn.Module):
    """Backbone whose `forward` takes `intermediate_tensors` with no default."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert intermediate_tensors is None
        return self.embed_tokens(input_ids)


class _KvCacheArgBackbone(_LlamaLikeBackbone):
    """Backbone that takes the KV caches and fails inside its forward."""

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: Sequence[torch.Tensor] | None = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if kv_caches is not None:
            raise TypeError("bug inside the model")
        return self.embed_tokens(input_ids)


def _run_backbone_forward(backbone: nn.Module) -> tuple[Sequence[Any], Any]:
    cfg = api.TextOnlyLLMExportConfig(model_name="tiny", num_layers=0)
    adapter = _adapter_without_model(cfg)
    # The export calls the model's own forward, here the backbone's.
    adapter._model = backbone
    weight = torch.arange(32.0).reshape(8, 4)
    return adapter.forward(
        {"embed_tokens.weight": weight},
        [],
        input_ids=torch.tensor([1, 2, 3]),
        positions=torch.tensor([0, 1, 2]),
        kv_lens=torch.tensor([3]),
        block_tables=torch.zeros(1, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3]),
        req_dist=torch.tensor([0, 0, 1]),
    )


def test_forward_passes_intermediate_tensors_to_the_backbone() -> None:
    _, hidden = _run_backbone_forward(_LlamaLikeBackbone())
    assert torch.equal(hidden, torch.arange(32.0).reshape(8, 4)[[1, 2, 3]])


def test_forward_propagates_type_errors_raised_inside_the_backbone() -> None:
    with pytest.raises(TypeError, match="bug inside the model"):
        _run_backbone_forward(_KvCacheArgBackbone())


def _pallas_impl(kv_dtype: torch.dtype | None) -> Any:
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

    impl = object.__new__(PallasAttentionBackendImpl)
    impl.num_kv_heads, impl.head_size = 2, 128
    impl.kv_cache_quantized_dtype = kv_dtype
    return impl


def _bare_layer(cls_path: str) -> Any:
    module_name, cls_name = cls_path.rsplit(".", 1)
    module = __import__(module_name, fromlist=[cls_name])
    return object.__new__(getattr(module, cls_name))


def _decoder_attention(window: int | None) -> Any:
    """A vLLM decoder `Attention` layer with only what the KV cache spec reads."""
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backend import AttentionType

    layer = object.__new__(Attention)
    nn.Module.__init__(layer)
    layer.attn_type = AttentionType.DECODER
    layer.kv_sharing_target_layer_name = None
    layer.num_kv_heads, layer.head_size = 2, 128
    layer.sliding_window = window
    layer.impl = _pallas_impl(None)
    layer.get_kv_cache_spec = lambda vllm_config: _kv_cache_spec(window)
    return layer


def _kv_cache_spec(window: int | None) -> Any:
    """The KV cache spec vLLM's `Attention.get_kv_cache_spec` returns for a layer."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    fields: dict[str, Any] = {
        "block_size": 16,
        "num_kv_heads": 2,
        "head_size": 128,
        "dtype": torch.bfloat16,
    }
    if window is None:
        return FullAttentionSpec(**fields)
    return SlidingWindowSpec(**fields, sliding_window=window)


def _grouping_vllm_config() -> Any:
    """The fields of a `VllmConfig` that vLLM's KV cache grouping reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16,
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                is_block_outermost=False
            ),
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        model_config=None,
    )


def _adapter_with_layers(
    windows: Sequence[int | None], monkeypatch: pytest.MonkeyPatch
) -> Any:
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    # The runner normalizes specs with the backend of the model's layers.
    monkeypatch.setattr(
        TpuPlatform,
        "_find_non_ssm_backend",
        classmethod(lambda cls, vllm_config: PallasAttentionBackend),
    )
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny", num_blocks=16, block_size=16, max_num_seqs=4
    )
    adapter = _adapter_without_model(cfg)
    adapter._vllm_config = _grouping_vllm_config()
    layers = [
        (f"layers.{i}.attn", _decoder_attention(w)) for i, w in enumerate(windows)
    ]
    adapter._named_attention_layers = lambda: layers
    return adapter


def test_sliding_window_and_full_layers_export_vllm_kv_cache_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layers keep vLLM's groups: one page table each, layer `j` of every group
    sharing KV tensor `j`."""
    adapter = _adapter_with_layers(
        [2048, None, 2048, 2048, 2048, None, 2048, 2048], monkeypatch
    )
    assert adapter.kv_cache_groups() == [
        api.KvCacheGroup("kv0", ("layers.0.attn", "layers.4.attn"), 2048),
        api.KvCacheGroup("kv1", ("layers.2.attn", "layers.6.attn"), 2048),
        api.KvCacheGroup("kv2", ("layers.3.attn", "layers.7.attn"), 2048),
        api.KvCacheGroup("kv3", ("layers.1.attn", "layers.5.attn"), None),
    ]
    kv = adapter._layer_state_specs([_decoder_attention(None)])[0][0]
    assert list(adapter.abstract_states()) == [kv, kv]
    max_pages = adapter.export_config.max_num_pages
    assert adapter.extra_user_inputs() == [
        (f"kv{i}_block_tables", (max_pages,)) for i in (1, 2, 3)
    ]
    assert exporter._block_tables_name(adapter) == "kv0_block_tables"
    assert [
        n
        for n, _ in exporter._user_inputs(
            adapter.export_config, 16, 3, "kv0_block_tables"
        )
    ] == [
        "input_ids",
        "positions",
        "kv_lens",
        "kv0_block_tables",
        "query_start_loc",
        "req_dist",
    ]
    assert exporter._kv_cache_groups_serving_config(adapter) == {
        "kv_cache_groups": [
            {"name": "kv0", "retention": {"window": 2048}},
            {"name": "kv1", "retention": {"window": 2048}},
            {"name": "kv2", "retention": {"window": 2048}},
            {"name": "kv3", "retention": "all"},
        ]
    }


def test_a_model_with_one_kv_cache_group_keeps_block_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for windows in ([None, None], [2048, 2048]):
        adapter = _adapter_with_layers(windows, monkeypatch)
        assert adapter.kv_cache_groups() == []
        assert len(list(adapter.abstract_states())) == 2
        assert adapter.extra_user_inputs() == []
        assert exporter._block_tables_name(adapter) == "block_tables"
        assert exporter._kv_cache_groups_serving_config(adapter) == {}


def test_a_model_without_sliding_window_layers_skips_the_spec_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-attention models never reach vLLM's spec or grouping code, so their
    artifacts stay byte-identical to the ones exported before groups existed."""
    adapter = _adapter_with_layers([None, None, None], monkeypatch)
    for _, layer in adapter._named_attention_layers():
        layer.get_kv_cache_spec = lambda vllm_config: pytest.fail("spec path ran")
    assert adapter.kv_cache_groups() == []


def test_a_model_that_drafts_with_mtp_keeps_one_page_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter_with_layers([2048, None], monkeypatch)
    adapter._drafts_with_mtp = lambda: True
    assert adapter.kv_cache_groups() == []
    assert adapter.extra_user_inputs() == []
    assert exporter._block_tables_name(adapter) == "block_tables"
    assert exporter._kv_cache_groups_serving_config(adapter) == {}


def test_kv_cache_groups_come_from_each_layers_own_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The groups follow what each layer reports, as the runner's do: a layer
    whose spec is full attention joins the full group whatever its attributes."""
    adapter = _adapter_with_layers([2048, None, 2048, None], monkeypatch)
    _, layer = adapter._named_attention_layers()[2]
    layer.get_kv_cache_spec = lambda vllm_config: _kv_cache_spec(None)
    groups = adapter.kv_cache_groups()
    window_layers = {n for g in groups if g.window is not None for n in g.layer_names}
    full_layers = {n for g in groups if g.window is None for n in g.layer_names}
    assert window_layers == {"layers.0.attn"}
    assert full_layers == {"layers.1.attn", "layers.2.attn", "layers.3.attn"}


class _GroupRecordingBackbone(nn.Module):
    """Backbone that writes each layer's KV in place, as the attention kernel
    does, and records the page table each layer reads."""

    def __init__(self, layers: Sequence[tuple[str, Any]]) -> None:
        super().__init__()
        self.layers = layers
        self.tables: dict[str, torch.Tensor] = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        for i, (name, layer) in enumerate(self.layers):
            self.tables[name] = attn_metadata[name].block_tables
            layer.kv_cache.copy_(layer.kv_cache + 10**i)
        return input_ids.float()


def test_forward_binds_shared_kv_tensors_and_group_page_tables() -> None:
    cfg = api.TextOnlyLLMExportConfig(model_name="tiny", num_layers=0)
    adapter = _adapter_without_model(cfg)
    layers = [(f"l{i}", SimpleNamespace(kv_cache=None)) for i in range(4)]
    adapter._named_attention_layers = lambda: layers
    adapter._kv_cache_groups = [
        api.KvCacheGroup("kv0", ("l0", "l2"), 2048),
        api.KvCacheGroup("kv1", ("l1", "l3"), None),
    ]
    backbone = _GroupRecordingBackbone(layers)
    # The export calls the top-level model's forward, as the runner does.
    adapter._model = backbone
    kvs = [torch.zeros(2), torch.zeros(2)]
    tables = {
        "kv0_block_tables": torch.tensor([1]),
        "kv1_block_tables": torch.tensor([2]),
    }
    updated, _ = adapter.forward(
        {},
        kvs,
        input_ids=torch.tensor([1]),
        positions=torch.tensor([0]),
        kv_lens=torch.tensor([1]),
        query_start_loc=torch.tensor([0, 1]),
        req_dist=torch.tensor([0, 0, 1]),
        **tables,
    )
    # Layer `j` of both groups writes tensor `j`, on top of the other's write.
    assert updated[0] is kvs[0] and updated[1] is kvs[1]
    assert updated[0].tolist() == [11.0, 11.0]  # l0, l1
    assert updated[1].tolist() == [1100.0, 1100.0]  # l2, l3
    assert {n: int(t[0]) for n, t in backbone.tables.items()} == {
        "l0": 1,
        "l1": 2,
        "l2": 1,
        "l3": 2,
    }


@pytest.mark.parametrize(
    "cls_path",
    [
        "vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2",
        "vllm.model_executor.layers.mamba.short_conv.ShortConv",
        "vllm.model_executor.layers.mamba.mamba_mixer.MambaMixer",
    ],
)
def test_layer_state_specs_reject_unsupported_recurrent_layers(cls_path: str) -> None:
    layer = _bare_layer(cls_path)
    exportable = SimpleNamespace(
        _export_config=SimpleNamespace(
            dtype="bf16", num_blocks=16, block_size=32, tensor_parallel_size=1
        ),
        _attention_layers=lambda: [layer],
    )
    cls_name = cls_path.rsplit(".", 1)[1]
    with pytest.raises(
        NotImplementedError,
        match=rf"recurrent layer {cls_name} is not supported by export; "
        r"supported: GatedDeltaNetAttention",
    ):
        universal_adapter.UniversalVllmExportableLLM._layer_state_specs(exportable)


@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn])
def test_layer_state_specs_declare_kv_and_recurrent_state(
    kv_dtype: torch.dtype | None,
) -> None:
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    attention = SimpleNamespace(impl=_pallas_impl(kv_dtype))
    recurrent = _FakeRecurrentLayer()
    exportable = SimpleNamespace(
        _export_config=SimpleNamespace(
            dtype="bf16",
            num_blocks=16,
            num_state_slots=9,
            block_size=32,
            tensor_parallel_size=1,
        ),
        _attention_layers=lambda: [recurrent, attention],
    )
    with (
        mock.patch.object(
            universal_adapter,
            "_is_recurrent_layer",
            side_effect=lambda m: m is recurrent,
        ),
        mock.patch.object(universal_adapter, "_check_recurrent_layer_supported"),
        mock.patch(
            "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
            return_value=False,
        ),
    ):
        recurrent_states, kv_states = (
            universal_adapter.UniversalVllmExportableLLM._layer_state_specs(exportable)
        )
    # Recurrent state is per sequence slot; the KV cache is per block.
    assert [s.shape for s in recurrent_states] == [(9, 3, 1, 64), (9, 4, 16, 16)]
    # An fp8 KV cache is declared in fp8, with fp8's packing.
    stored = kv_dtype or torch.bfloat16
    (kv,) = kv_states
    assert kv.dtype == tpu_lowering.dtype_name(stored)
    assert kv.shape == PallasAttentionBackend.get_kv_cache_shape(16, 32, 2, 128, stored)


@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn])
def test_layer_state_specs_declare_the_mla_latent_cache(
    kv_dtype: torch.dtype | None,
) -> None:
    from vllm_torchtpu.layers.adapter.attention import (
        PallasMLAttentionBackend,
        PallasMLAttentionBackendImpl,
    )

    # One latent KV head of kv_lora_rank + qk_rope_head_dim = 576, which the
    # MLA kernel stores packed: [blocks, block_size / packing, packing, 640].
    mla = SimpleNamespace(
        impl=object.__new__(PallasMLAttentionBackendImpl),
        head_size=576,
        num_kv_heads=1,
        kv_cache_quantized_dtype=kv_dtype,
        use_sparse=False,
    )
    exportable = SimpleNamespace(
        _export_config=SimpleNamespace(
            dtype="bf16", num_blocks=16, block_size=1024, tensor_parallel_size=1
        ),
        _attention_layers=lambda: [mla],
    )
    per_layer = universal_adapter.UniversalVllmExportableLLM._layer_state_specs(
        exportable
    )
    assert per_layer is not None
    ((kv,),) = per_layer
    stored = kv_dtype or torch.bfloat16
    assert kv.dtype == tpu_lowering.dtype_name(stored)
    assert kv.shape == PallasMLAttentionBackend.get_kv_cache_shape(
        16, 1024, 1, 576, stored
    )
    packing = 4 if kv_dtype else 2
    assert kv.shape == (16, 1024 // packing, packing, 640)


def test_layer_state_specs_take_the_kv_shape_of_the_layers_backend() -> None:
    """The KV state is the shape the runner allocates: the layer's backend's,
    read under the model's config, which names the KV cache layout (the
    batched RPA backend lays out `VLLM_KV_CACHE_LAYOUT=HND` differently)."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    vllm_config = object()
    seen: list[str] = []

    class _LayoutBackend(PallasAttentionBackend):
        @staticmethod
        def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, dt):
            seen.append("shape")
            return (num_blocks, num_kv_heads, block_size, head_size)

    layer = SimpleNamespace(impl=_pallas_impl(None), attn_backend=_LayoutBackend)
    adapter = _adapter_without_model(
        api.TextOnlyLLMExportConfig(model_name="tiny", num_blocks=7, block_size=16)
    )
    with mock.patch("vllm.config.set_current_vllm_config") as set_config:
        set_config.return_value.__enter__.side_effect = lambda: seen.append("set")
        adapter._vllm_config = vllm_config
        kv = adapter._layer_state_specs([layer])[0][0]
    assert kv.shape == (7, 2, 16, 128)
    set_config.assert_called_once_with(vllm_config)
    assert seen == ["set", "shape"]
    # A layer without a Pallas backend of its own keeps the base layout.
    adapter._vllm_config = None
    plain = SimpleNamespace(impl=_pallas_impl(None))
    base = adapter._layer_state_specs([plain])[0][0]
    assert base.shape == tuple(
        PallasAttentionBackend.get_kv_cache_shape(7, 16, 2, 128, torch.bfloat16)
    )


def test_layer_state_specs_support_sparse_mla_and_indexer() -> None:
    from vllm_torchtpu.layers.adapter.attention import (
        PallasMLAttentionBackendImpl,
        VllmTPUDeepseekV32IndexerBackend,
    )

    indexer_cache = SimpleNamespace(
        impl=None,
        attn_backend=VllmTPUDeepseekV32IndexerBackend,
        head_size=128,
    )
    sparse_mla = SimpleNamespace(
        impl=object.__new__(PallasMLAttentionBackendImpl),
        head_size=576,
        num_kv_heads=1,
        kv_cache_quantized_dtype=None,
        use_sparse=True,
    )
    exportable = SimpleNamespace(
        _export_config=SimpleNamespace(
            dtype="bf16", num_blocks=16, block_size=1024, tensor_parallel_size=8
        ),
        _attention_layers=lambda: [indexer_cache, sparse_mla],
    )
    per_layer = universal_adapter.UniversalVllmExportableLLM._layer_state_specs(
        exportable
    )
    assert per_layer is not None
    assert len(per_layer) == 2
    assert len(per_layer[0]) == 1
    assert per_layer[0][0].dtype == "ui8"
    assert per_layer[0][0].shape[0] == 16
    assert len(per_layer[1]) == 2  # (nope, rope)
    assert all(s.shape[0] == 16 for s in per_layer[1])


def test_recurrent_state_specs_support_kda_attention() -> None:
    from vllm_torchtpu.layers.adapter.kda_attention import KdaAttention

    kda_layer = object.__new__(KdaAttention)
    kda_layer.get_state_shape = lambda: ((3, 1, 768), (4, 64, 64))  # type: ignore[method-assign]
    kda_layer.get_state_dtype = lambda: (torch.float32, torch.float32)  # type: ignore[method-assign]
    universal_adapter._check_recurrent_layer_supported(kda_layer)
    specs = universal_adapter._recurrent_state_specs(kda_layer, num_slots=17, tp_size=4)
    assert len(specs) == 2
    assert specs[0].shape == (17, 3, 1, 768)
    assert specs[0].sharding == [None, None, None, "model"]
    assert specs[1].shape == (17, 4, 64, 64)
    assert specs[1].sharding == [None, "model", None, None]


@pytest.fixture
def clean_launch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        cli.UNIFIED_BLOCK_POOL_ENV,
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.usefixtures("clean_launch_env")
def test_worker_env_bootstraps_a_tp_slice() -> None:
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    before = dict(os.environ)
    with mock.patch.object(TpuPlatform, "_get_tpu_topology", return_value="1,1,1,2"):
        env = cli._worker_env(2)
    assert env["WORLD_SIZE"] == "2"
    assert env["TORCH_TPU_TOPOLOGY"] == "1,1,1,2"
    assert len(env["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")) == 2
    assert env["MASTER_ADDR"] and env["MASTER_PORT"]
    assert dict(os.environ) == before


@pytest.mark.usefixtures("clean_launch_env")
def test_worker_env_single_device_skips_the_tpu_bootstrap() -> None:
    env = cli._worker_env(1)
    assert env[cli.UNIFIED_BLOCK_POOL_ENV] == "0"
    assert "WORLD_SIZE" not in env
    assert "TORCH_TPU_TOPOLOGY" not in env
    assert env["MASTER_ADDR"] and env["MASTER_PORT"]


class _FakeWorker:
    """Stands in for a worker process: writes a file named after its rank."""

    fail_ranks: tuple[int, ...] = ()

    def __init__(self, cmd: Sequence[str], env: Mapping[str, str]) -> None:
        rank = int(env["RANK"])
        assert cmd[-1] == "--export-worker"
        out_dir = Path(cmd[cmd.index("--output-dir", len(cmd) - 4) + 1])
        out_dir.mkdir(parents=True)
        (out_dir / "metadata.json").write_text(json.dumps({"rank": rank}))
        self._code = 1 if rank in self.fail_ranks else 0

    def wait(self) -> int:
        return self._code

    def poll(self) -> int:
        return self._code


def test_main_rejects_pipeline_parallelism_before_starting_workers(
    tmp_path: Path,
) -> None:
    argv = [
        "--model",
        "m",
        "--output-dir",
        str(tmp_path),
        "--pipeline-parallel-size",
        "2",
    ]
    with (
        mock.patch.object(cli, "_launch_workers") as launch,
        pytest.raises(NotImplementedError, match="pp=2"),
    ):
        cli.main(argv)
    launch.assert_not_called()


def test_launch_workers_keeps_rank0_output(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    with (
        mock.patch.object(cli, "_worker_env", lambda tp: {}),
        mock.patch.object(cli.subprocess, "Popen", _FakeWorker),
    ):
        cli._launch_workers(["--model", "m"], 4, str(out_dir))
    assert json.loads((out_dir / "metadata.json").read_text()) == {"rank": 0}
    assert not list(tmp_path.glob(".export_ranks_*"))


def test_launch_workers_creates_the_output_parent_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "new" / "out"
    with (
        mock.patch.object(cli, "_worker_env", lambda tp: {}),
        mock.patch.object(cli.subprocess, "Popen", _FakeWorker),
    ):
        cli._launch_workers(["--model", "m"], 1, str(out_dir))
    assert json.loads((out_dir / "metadata.json").read_text()) == {"rank": 0}
    assert not list((tmp_path / "new").glob(".export_ranks_*"))


def test_launch_workers_fails_when_a_worker_fails(tmp_path: Path) -> None:
    class Failing(_FakeWorker):
        fail_ranks = (1,)

    out_dir = tmp_path / "out"
    with (
        mock.patch.object(cli, "_worker_env", lambda tp: {}),
        mock.patch.object(cli.subprocess, "Popen", Failing),
        pytest.raises(RuntimeError, match=r"ranks \[1\] failed"),
    ):
        cli._launch_workers(["--model", "m"], 2, str(out_dir))
    assert not out_dir.exists()
    assert not list(tmp_path.glob(".export_ranks_*"))


def test_launch_options_read_the_dispatch_flags() -> None:
    launch = cli._launch_options(
        ["--model", "m", "--export-mode=checkpoint", "-tp", "4", "--output-dir", "o"]
    )
    assert launch.export_mode == "checkpoint"
    assert launch.tensor_parallel_size == 4
    assert launch.output_dir == "o"
    assert not launch.export_worker
    assert cli._launch_options(["--output-dir", "o"]).export_mode == "all"


def test_main_checkpoint_mode_runs_on_cpu_without_parsing_engine_args(
    tmp_path: Path,
) -> None:
    argv = [
        "--model",
        "m",
        "--output-dir",
        str(tmp_path),
        "--export-mode",
        "checkpoint",
    ]
    with (
        mock.patch.object(cli, "parse_args") as parse,
        mock.patch.object(checkpoint, "export_checkpoint") as export_ckpt,
    ):
        cli.main([*argv, "-tp", "2"])
    parse.assert_not_called()
    export_ckpt.assert_called_once_with([*argv, "-tp", "2"], 2, str(tmp_path))

    with (
        mock.patch.object(cli, "parse_args", return_value="args"),
        mock.patch.object(checkpoint, "run_cpu_load_worker") as worker,
    ):
        cli.main([*argv, "--export-worker"])
    worker.assert_called_once_with("args")


def test_export_checkpoint_needs_an_exported_artifact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no metadata.json"):
        checkpoint.export_checkpoint(["--model", "m"], 1, str(tmp_path))


def test_launch_workers_all_mode_saves_into_the_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    stale = out_dir / "serving_checkpoint" / "data"
    stale.mkdir(parents=True)
    cmds: list[Sequence[str]] = []

    class Recording(_FakeWorker):
        def __init__(self, cmd: Sequence[str], env: Mapping[str, str]) -> None:
            cmds.append(cmd)
            super().__init__(cmd, env)

    def flag(cmd: Sequence[str], name: str) -> str:
        return cmd[list(cmd).index(name) + 1]

    with (
        mock.patch.object(cli, "_worker_env", lambda tp: {}),
        mock.patch.object(cli.subprocess, "Popen", Recording),
    ):
        cli._launch_workers(["--model", "m"], 2, str(out_dir), save_checkpoint=True)
    assert {flag(c, checkpoint.DATA_DIR_FLAG) for c in cmds} == {os.path.abspath(stale)}
    # Every rank joins the same JAX coordinator.
    assert len({flag(c, checkpoint.JAX_COORDINATOR_FLAG) for c in cmds}) == 1
    assert not stale.exists()


class _Router:
    """A plain object holding a module's parameter, as vLLM MoE routers do."""

    def __init__(self, bias: torch.Tensor) -> None:
        self.bias = bias


class _BackboneWithRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Module()
        self.gate.bias = nn.Parameter(torch.zeros(4), requires_grad=False)
        self.experts = nn.Module()
        # Mirrors vLLM's MoERunner/RoutedExperts layout: the same `gate`
        # submodule is reachable at two module paths (`gate` and
        # `experts.gate`), `routed_experts` holds the shared Parameter directly,
        # and `router` is a plain object holding the Parameter outside the
        # module tree.
        self.experts.gate = self.gate
        self.experts.routed_experts = nn.Module()
        self.experts.routed_experts.bias = self.gate.bias
        self.experts.router = _Router(self.gate.bias)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> Any:
        del positions
        assert self.gate.bias is self.experts.routed_experts.bias
        assert self.gate.bias is self.experts.router.bias
        return input_ids.float()[:, None] + self.experts.router.bias[None, :]


class _CausalLMOf(nn.Module):
    """A vLLM-style *ForCausalLM around `model`: its forward runs the decoder."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> Any:
        return self.model(input_ids, positions)


def test_forward_binds_weights_held_outside_the_module_tree() -> None:
    wrapper = _CausalLMOf(_BackboneWithRouter())
    original = wrapper.model.gate.bias
    exportable = object.__new__(universal_adapter.UniversalVllmExportableLLM)
    exportable._model = wrapper
    exportable._vllm_config = None
    exportable._export_config = SimpleNamespace(dtype="bf16", max_num_seqs=1)
    controls = {
        name: torch.zeros(1, dtype=torch.int32)
        for name in ("kv_lens", "block_tables", "query_start_loc", "req_dist")
    }
    for step in (1.0, 2.0):
        bias = torch.arange(4, dtype=torch.float32) + step
        _, hidden = exportable.forward(
            {"model.gate.bias": bias},
            [],
            input_ids=torch.tensor([10, 20]),
            positions=torch.tensor([0, 1]),
            **controls,
        )
        # Every holder reads the bound weight, and repeated forward calls
        # (probe pass + bucket lowering) leave the shared parameter intact.
        assert torch.equal(hidden, torch.tensor([[10.0], [20.0]]) + bias)
        assert wrapper.model.gate.bias is original
        assert wrapper.model.experts.routed_experts.bias is original
        assert wrapper.model.experts.router.bias is original
        assert "bias" in wrapper.model.gate._parameters
    assert torch.equal(original, torch.zeros(4))


@pytest.mark.parametrize(
    "max_num_seqs,expected",
    [
        (512, (8, 16, 32, 64, 128, 256, 512)),
        (300, (8, 16, 32, 64, 128, 256, 300)),
        (8, (8,)),
        (4, (4,)),
    ],
)
def test_default_req_buckets_pad_like_the_vllm_runner(
    max_num_seqs: int, expected: tuple[int, ...]
) -> None:
    assert universal_adapter.default_req_buckets(max_num_seqs) == expected


def test_uniform_per_logit_is_in_range_and_depends_only_on_the_row() -> None:
    uniform = torch.tensor([0.1, 0.5, 0.9, 0.5])
    u = sampling.uniform_per_logit(uniform, 1000)
    assert u.shape == (4, 1000) and u.dtype == torch.float32
    assert bool((u > 0).all()) and bool((u < 1).all())
    assert torch.equal(u[1], u[3])  # same seed, same values
    assert not torch.equal(u[0], u[1])
    alone = sampling.uniform_per_logit(uniform[2:3], 1000)
    assert torch.equal(alone[0], u[2])  # batch-invariant
    assert abs(float(u.mean()) - 0.5) < 0.02


def _sample_frequencies(sample, logits_row, rows=20000, **params):
    torch.manual_seed(0)
    logits = logits_row.expand(rows, -1).contiguous()
    uniform = torch.rand(rows)
    tokens = sample(logits, uniform=uniform, **params).squeeze(-1)
    return torch.bincount(tokens, minlength=logits.shape[-1]).float() / rows


def test_temperature_and_stochastic_samplers_follow_the_softmax() -> None:
    logits_row = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0, -3.0]])
    rows = 20000
    temp = torch.full((rows,), 0.7)
    expected = torch.softmax(logits_row[0] / 0.7, dim=-1)
    freq = _sample_frequencies(
        lambda logits, uniform, **p: sampling.temperature_tokens(logits, temp, uniform),
        logits_row,
        rows,
    )
    assert torch.allclose(freq, expected, atol=0.015), (freq, expected)
    no_k = torch.zeros(rows, dtype=torch.int32)
    no_p = torch.ones(rows)
    freq = _sample_frequencies(
        lambda logits, uniform, **p: sampling.stochastic_tokens(
            logits, temp, no_k, no_p, torch.zeros(rows), uniform
        ),
        logits_row,
        rows,
    )
    assert torch.allclose(freq, expected, atol=0.015), (freq, expected)


def test_stochastic_sampler_keeps_only_the_top_k_and_top_p_tokens() -> None:
    logits_row = torch.tensor([[3.0, 2.5, 2.0, 0.0, -1.0, -2.0]])
    rows = 4000
    temp = torch.ones(rows)
    top_k = torch.full((rows,), 2, dtype=torch.int32)
    freq = _sample_frequencies(
        lambda logits, uniform, **p: sampling.stochastic_tokens(
            logits, temp, top_k, torch.ones(rows), torch.zeros(rows), uniform
        ),
        logits_row,
        rows,
    )
    assert float(freq[2:].sum()) == 0.0 and float(freq[:2].min()) > 0.2
    top_p = torch.full((rows,), 0.5)
    freq = _sample_frequencies(
        lambda logits, uniform, **p: sampling.stochastic_tokens(
            logits,
            temp,
            torch.zeros(rows, dtype=torch.int32),
            top_p,
            torch.zeros(rows),
            uniform,
        ),
        logits_row,
        rows,
    )
    # softmax([3, 2.5, 2, ...]) = [0.47, 0.29, ...]: the top-p set is tokens 0 and 1.
    assert float(freq[2:].sum()) == 0.0 and float(freq[1]) > 0.2


def test_zero_temperature_rows_take_the_argmax() -> None:
    logits = torch.tensor([[0.0, 5.0, 1.0], [4.0, 0.0, 1.0]])
    temp = torch.tensor([0.0, 0.0])
    uniform = torch.tensor([0.3, 0.8])
    assert sampling.temperature_tokens(logits, temp, uniform).squeeze(-1).tolist() == [
        1,
        0,
    ]
    tokens = sampling.stochastic_tokens(
        logits,
        temp,
        torch.tensor([1, 1], dtype=torch.int32),
        torch.ones(2),
        torch.zeros(2),
        uniform,
    )
    assert tokens.squeeze(-1).tolist() == [1, 0]


class _TinyMtpExportableLLM(_TinyTorchExportableLLM):
    """The tiny model with an MTP layer: its own `mtp.fc` among its parameters,
    the target's embedding and LM head, and one paged KV state."""

    def abstract_params(self) -> Mapping[str, api.ShapeDtypeStruct]:
        cfg = self._cfg
        return {
            **super().abstract_params(),
            "mtp.fc.weight": api.ShapeDtypeStruct(
                (2 * cfg.hidden_size, cfg.hidden_size), cfg.dtype
            ),
        }

    def mtp_abstract_states(self) -> Sequence[api.ShapeDtypeStruct]:
        cfg = self._cfg
        return [
            api.ShapeDtypeStruct(
                (cfg.num_blocks, cfg.block_size, 2 * cfg.num_kv_heads, cfg.head_dim),
                cfg.dtype,
            )
        ]

    def mtp_draft(
        self,
        weights: Mapping[str, torch.Tensor],
        kv_caches: Sequence[torch.Tensor],
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        req_dist: torch.Tensor,
        last_token_indices: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[Sequence[torch.Tensor], torch.Tensor]:
        del positions, kv_lens, block_tables, query_start_loc, req_dist
        emb = weights["model.embed_tokens.weight"][input_ids.to(torch.int64)]
        fused = torch.cat([emb, hidden_states.to(emb.dtype)], dim=-1)
        rows = torch.matmul(fused, weights["mtp.fc.weight"])[
            last_token_indices.to(torch.int64)
        ]
        logits = torch.matmul(rows, weights["lm_head.weight"])
        return list(kv_caches), logits.argmax(dim=-1).to(torch.int32).view(-1, 1)


class _ReadTracker(torch.Tensor):
    """A lowering argument that records, in `reads`, whether any op used it."""

    reads: set[int]
    arg_index: int

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        flat, _ = torch.utils._pytree.tree_flatten((args, kwargs))
        for a in flat:
            if isinstance(a, _ReadTracker):
                a.reads.add(a.arg_index)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)


def _mock_lower_reading_used_args(
    fn: Any,
    arg_specs: Sequence[api.ShapeDtypeStruct],
    *,
    donate_argnums: Sequence[int] = (),
    module_name: str | None = None,
) -> str:
    """Like `_mock_lower_torch_callable_to_mlir`, but `@main` reads only the
    arguments that `fn` used, as the traced graph of a real lowering does."""
    reads: set[int] = set()

    def tracked(*args: torch.Tensor) -> Any:
        wrapped = []
        for i, a in enumerate(args):
            t = a.as_subclass(_ReadTracker)
            t.reads, t.arg_index = reads, i
            wrapped.append(t)
        return fn(*wrapped)

    mlir = _mock_lower_torch_callable_to_mlir(
        tracked, arg_specs, donate_argnums=donate_argnums, module_name=module_name
    )
    return "\n".join(
        line
        for line in mlir.split("\n")
        if not (
            "optimization_barrier" in line
            and int(line.split("%arg")[1].split(")")[0]) not in reads
        )
    )


def _mtp_config() -> api.TextOnlyLLMExportConfig:
    return api.TextOnlyLLMExportConfig(
        model_name="tiny-torch",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        block_size=8,
        num_blocks=16,
        max_num_seqs=8,
        max_model_len=64,
        token_buckets=(8, 16),
        req_buckets=(4, 8, 16),
        emit_byte_tokenizer=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )


def _export_mtp(tmp_path: Path, model_cls: type = _TinyMtpExportableLLM) -> str:
    cfg = _mtp_config()
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_reading_used_args,
    ):
        exporter.export(model_cls(cfg), out_dir)
    return out_dir


def test_mtp_draft_follows_the_contract(tmp_path) -> None:
    out_dir = _export_mtp(tmp_path)
    meta = json.loads(Path(out_dir, "metadata.json").read_text())
    functions = meta["functions"]
    assert set(functions["draft"]) == set(functions["forward"]) == {"8", "16"}
    assert meta["serving_config"]["speculative_config"]["method"] == "mtp"

    variant = functions["draft"]["16"]
    assert variant["file_path"].endswith("draft_bucket16.mlir"), variant["file_path"]
    by_name = {i["name"]: i for i in variant["inputs"]}
    assert Path(out_dir, variant["file_path"]).is_file()
    # The forward's controls, shifted input_ids, then the last accepted rows.
    user = [i["name"] for i in variant["inputs"] if i["argument_type"] == "user_io"]
    assert user == [
        "input_ids",
        "positions",
        "kv_lens",
        "block_tables",
        "query_start_loc",
        "req_dist",
        "last_token_indices",
    ]
    assert by_name["last_token_indices"]["shape"] == [8]
    assert by_name["hidden_states"]["argument_type"] == "intermediate"
    assert by_name["hidden_states"]["shape"] == [16, 16]

    # Shared weights bind the target's slots; the MTP layer's own get new ones.
    forward_slots = {
        i["name"]: i["index"]
        for i in functions["forward"]["16"]["inputs"]
        if i["argument_type"] == "weight"
    }
    logits_slots = {
        i["name"]: i["index"]
        for i in functions["compute_logits"]["4"]["inputs"]
        if i["argument_type"] == "weight"
    }
    assert (
        by_name["model.embed_tokens.weight"]["index"]
        == forward_slots["model.embed_tokens.weight"]
    )
    assert by_name["lm_head.weight"]["index"] == logits_slots["lm_head.weight"]
    assert "mtp.fc.weight" not in forward_slots
    # mtp_draft takes the weights it reads: the shared ones, then its own.
    weights = [i["name"] for i in variant["inputs"] if i["argument_type"] == "weight"]
    assert weights == ["model.embed_tokens.weight", "lm_head.weight", "mtp.fc.weight"]
    assert by_name["mtp.fc.weight"]["index"] not in forward_slots.values()

    # The MTP KV is a donated state numbered after the target's.
    target_states = [
        i for i in functions["forward"]["16"]["inputs"] if i["argument_type"] == "state"
    ]
    mtp_state = by_name["mtp_kv_cache_layer_0"]
    assert mtp_state["buffer_donor"] is True
    assert mtp_state["index"] == len(target_states)
    draft = [o for o in variant["outputs"] if o["name"] == "draft_tokens"]
    assert draft[0]["shape"] == [8, 1] and draft[0]["dtype"] == "i32"


class _SlotMtpExportableLLM(_TinyMtpExportableLLM):
    """The tiny MTP model whose draft can run for only the first `draft_slots`
    requests, as the universal adapter's drafters do."""

    def mtp_draft(  # type: ignore[override]
        self, weights, kv_caches, *, draft_slots=None, **controls
    ):
        kvs, tokens = super().mtp_draft(weights, kv_caches, **controls)
        n = tokens.shape[0] if draft_slots is None else draft_slots
        pad = tokens.new_zeros((tokens.shape[0] - n, tokens.shape[1]))
        return kvs, torch.cat([tokens[:n], pad])


def test_draft_slot_counts_are_powers_of_two_up_to_a_buckets_requests() -> None:
    assert exporter.draft_slot_counts(16, 64) == [1, 2, 4, 8, 16]
    assert exporter.draft_slot_counts(1024, 64) == [1, 2, 4, 8, 16, 32, 64]
    assert exporter.draft_slot_counts(48, 64) == [1, 2, 4, 8, 16, 32, 48]
    assert exporter.draft_slot_counts(8, 1) == [1]


def test_a_draft_taking_draft_slots_is_one_module_branching_on_the_request_count(
    tmp_path,
) -> None:
    plain = json.loads(
        Path(_export_mtp(tmp_path / "plain"), "metadata.json").read_text()
    )["functions"]["draft"]
    out_dir = _export_mtp(tmp_path / "slots", _SlotMtpExportableLLM)
    functions = json.loads(Path(out_dir, "metadata.json").read_text())["functions"]
    # The artifact contract is unchanged: the same executables, inputs and outputs.
    assert functions["draft"] == plain
    for bucket in ("8", "16"):
        mlir = Path(out_dir, functions["draft"][bucket]["file_path"]).read_text()
        assert mlir.count('"stablehlo.case"') == 1
        assert f"_slots{max(exporter.draft_slot_counts(int(bucket), 8))}" not in mlir
        found = re.findall(r"func\.func private @branch_(\d+)\(", mlir)
        branches = sorted(int(n) for n in found)
        assert branches == exporter.draft_slot_counts(int(bucket), 8)
        # The composed `@main` keeps the donated state aliased to its output.
        main = mlir[mlir.index("func.func public @main") :].split("\n", 1)[0]
        assert "tf.aliasing_output" in main or "jax.buffer_donor" in main


class _KvSharingMtpExportableLLM(_TinyMtpExportableLLM):
    """The tiny MTP model whose draft reads the target's KV (Gemma 4's
    assistant) instead of keeping its own."""

    def mtp_state_indices(self) -> list[int]:
        return [0]


def test_a_kv_sharing_mtp_draft_takes_the_target_kv_state(tmp_path) -> None:
    out_dir = _export_mtp(tmp_path, _KvSharingMtpExportableLLM)
    functions = json.loads(Path(out_dir, "metadata.json").read_text())["functions"]
    forward_state = next(
        i for i in functions["forward"]["16"]["inputs"] if i["argument_type"] == "state"
    )
    variant = functions["draft"]["16"]
    states = [i for i in variant["inputs"] if i["argument_type"] == "state"]
    # One buffer: the forward's state, under its name and index, donated and
    # returned as the forward returns it.
    assert [(s["name"], s["index"]) for s in states] == [("kv_cache_layer_0", 0)]
    for key in ("shape", "dtype", "sharding", "buffer_donor"):
        assert states[0].get(key) == forward_state.get(key), key
    out = [o for o in variant["outputs"] if o["argument_type"] == "state"]
    assert [(o["name"], o["index"]) for o in out] == [("kv_cache_out_layer_0", 0)]


class _TappableMtpExportableLLM(_TinyMtpExportableLLM):
    """`_TinyMtpExportableLLM` whose forward and draft run modules a debug tap
    can hook: the target's `final` and the draft's `fc_act`, which the chain
    would call once per draft."""

    def __init__(self, cfg: api.TextOnlyLLMExportConfig) -> None:
        super().__init__(cfg)
        self.model = nn.Module()
        self.model.final = nn.Tanh()
        draft = nn.Module()
        draft.model = nn.Module()
        draft.model.fc_act = nn.Tanh()
        object.__setattr__(self.model, universal_adapter.MTP_DRAFT_ATTR, draft)

    def forward(self, weights, kv_caches, **controls):  # type: ignore[override]
        kvs, hidden = super().forward(weights, kv_caches, **controls)
        return kvs, self.model.final(hidden)

    def mtp_draft(self, weights, kv_caches, **controls):  # type: ignore[override]
        draft = getattr(self.model, universal_adapter.MTP_DRAFT_ATTR)
        hidden = draft.model.fc_act(controls.pop("hidden_states"))
        draft.model.fc_act(hidden)
        return super().mtp_draft(weights, kv_caches, hidden_states=hidden, **controls)


def test_debug_taps_export_tapped_variants_under_assets_extra(tmp_path) -> None:
    out_dir = str(tmp_path / "exported")
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_reading_used_args,
    ):
        exporter.export(
            _TappableMtpExportableLLM(_mtp_config()),
            out_dir,
            debug_taps=["final", "mtp.fc_*"],
        )
    manifest = json.loads(Path(out_dir, "assets.extra/debug/taps.json").read_text())
    functions = manifest["functions"]
    # The smallest token bucket only, after the serving variant's own results:
    # the forward's one state and hidden_states, the draft's state and drafts.
    forward = functions["forward"]["8"]
    assert set(functions["forward"]) == set(functions["draft"]) == {"8"}
    assert forward["num_outputs"] == 2
    assert forward["taps"] == [
        {"name": "final", "output_index": 2, "shape": [8, 16], "dtype": "bf16"}
    ]
    assert Path(out_dir, forward["file_path"]).is_file()
    assert forward["file_path"].startswith("assets.extra/debug/")
    # A module the chain calls twice records each call.
    draft_taps = [t["name"] for t in functions["draft"]["8"]["taps"]]
    assert draft_taps == ["mtp.fc_act", "mtp.fc_act#1"]
    # The serving artifact does not name the debug modules.
    meta = Path(out_dir, "metadata.json").read_text()
    assert "assets.extra" not in meta and "_debug_" not in meta


def test_a_debug_tap_must_match_a_module(tmp_path) -> None:
    with pytest.raises(ValueError, match="matches no module"):
        exporter.export(
            _TappableMtpExportableLLM(_mtp_config()),
            str(tmp_path / "out"),
            debug_taps=["no.such.module"],
        )


def test_a_speculative_export_needs_request_buckets_for_every_verify_row(
    tmp_path,
) -> None:
    # 8 requests verifying 1 draft each run the LM head on 16 rows.
    model = _TinyMtpExportableLLM(
        dataclasses.replace(
            _TinyMtpExportableLLM(_mtp_config()).export_config, req_buckets=(4, 8)
        )
    )
    with pytest.raises(ValueError, match="16 LM-head rows"):
        exporter.export(model, str(tmp_path / "out"))


def test_a_speculative_export_needs_no_request_bucket_above_the_largest_step(
    tmp_path,
) -> None:
    # 8 requests verifying 1 draft each would be 16 rows, but a step takes at most
    # 8 tokens, so request buckets up to 8 suffice.
    cfg = dataclasses.replace(_mtp_config(), token_buckets=(8,), req_buckets=(4, 8))
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_reading_used_args,
    ):
        exporter.export(_TinyMtpExportableLLM(cfg), str(tmp_path / "out"))


def test_mtp_needs_a_model_that_drafts(tmp_path) -> None:
    with pytest.raises(ValueError, match="mtp_abstract_states"):
        _export_mtp(tmp_path, model_cls=_TinyTorchExportableLLM)


class _TinyMtpWithoutWeights(_TinyMtpExportableLLM):
    """Drafts, but its parameters have no `mtp.` layer."""

    def abstract_params(self) -> Mapping[str, api.ShapeDtypeStruct]:
        return _TinyTorchExportableLLM.abstract_params(self)


def test_mtp_needs_the_mtp_layer_among_the_parameters(tmp_path) -> None:
    with pytest.raises(ValueError, match="no 'mtp.' parameters"):
        _export_mtp(tmp_path, model_cls=_TinyMtpWithoutWeights)


@pytest.mark.parametrize("method", validator.DRAFTER_METHODS)
def test_validator_rejects_a_draft_missing_a_bucket(tmp_path, method) -> None:
    # Every drafter method holds the artifact to the same `draft` contract.
    out_dir = _export_mtp(tmp_path)
    meta_path = Path(out_dir, "metadata.json")
    meta = json.loads(meta_path.read_text())
    meta["serving_config"]["speculative_config"]["method"] = method
    meta_path.write_text(json.dumps(meta))
    validator.validate_exported_model_dir(out_dir)
    del meta["functions"]["draft"]["8"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="differ from forward buckets"):
        validator.validate_exported_model_dir(out_dir)
    del meta["functions"]["draft"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="exports no draft"):
        validator.validate_exported_model_dir(out_dir)


def test_a_row_parallel_layer_selects_its_input_slice_by_a_per_rank_constant() -> None:
    """A RowParallelLinear that splits its input picks its rank's slice in-graph."""
    from vllm.model_executor.layers.linear import RowParallelLinear

    seen: list[torch.Tensor] = []

    class Layer(RowParallelLinear):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.input_is_parallel = False
            self.bias = None
            self.skip_bias_add = False
            self.weight = nn.Parameter(torch.zeros(1))

        def forward(self, input_):  # type: ignore[override]
            assert self.input_is_parallel
            seen.append(input_)
            return input_

    model = nn.Module()
    model.down = Layer()
    with (
        mock.patch("vllm.distributed.model_parallel_is_initialized", return_value=True),
        mock.patch(
            "vllm.distributed.get_tensor_model_parallel_world_size", return_value=4
        ),
        mock.patch("vllm.distributed.get_tensor_model_parallel_rank", return_value=2),
    ):
        assert universal_adapter._patch_row_parallel_input_split(model) == 1
    # The rank is a buffer, a per-device constant, not a Python int in the trace.
    assert model.down.export_tp_rank.tolist() == [2]
    x = torch.arange(16.0).reshape(2, 8)
    model.down(x)
    torch.testing.assert_close(seen[0], x[:, 4:6])
    assert model.down.input_is_parallel is False

    # Only rank 0 adds the bias, which the trace would bake in too.
    model.down = Layer()
    model.down.bias = nn.Parameter(torch.zeros(1))
    with (
        mock.patch("vllm.distributed.model_parallel_is_initialized", return_value=True),
        mock.patch(
            "vllm.distributed.get_tensor_model_parallel_world_size", return_value=4
        ),
        mock.patch("vllm.distributed.get_tensor_model_parallel_rank", return_value=2),
        pytest.raises(NotImplementedError, match="adds a bias"),
    ):
        universal_adapter._patch_row_parallel_input_split(model)


def test_tensor_layouts_sharded_scalar_buffer() -> None:
    params = {
        "rank_scalar": SimpleNamespace(shape=(), dtype="i32", sharding="model"),
        "rank_scalar_list": SimpleNamespace(shape=(), dtype="i32", sharding=["model"]),
    }
    layouts = exporter._tensor_layouts(
        SimpleNamespace(),  # type: ignore[arg-type]
        params,
        frozenset(),
        {"data": 1, "model": 8},
    )
    for name in ("rank_scalar", "rank_scalar_list"):
        layout = layouts[name]
        assert layout.shape == [8]
        assert layout.sharding == ["model"]
        assert layout.lowered_shape == (1,)
        assert layout.reshape == ()


def test_params_read_by_forward_unions_buckets_and_case_branches() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        target_tpu="v6e",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        dtype="bfloat16",
        max_num_seqs=4,
        max_model_len=64,
        token_buckets=(4, 16),
    )
    branch_a = object()
    branch_b = object()
    model = SimpleNamespace(
        export_config=cfg,
        state_specs=lambda: [],
        forward_case_variants=lambda b: (lambda *a: a[0], [branch_a, branch_b])
        if b == 4
        else None,
    )
    params_map = {
        "lm_head.weight": api.ShapeDtypeStruct((32, 16), "bf16"),
        "w_small_a": api.ShapeDtypeStruct((16,), "bf16"),
        "w_small_b": api.ShapeDtypeStruct((16,), "bf16"),
        "w_large": api.ShapeDtypeStruct((16,), "bf16"),
        "w_unused": api.ShapeDtypeStruct((16,), "bf16"),
    }
    n_user = exporter._NUM_USER_INPUTS

    def fake_lower(target, *, bucket_size, **kwargs):
        del kwargs
        if bucket_size == 4 and target is branch_a:
            arg_idx = n_user + 0  # w_small_a
        elif bucket_size == 4 and target is branch_b:
            arg_idx = n_user + 1  # w_small_b
        else:
            arg_idx = n_user + 2  # w_large
        args = ", ".join(f"%arg{i}: tensor<i32>" for i in range(n_user + 4))
        return (
            f"module {{\n  func.func public @main({args}) -> tensor<i32> {{\n"
            f"    return %arg{arg_idx} : tensor<i32>\n  }}\n}}\n"
        )

    with mock.patch.object(
        tpu_lowering, "lower_torch_forward_to_mlir", side_effect=fake_lower
    ):
        kept = exporter._params_read_by_forward(model, params_map)  # type: ignore[arg-type]

    assert set(kept) == {"lm_head.weight", "w_small_a", "w_small_b", "w_large"}


def test_draft_hooks_intermediates_override_and_mamba_state_indices() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        target_tpu="v6e",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        dtype="bfloat16",
        max_num_seqs=4,
        max_model_len=64,
        token_buckets=(4,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )

    def mtp_draft(
        input_ids,
        positions,
        block_tables,
        kv_lens,
        query_start_loc,
        req_dist,
        last_token_indices,
        mamba_state_indices,
    ):
        return mamba_state_indices

    model = SimpleNamespace(
        export_config=cfg,
        forward_extra_outputs=lambda: [("extra_feat", 8)],
        drafter_intermediates=lambda: ("hidden_states", "extra_feat"),
        extra_user_inputs=lambda: [("mamba_state_indices", (4,)), ("ignored", (4,))],
        mtp_draft=mtp_draft,
    )
    drafter = exporter._DRAFTERS["mtp"]
    inter = exporter._draft_intermediates(model, drafter, bucket_size=4)  # type: ignore[arg-type]
    assert [name for name, _ in inter] == ["hidden_states", "extra_feat"]

    user_inputs = exporter._draft_user_inputs(model, bucket_size=4)  # type: ignore[arg-type]
    names = [name for name, _ in user_inputs]
    assert "mamba_state_indices" in names
    assert "ignored" not in names


def test_parse_xla_flag_tokens_and_compile_options_hooks(tmp_path) -> None:
    parsed = exporter._parse_xla_flag_tokens(
        [
            "--xla_tpu_foo=true",
            "--xla_tpu_bar=42",
            "--xla_tpu_flag",
            "--non_xla_ignored=1",
        ]
    )
    assert parsed == {
        "xla_tpu_foo": True,
        "xla_tpu_bar": 42,
        "xla_tpu_flag": True,
    }

    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        target_tpu="v6e",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        dtype="bfloat16",
        max_num_seqs=4,
        max_model_len=64,
        token_buckets=(4,),
        req_buckets=(4,),
        emit_byte_tokenizer=True,
    )
    model = _TinyTorchExportableLLM(cfg)
    model.compile_env = lambda: {"xla_tpu_env_flag": True}  # type: ignore[method-assign]
    model.libtpu_init_args = lambda: ["--xla_tpu_bar=7"]  # type: ignore[method-assign]
    model.device_assignment = lambda: [0, 1, 2, 3]  # type: ignore[method-assign]

    out_dir = tmp_path / "compile_hooks"
    with mock.patch.object(
        tpu_lowering,
        "lower_torch_callable_to_mlir",
        side_effect=_mock_lower_torch_callable_to_mlir,
    ):
        exporter.export(model, str(out_dir))

    meta = json.loads((out_dir / "metadata.json").read_text())
    co = meta["compile_options"]
    assert co["env_option_overrides"]["xla_tpu_env_flag"] is True
    assert co["env_option_overrides"]["xla_tpu_bar"] == 7
    assert co["device_assignment"] == [0, 1, 2, 3]


def test_export_draft_case_variants_composes_branches(tmp_path) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        target_tpu="v6e",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        dtype="bfloat16",
        max_num_seqs=4,
        max_model_len=64,
        token_buckets=(4,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )
    branch_a = object()
    branch_b = object()
    model = SimpleNamespace(
        export_config=cfg,
        mtp_abstract_states=lambda: [],
        mtp_draft=lambda *a, **kw: None,
        draft_case_variants=lambda b: (lambda *a: a[0], [branch_a, branch_b]),
    )
    drafter = exporter._DRAFTERS["mtp"]
    lowered_targets: list[Any] = []

    def fake_lower(target, **kwargs):
        del kwargs
        lowered_targets.append(target)
        return f"mlir_{len(lowered_targets)}"

    with (
        mock.patch.object(
            tpu_lowering, "lower_torch_draft_to_mlir", side_effect=fake_lower
        ),
        mock.patch.object(
            exporter,
            "_compose_case_variants",
            side_effect=lambda mlirs, sel, inputs, name: f"composed({mlirs})",
        ) as compose,
    ):
        variants = exporter._export_draft(
            model,  # type: ignore[arg-type]
            drafter,
            params_map={},
            layouts={},
            weight_slots={},
            target_dir=str(tmp_path),
            subdir="subgraphs",
            draft_weight_names=[],
            first_state_index=1,
            constants=frozenset(),
        )
    assert lowered_targets == [branch_a, branch_b]
    compose.assert_called_once()
    assert "4" in variants
    assert (
        tmp_path / "draft_bucket4.mlir"
    ).read_text() == "composed(['mlir_1', 'mlir_2'])"


def test_resolve_hf_checkpoint_dir_pulls_gcs_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulled = tmp_path / "pulled"
    pulled.mkdir()
    (pulled / "config.json").write_text("{}")
    calls: list[tuple[str, Any]] = []

    class FakeObjectStorageModel:
        def __init__(self, url: str) -> None:
            self.url = url
            self.dir = str(pulled)

        def pull_files(self, url: str, **kwargs: Any) -> None:
            calls.append((url, kwargs))

    import vllm.transformers_utils.runai_utils as runai_utils

    monkeypatch.setattr(runai_utils, "ObjectStorageModel", FakeObjectStorageModel)
    got = universal_adapter.resolve_hf_checkpoint_dir("gs://bucket/my-model/")
    assert got == str(pulled)
    assert calls and calls[0][0] == "gs://bucket/my-model/"


def test_emit_companion_files_reads_tokenizer_from_separate_dir(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen3"}')

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"version": "1.0"}')
    (tok_dir / "tokenizer_config.json").write_text('{"chat_template": "{{ prompt }}"}')

    out = tmp_path / "out"
    out.mkdir()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="org/model",
        hf_checkpoint_dir=str(ckpt),
        hf_tokenizer_dir=str(tok_dir),
    )
    sc = exporter._emit_model_companion_files(cfg, str(out))
    assert sc["tokenizer_config"] == {
        "source": {"TokenizerPath": {"path": "tokenizer.json"}}
    }
    assert sc["hf_config"] == {"path": "config.json"}
    assert sc["hf_tokenizer_config"] == {"path": "tokenizer_config.json"}
    assert sc["chat_template"] == {"path": "chat_template.jinja"}
    assert (out / "tokenizer.json").is_file()
    assert (out / "tokenizer_config.json").is_file()
    assert (out / "chat_template.jinja").read_text() == "{{ prompt }}"


def test_dp_parallelism_and_ep_composite_sharding() -> None:
    # check_supported_parallelism allows dp > 1 with pp == 1, still rejects pp > 1.
    assert universal_adapter.check_supported_parallelism(
        SimpleNamespace(data_parallel_size=8, pipeline_parallel_size=1)
    ) == (8, 1)
    with pytest.raises(NotImplementedError, match="pipeline parallel"):
        universal_adapter.check_supported_parallelism(
            SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=2)
        )

    # _mesh_sharding maps 'ep' to ['data', 'model'] for DP>1 & TP>1,
    # and 'data' for DP>1 & TP=1.
    assert exporter._mesh_sharding(
        ["ep", None, None], 3, axis_sizes={"data": 4, "model": 2}
    ) == [["data", "model"], None, None]
    assert exporter._mesh_sharding(
        ["ep", None, None], 3, axis_sizes={"data": 8, "model": 1}
    ) == ["data", None, None]
    assert exporter._mesh_sharding(
        ["ep", None, None], 3, axis_sizes={"data": 1, "model": 8}
    ) == ["model", None, None]

    # _launch_options parses both -tp and -dp.
    opts = cli._launch_options(
        ["--model", "m", "--output-dir", "/tmp/o", "-tp", "2", "-dp", "4"]
    )
    assert opts.tensor_parallel_size == 2
    assert opts.data_parallel_size == 4


def test_eagle3_speculative_config_and_aux_hidden_states() -> None:
    cfg = cli.export_speculative_config(
        {
            "method": "eagle3",
            "num_speculative_tokens": 3,
            "model": "org/eagle3-draft",
            "draft_tensor_parallel_size": 4,
        },
        tensor_parallel_size=4,
    )
    assert cfg == {"method": "mtp", "num_speculative_tokens": 3}

    draft = SimpleNamespace(model=SimpleNamespace(fc=SimpleNamespace(input_size=12288)))
    adapter = object.__new__(universal_adapter.UniversalVllmExportableLLM)
    adapter._mtp_draft = draft  # type: ignore[assignment]
    adapter._draft_model = None
    adapter._vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="eagle3")
    )
    adapter._export_config = api.TextOnlyLLMExportConfig(
        model_name="m", speculative_config=cfg
    )
    assert adapter.drafter_intermediates() == ("aux_hidden_states",)
    assert adapter.forward_extra_outputs() == [("aux_hidden_states", 12288)]
