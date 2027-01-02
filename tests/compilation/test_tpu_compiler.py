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

import ast
import contextlib
import importlib
import importlib.util
import operator
import os
import re
import weakref
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import fx
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.source import ConstantSource
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv, free_symbols
from vllm.compilation.piecewise_backend import create_concrete_args
from vllm.config.utils import Range

from tests.compilation.test_graph_fingerprint import (
    _trace_all_reduce_graph,
    install_group_stand_ins,
)
from vllm_torchtpu.compilation import tpu_compiler as tpu_compiler_module
from vllm_torchtpu.compilation.tpu_compiler import _iter_runtime_cache_key_files
from vllm_torchtpu.env_override import _TPU_VMEM_BYTES_PER_TENSOR_CORE
from vllm_torchtpu.tpu_info import get_num_chips


@pytest.fixture
def group_stand_ins(monkeypatch):
    return install_group_stand_ins(monkeypatch)


def _install_fake_backend(monkeypatch):
    """Swap `_tpu_backend` and `_deserialize_entry` as a matched pair."""
    import threading

    from vllm_torchtpu.compilation import tpu_compiler

    compiled = []
    replayed = []
    state = {"serializable": True}
    local_tag = threading.local()

    class Compiled:
        def __init__(self, tag):
            self.tag = tag

        def __call__(self, *args):
            return (self.tag,)

        def serialize(self):
            return f"entry-from-rank-{self.tag}"

    def set_tag(tag):
        local_tag.value = tag

    def backend(graph, example_inputs):
        tag = getattr(local_tag, "value", 0)
        compiled.append(tag)
        if not state["serializable"]:
            return lambda *args: (tag,)
        return Compiled(tag)

    def deserialize(entry):
        replayed.append(entry)
        return lambda *args: (entry,)

    monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
    monkeypatch.setattr(tpu_compiler, "_deserialize_entry", deserialize)
    return SimpleNamespace(
        compiled=compiled, replayed=replayed, state=state, set_tag=set_tag
    )


@pytest.fixture
def fake_backend(monkeypatch):
    return _install_fake_backend(monkeypatch)


@pytest.fixture
def hashed_factors(monkeypatch) -> list:
    """The factors each `compute_tpu_compilation_hash` call hashes, in call
    order."""
    hashed = []
    real_dumps = tpu_compiler_module.json.dumps

    def recording_dumps(obj, **kwargs):
        hashed.append(obj)
        return real_dumps(obj, **kwargs)

    monkeypatch.setattr(
        tpu_compiler_module, "json", SimpleNamespace(dumps=recording_dumps)
    )
    return hashed


def _runtime_hashed_files() -> tuple[Path, set[str]]:
    """The source root and the files under it that the runtime cache key
    hashes, relative to that root."""
    from vllm_torchtpu.compilation import tpu_compiler

    source_root = Path(tpu_compiler.__file__).resolve().parents[2]
    hashed = {
        path.relative_to(source_root).as_posix()
        for path in tpu_compiler._iter_runtime_cache_key_files(source_root)
    }
    return source_root, hashed


class TestTpuCompilerCache:
    @staticmethod
    def _config(
        *,
        max_num_seqs=16,
        num_gpu_blocks=1024,
        mamba_cache_mode="none",
        prefix_match_unit=None,
        architecture="Qwen3_5MoeForCausalLM",
        kv_role=None,
        tp=1,
        dcp=1,
        lora=False,
        qwen3_5=None,
        additional_config=None,
    ):
        return SimpleNamespace(
            cache_config=SimpleNamespace(
                resolved_gpu_memory_utilization=0.9,
                num_gpu_blocks=num_gpu_blocks,
                num_gpu_blocks_override=None,
                mamba_cache_mode=mamba_cache_mode,
                mamba_block_size=3072,
                prefix_match_unit=prefix_match_unit,
            ),
            model_config=SimpleNamespace(
                max_model_len=4096,
                architecture=architecture,
                architectures=[architecture],
                # Qwen3.5-397B-A17B's text config.
                hf_text_config=SimpleNamespace(
                    num_experts=512, hidden_size=4096, num_hidden_layers=60
                ),
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=2048,
                max_num_seqs=max_num_seqs,
            ),
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                tensor_parallel_size=tp,
                decode_context_parallel_size=dcp,
                prefill_context_parallel_size=1,
            ),
            kv_transfer_config=(
                None if kv_role is None else SimpleNamespace(kv_role=kv_role)
            ),
            lora_config=SimpleNamespace() if lora else None,
            speculative_config=None,
            additional_config={
                **({} if additional_config is None else additional_config),
                **({} if qwen3_5 is None else {"qwen3_5": qwen3_5}),
            },
        )

    def test_tpu_hash_covers_derived_shapes(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            base = compute_tpu_compilation_hash(self._config())
            different_batch = compute_tpu_compilation_hash(
                self._config(max_num_seqs=32)
            )
            different_kv = compute_tpu_compilation_hash(
                self._config(num_gpu_blocks=2048)
            )
            no_kv_base = compute_tpu_compilation_hash(self._config(), include_kv=False)
            no_kv_diff = compute_tpu_compilation_hash(
                self._config(num_gpu_blocks=2048), include_kv=False
            )

        assert base != different_batch
        assert base != different_kv
        assert no_kv_base == no_kv_diff

    def test_tpu_hash_covers_vllm_kv_cache_layout(self, monkeypatch):
        """vLLM resolves HND and LBHNC to one layout (one config hash), but the
        pooled GDN op reads the raw value and builds a different program."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        def layout_hash(value):
            if value is None:
                monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
            else:
                monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", value)
            return compute_tpu_compilation_hash(self._config())

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            hashes = {layout_hash(v) for v in (None, "HND", "LBHNC")}
        assert len(hashes) == 3

    def test_tpu_hash_covers_gdn_prefill_checkpoint_gate_only(self):
        """The hash follows prefill_checkpoint_enabled, not its raw inputs."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            disabled = compute_tpu_compilation_hash(self._config())
            enabled = compute_tpu_compilation_hash(
                self._config(mamba_cache_mode="align")
            )
            enabled_block_unit = compute_tpu_compilation_hash(
                self._config(mamba_cache_mode="align", prefix_match_unit=3072)
            )
            disabled_fine_unit = compute_tpu_compilation_hash(
                self._config(mamba_cache_mode="align", prefix_match_unit=1024)
            )

        assert disabled != enabled
        assert enabled == enabled_block_unit
        assert disabled_fine_unit == disabled

    def test_tpu_hash_covers_shared_features_turned_on(
        self, monkeypatch, hashed_factors
    ):
        """A feature a model directory turns on can change a graph without
        changing the config; with every feature at its default the key is
        the one main computes."""
        import dataclasses

        from vllm_torchtpu import model_features
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        @dataclasses.dataclass(frozen=True)
        class Features(model_features.SharedFeatures):
            graph_feature: bool = False
            neutral_feature: bool = dataclasses.field(
                default=False, metadata=model_features.GRAPH_NEUTRAL
            )

        monkeypatch.setattr(model_features, "SharedFeatures", Features)
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            monkeypatch.setattr(model_features, "_current", Features())
            default = compute_tpu_compilation_hash(self._config())
            monkeypatch.setattr(
                model_features, "_current", Features(graph_feature=True)
            )
            turned_on = compute_tpu_compilation_hash(self._config())
            monkeypatch.setattr(
                model_features, "_current", Features(neutral_feature=True)
            )
            neutral_on = compute_tpu_compilation_hash(self._config())
            monkeypatch.setattr(
                model_features,
                "_current",
                Features(graph_feature=True, neutral_feature=True),
            )
            both_on = compute_tpu_compilation_hash(self._config())

        default_factors, turned_on_factors, neutral_factors, both_factors = (
            hashed_factors
        )
        # All features at their defaults: no key at all, as on main.
        assert "model_features" not in default_factors
        assert turned_on_factors["model_features"] == {"graph_feature": True}
        assert turned_on != default
        # A graph-neutral feature never enters the key.
        assert "model_features" not in neutral_factors
        assert neutral_on == default
        assert both_factors["model_features"] == {"graph_feature": True}
        assert both_on == turned_on

    def test_tpu_hash_covers_rope_in_graph(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            default_off = compute_tpu_compilation_hash(
                self._config(additional_config={})
            )
            explicit_off = compute_tpu_compilation_hash(
                self._config(additional_config={"tpu_rope_in_graph": False})
            )
            opted_in = compute_tpu_compilation_hash(
                self._config(additional_config={"tpu_rope_in_graph": True})
            )

        assert default_off == explicit_off
        assert default_off != opted_in

    def test_tpu_hash_covers_the_qwen3_5_fused_kernel_decision(self, monkeypatch):
        """Each Qwen3.5 attention layer decides when it is built, outside
        tracing, whether it traces the fused q/k norm + rope (the setting, or
        the default rule in models/qwen3_5/hooks.py). The model's patch hook
        registers that decision with register_compile_cache_key before the
        first compile. Two engines whose decisions differ get different keys;
        the same decision, by the rule or by the setting, gives the same key.
        Another model's hook call registers nothing, and its key never asks
        the Qwen3.5 rule."""
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

        from vllm_torchtpu import tpu_info
        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.models.qwen3_5 import hooks

        # The hook also wraps Qwen3NextAttention: undo that after the test.
        for name in ("__init__", "_project_qkv_gate"):
            monkeypatch.setattr(
                Qwen3NextAttention, name, getattr(Qwen3NextAttention, name)
            )
        monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")
        qwen3_5 = "Qwen3_5MoeForConditionalGeneration"
        # A validation entry's decode leg (TP8 + DCP4), where the rule holds.
        leg = dict(architecture=qwen3_5, kv_role="kv_consumer", tp=8, dcp=4)
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            other = self._config(architecture="LlamaForCausalLM")
            assert hooks.maybe_install_fused_qk_norm_rope(other.model_config) is False
            with patch.object(
                hooks, "fused_kernel_cache_factors", side_effect=AssertionError
            ):
                compute_tpu_compilation_hash(other)
            assert tpu_compiler._model_env_factors(other) == {}

            # A new process: the hook runs at platform activation or model
            # load, before the first compile.
            monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
            assert (
                hooks.maybe_install_fused_qk_norm_rope(self._config(**leg).model_config)
                is None
            )
            leg_by_rule = compute_tpu_compilation_hash(self._config(**leg))
            leg_set_on = compute_tpu_compilation_hash(
                self._config(**leg, qwen3_5={"fused_qk_norm_rope": True})
            )
            leg_set_off = compute_tpu_compilation_hash(
                self._config(**leg, qwen3_5={"fused_qk_norm_rope": False})
            )
            # One engine without KV transfer (as C1), where the rule does not
            # hold, by the rule and with the setting on.
            plain_by_rule = compute_tpu_compilation_hash(
                self._config(architecture=qwen3_5)
            )
            plain_set_on = compute_tpu_compilation_hash(
                self._config(architecture=qwen3_5, qwen3_5={"fused_qk_norm_rope": True})
            )
            # A second call (a retried patch) after the hash is harmless.
            hooks.maybe_install_fused_qk_norm_rope(self._config(**leg).model_config)

        assert leg_by_rule != leg_set_off
        assert plain_by_rule != plain_set_on
        assert leg_by_rule == leg_set_on
        # The factor also holds the GDN gated norm + FP8 decision, which the
        # rule turns on at this leg too.
        assert tpu_compiler._model_env_factors(self._config(**leg)) == {
            "model:qwen3_5": {"fused_gdn_norm_quant": True, "fused_qk_norm_rope": True}
        }

    def test_tpu_hash_finds_the_qwen3_5_kernels_and_bridges(self):
        """The Qwen3.5 kernels (models/qwen3_5/kernels/) and their custom-op
        bridges (models/qwen3_5/ops/) enter the key as discovered model
        directories, with no _RUNTIME_CACHE_KEY_PATHS entry."""
        root = tpu_compiler_module._source_root()
        hashed = {
            path.relative_to(root).as_posix()
            for path in _iter_runtime_cache_key_files(root)
        }
        assert {
            "vllm_torchtpu/models/qwen3_5/kernels/qk_norm_rope_gate/kernel.py",
            "vllm_torchtpu/models/qwen3_5/kernels/row_tiles.py",
            "vllm_torchtpu/models/qwen3_5/ops/fused_qk_norm_rope.py",
        } <= hashed
        assert not [
            path
            for path in tpu_compiler_module._RUNTIME_CACHE_KEY_PATHS
            if path.startswith("vllm_torchtpu/models/qwen3_5/")
        ]

    def test_tpu_hash_covers_the_fused_gdn_norm_quant_decision(self, monkeypatch):
        """The GDN output projections take the fused gated norm + FP8 kernel
        when vLLM's loader finishes the model, outside tracing
        (ops/gated_norm_quant_op.route_loaded_model), by the setting or the
        default rule in models/qwen3_5/hooks.py, which reads the KV role and
        LoRA. Among engines that differ only in the KV role, LoRA and the
        setting, two get the same key exactly when the loader routes both or
        neither, and an engine's key is the same each time it is computed.
        The GDN kernel's own patch registers the decision with
        register_compile_cache_key, without the q/k norm + rope patch."""
        from vllm.model_executor.model_loader import base_loader

        from vllm_torchtpu import tpu_info
        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.models.qwen3_5 import hooks
        from vllm_torchtpu.models.qwen3_5.ops import gated_norm_quant_op

        # The GDN patch registers the fused kernels' decisions before the
        # first compile. It also wraps vLLM's post-load processing: undo that
        # after the test.
        monkeypatch.setattr(
            base_loader,
            "process_weights_after_loading",
            base_loader.process_weights_after_loading,
        )
        monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
        monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")
        # Every GDN layer can take the kernel, so the loader routes exactly
        # when the engine's decision holds.
        monkeypatch.setattr(
            gated_norm_quant_op, "install_if_supported", lambda model, strict: 1
        )

        def engine(kv_role, lora=False, **gdn):
            # TP8 + DCP4 is a validation entry's decode leg layout. The q/k
            # decision is pinned on, so only the GDN decision can differ.
            return self._config(
                architecture="Qwen3_5MoeForConditionalGeneration",
                kv_role=kv_role,
                tp=8,
                dcp=4,
                lora=lora,
                qwen3_5={"fused_qk_norm_rope": True, **gdn},
            )

        engines = {
            # By the rule: on for the decode leg (kv_consumer); off for a
            # prefill leg (kv_producer) at the same layout, and with LoRA.
            "decode": engine("kv_consumer"),
            "prefill": engine("kv_producer"),
            "decode_lora": engine("kv_consumer", lora=True),
            # By the setting.
            "decode_set_on": engine("kv_consumer", fused_gdn_norm_quant=True),
            "decode_set_off": engine("kv_consumer", fused_gdn_norm_quant=False),
            "prefill_set_on": engine("kv_producer", fused_gdn_norm_quant=True),
        }
        assert "model:qwen3_5" not in tpu_compiler._model_env_factors(engines["decode"])
        assert (
            hooks.maybe_install_fused_gdn_norm_quant(engines["decode"].model_config)
            is None
        )
        routed, keys = {}, {}
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            for name, config in engines.items():
                monkeypatch.setattr(
                    gated_norm_quant_op, "get_current_vllm_config", lambda c=config: c
                )
                model = torch.nn.Module()
                routed[name] = gated_norm_quant_op.route_loaded_model(model) > 0
                keys[name] = compute_tpu_compilation_hash(config)
                assert compute_tpu_compilation_hash(config) == keys[name]

        assert routed == {
            "decode": True,
            "prefill": False,
            "decode_lora": False,
            "decode_set_on": True,
            "decode_set_off": False,
            "prefill_set_on": True,
        }
        for a in engines:
            for b in engines:
                assert (keys[a] == keys[b]) == (routed[a] == routed[b]), (a, b)
        assert tpu_compiler._model_env_factors(engines["decode"])["model:qwen3_5"] == {
            "fused_gdn_norm_quant": True,
            "fused_qk_norm_rope": True,
        }

    @pytest.mark.parametrize("gdn_first", [False, True], ids=["qk_first", "gdn_first"])
    def test_both_qwen3_5_patches_register_one_factor(self, monkeypatch, gdn_first):
        """The q/k norm + rope patch and the GDN patch both register
        hooks.fused_kernel_cache_factors under "qwen3_5". Run in one process
        in either order, the second registration is a no-op, even after the
        hash, and the key holds both kernels' decisions."""
        from vllm.model_executor.model_loader import base_loader
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

        from vllm_torchtpu import tpu_info
        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.models.qwen3_5 import hooks

        # Both patches wrap something process-wide: undo that after the test.
        for name in ("__init__", "_project_qkv_gate"):
            monkeypatch.setattr(
                Qwen3NextAttention, name, getattr(Qwen3NextAttention, name)
            )
        monkeypatch.setattr(
            base_loader,
            "process_weights_after_loading",
            base_loader.process_weights_after_loading,
        )
        monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
        monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")
        # A validation entry's decode leg (TP8 + DCP4), where both rules hold.
        config = self._config(
            architecture="Qwen3_5MoeForConditionalGeneration",
            kv_role="kv_consumer",
            tp=8,
            dcp=4,
        )
        patches = [
            hooks.maybe_install_fused_qk_norm_rope,
            hooks.maybe_install_fused_gdn_norm_quant,
        ]
        if gdn_first:
            patches.reverse()

        assert patches[0](config.model_config) is None
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            key = compute_tpu_compilation_hash(config)
            assert patches[1](config.model_config) is None
            assert compute_tpu_compilation_hash(config) == key

        assert tpu_compiler._MODEL_ENV_FACTORS["qwen3_5"] is (
            hooks.fused_kernel_cache_factors
        )
        assert tpu_compiler._model_env_factors(config)["model:qwen3_5"] == {
            "fused_gdn_norm_quant": True,
            "fused_qk_norm_rope": True,
        }

    def test_tpu_hash_covers_the_quantize_scale_form(self, monkeypatch):
        """The reciprocal-scale flag changes the traced quantize graph without
        changing the config, so an executable traced with one value must not
        be found under the other's key. Like a shared feature, the flag is a
        factor only when on: with it off the key is the one computed without
        the flag."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.kernels.quantized_matmul import util

        hashed = []
        real_dumps = tpu_compiler_module.json.dumps

        def recording_dumps(obj, **kwargs):
            hashed.append(obj)
            return real_dumps(obj, **kwargs)

        monkeypatch.setattr(
            tpu_compiler_module, "json", SimpleNamespace(dumps=recording_dumps)
        )
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            monkeypatch.setattr(util, "RECIPROCAL_SCALE", False)
            division = compute_tpu_compilation_hash(self._config())
            monkeypatch.setattr(util, "RECIPROCAL_SCALE", True)
            reciprocal = compute_tpu_compilation_hash(self._config())

        division_factors, reciprocal_factors = hashed
        assert "quantize_reciprocal_scale" not in division_factors
        assert reciprocal_factors["quantize_reciprocal_scale"] is True
        assert division != reciprocal

    def test_tpu_hash_covers_the_few_token_moe_row_cap(self, monkeypatch):
        """A model rule arms the few-token MoE kernel's row cap at weight load
        without changing the config, and the fused MoE op is built with that
        cap, so a program traced under one cap must not be found under
        another's key. Off, the cap is no factor, so a model that leaves the
        kernel off keeps the key it has without it."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.layers.core import fused_moe_gmm

        hashed = []
        real_dumps = tpu_compiler_module.json.dumps

        def recording_dumps(obj, **kwargs):
            hashed.append(obj)
            return real_dumps(obj, **kwargs)

        monkeypatch.setattr(
            tpu_compiler_module, "json", SimpleNamespace(dumps=recording_dumps)
        )

        def key(cap):
            monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", cap)
            return compute_tpu_compilation_hash(self._config())

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            off, armed, other = key(0), key(448), key(256)
            assert len({off, armed, other}) == 3
            assert key(448) == armed
        assert "moe_lowtok_max_tokens" not in hashed[0]
        assert [h["moe_lowtok_max_tokens"] for h in hashed[1:]] == [448, 256, 448]

    def test_tpu_hash_covers_the_grouped_matmul_schedule(self, monkeypatch):
        """A model rule sets the MoE ops' grouped matmul schedule (the rhs
        stream, the tuned tiles and rhs-scale hoist) at load without
        changing the config, and each part changes the traced program, so
        every setting has its own key. Off, the schedule is no factor, so a
        model that leaves it off keeps the key it has without it."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.layers.core import fused_moe_gmm

        hashed = []
        real_dumps = tpu_compiler_module.json.dumps

        def recording_dumps(obj, **kwargs):
            hashed.append(obj)
            return real_dumps(obj, **kwargs)

        monkeypatch.setattr(
            tpu_compiler_module, "json", SimpleNamespace(dumps=recording_dumps)
        )

        def key(rhs_stream, tuned_fp8_moe):
            schedule = fused_moe_gmm.GmmFp8MoeSchedule(rhs_stream, tuned_fp8_moe)
            monkeypatch.setattr(fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", schedule)
            return compute_tpu_compilation_hash(self._config())

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            keys = {(s, t): key(s, t) for s in (False, True) for t in (False, True)}
            assert len(set(keys.values())) == 4
            assert key(True, False) == keys[(True, False)]
        assert "moe_gmm_fp8_schedule" not in hashed[0]
        assert [h["moe_gmm_fp8_schedule"] for h in hashed[1:4]] == [
            {"rhs_stream": False, "tuned_fp8_moe": True},
            {"rhs_stream": True, "tuned_fp8_moe": False},
            {"rhs_stream": True, "tuned_fp8_moe": True},
        ]

    def test_tpu_hash_covers_plugin_compile_env(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"ONEHOT_MOE_PERMUTE_THRESHOLD": "0"}):
                disabled = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"ONEHOT_MOE_PERMUTE_THRESHOLD": "4096"}):
                enabled = compute_tpu_compilation_hash(self._config())

        assert disabled != enabled

    def test_tpu_hash_ignores_the_phased_profiler_switch(self):
        """Selecting a profiler must not bust the compile cache: otherwise a
        profiled run recompiles everything, and so does the next plain one."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"USE_PHASED_PROFILER": "false"}):
                unprofiled = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"USE_PHASED_PROFILER": "true"}):
                phased = compute_tpu_compilation_hash(self._config())

        assert unprofiled == phased

    def test_tpu_hash_ignores_the_raiden_advertise_host(self):
        """The advertised host is the pod IP: hashing it gives every pod its
        own compile cache, so a cache restored from an earlier pod misses."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"TPU_RAIDEN_ADVERTISE_HOST": "10.0.0.1"}):
                first_pod = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"TPU_RAIDEN_ADVERTISE_HOST": "10.0.0.2"}):
                second_pod = compute_tpu_compilation_hash(self._config())

        assert first_pod == second_pod

    def test_tpu_hash_covers_the_ep_device_placement(self):
        """A fused EP MoE program has the EP placement compiled in, so a start
        whose EP ranks sit on other devices must not load it."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.distributed import ep_mesh

        ranks = tuple(range(16))
        # Two 8-chip hosts; local ranks 0-7 sit on devices 0, 1, 4, 5, 6, 7, 2, 3.
        host = (0, 1, 4, 5, 6, 7, 2, 3)
        upper = tuple(d + 8 for d in host)
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(
                ep_mesh._GATHERED_DEVICE_IDS, {ranks: host + upper}, clear=True
            ):
                first = compute_tpu_compilation_hash(self._config())
                first_again = compute_tpu_compilation_hash(self._config())
            with patch.dict(
                ep_mesh._GATHERED_DEVICE_IDS, {ranks: upper + host}, clear=True
            ):
                hosts_swapped = compute_tpu_compilation_hash(self._config())

        assert first == first_again
        assert first != hosts_swapped

    def test_tpu_hash_covers_the_installed_model_all_reduce(
        self, monkeypatch, hashed_factors
    ):
        """A model all-reduce installed at load replaces vLLM's in the
        compiled programs, so the key names its class; with none installed
        the key is the one main computes."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
        from vllm_torchtpu.distributed import tpu_communicator as comm

        class _AllReduce:
            pass

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            monkeypatch.setattr(comm, "_model_all_reduce", None)
            vllm_all_reduce = compute_tpu_compilation_hash(self._config())
            monkeypatch.setattr(
                comm, "_model_all_reduce", comm._Installed(_AllReduce(), (0, 1))
            )
            installed = compute_tpu_compilation_hash(self._config())

        vllm_factors, installed_factors = hashed_factors
        assert "model_all_reduce" not in vllm_factors
        assert installed_factors["model_all_reduce"] == (
            f"{_AllReduce.__module__}.{_AllReduce.__qualname__}"
        )
        assert installed != vllm_all_reduce

    def test_tpu_hash_ignores_reload_and_tier2_cache_switches(self):
        """Reloading newly compiled executables or changing the Tier-2 cache
        name does not alter the serialized executable bytes or disk cache key."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(
                os.environ,
                {
                    "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE": "0",
                    "TORCH_TPU_TIER2_COMPILATION_CACHE": "disabled",
                },
            ):
                base = compute_tpu_compilation_hash(self._config())
            with patch.dict(
                os.environ,
                {
                    "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE": "1",
                    "TORCH_TPU_TIER2_COMPILATION_CACHE": "tpu_tier2_cache",
                },
            ):
                toggled = compute_tpu_compilation_hash(self._config())

        assert base == toggled

    def test_tpu_hash_covers_native_compile_env(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"XLA_FLAGS": "--xla_dump_to=/tmp/a"}):
                first = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"XLA_FLAGS": "--xla_dump_to=/tmp/b"}):
                second = compute_tpu_compilation_hash(self._config())

        assert first != second

    def test_tpu_hash_covers_compiler_versions(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        versions = {
            "torch-tpu": "1",
            "jax": "1",
            "jaxlib": "1",
            "libtpu": "1",
            "tokamax": "1",
        }
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch(
                "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
                side_effect=versions.get,
            ):
                base = compute_tpu_compilation_hash(self._config())

            for package in versions:
                changed_versions = {**versions, package: "2"}
                with patch(
                    "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
                    side_effect=changed_versions.get,
                ):
                    changed = compute_tpu_compilation_hash(self._config())
                assert base != changed

    @pytest.mark.parametrize(
        "libtpu_version",
        (pytest.param(None, id="no-package"), pytest.param("0.0.50", id="package")),
    )
    def test_tpu_hash_follows_custom_library_bytes_not_path(
        self, tmp_path, libtpu_version
    ):
        # JAX loads a custom TPU_LIBRARY_PATH in preference to the pip package,
        # so the hash follows that library's bytes whether or not libtpu is
        # installed, and not the path it was loaded from.
        from importlib import metadata as importlib_metadata

        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        def version(name):
            if name != "libtpu":
                return "1"
            if libtpu_version is None:
                raise importlib_metadata.PackageNotFoundError(name)
            return libtpu_version

        def compilation_hash(library):
            with (
                patch(
                    "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
                    return_value=[],
                ),
                patch(
                    "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
                    side_effect=version,
                ),
                patch.dict(os.environ, {"TPU_LIBRARY_PATH": str(library)}),
            ):
                return compute_tpu_compilation_hash(self._config())

        build_a = b"build-a" * 4096
        # A different size as well as different bytes, so the cached
        # fingerprint of the first build at this path is not reused.
        build_b = b"build-b" * 8192
        library = tmp_path / "a" / "libtpu.so"
        library.parent.mkdir()
        library.write_bytes(build_a)
        hash_a = compilation_hash(library)
        library.write_bytes(build_b)
        hash_b = compilation_hash(library)
        assert hash_a != hash_b

        # The same build mounted at another path.
        moved = tmp_path / "b" / "libtpu.so"
        moved.parent.mkdir()
        moved.write_bytes(build_b)
        assert compilation_hash(moved) == hash_b

    def test_tpu_hash_covers_effective_data_parallel_size(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"TORCH_TPU_DP_SIZE": "1"}):
                dp1 = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"TORCH_TPU_DP_SIZE": "4"}):
                dp4 = compute_tpu_compilation_hash(self._config())

        assert dp1 != dp4

    def test_tpu_hash_ignores_a_permutation_placement(self, tmp_path):
        """A permutation table permutes weights and router tables at load and
        leaves every program as it was, so a placed server reuses the cache."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        table = tmp_path / "permutation.json"
        table.write_text(
            '{"experts": 8, "shards": 2, "layers": {"3": [[7, 0, 5, 2], [1, 6, 3, 4]]}}'
        )

        def placed(value):
            with patch.dict(os.environ, {"TPU_EXPERT_PLACEMENT": value}):
                return compute_tpu_compilation_hash(self._config())

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            assert placed("") == placed(str(table))

    def test_tpu_hash_covers_a_placement_with_copy_slots(self, tmp_path):
        """Copy slots give the layers a table places more weight slots and
        bound the grouped path to their primaries, so the programs differ from
        the unplaced model's, and with the placed layers or the copy count."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        def write(name, layers, copies=1):
            # Rank 0 also holds copies of experts 1 (and 6), rank 1 of 7 (and 0).
            ranks = [[7, 0, 5, 2, 1, 6][: 4 + copies], [1, 6, 3, 4, 7, 0][: 4 + copies]]
            body = ", ".join(f'"{n}": {ranks}' for n in layers)
            path = tmp_path / name
            path.write_text(
                f'{{"experts": 8, "shards": 2, "copies_per_rank": {copies}, '
                f'"layers": {{{body}}}}}'
            )
            return str(path)

        def placed(value):
            with patch.dict(os.environ, {"TPU_EXPERT_PLACEMENT": value}):
                return compute_tpu_compilation_hash(self._config())

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            unplaced = placed("")
            copies = placed(write("copies.json", [3]))
            other_layers = placed(write("copies_more.json", [3, 4]))
            two_copies = placed(write("copies_two.json", [3], copies=2))
            assert len({unplaced, copies, other_layers, two_copies}) == 4
            # The same table in another file gives the same key.
            assert placed(write("copies_again.json", [3])) == copies

    def test_tpu_hash_covers_routing_counts_but_not_their_dir(self):
        """Counting routes adds buffers and ops to the forward; where the
        counts are written changes no program."""
        from vllm_torchtpu.additional_config_flags import MOE_ROUTING_COUNTS_DIR_KEY
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        def counted(value):
            config = self._config()
            config.additional_config = {MOE_ROUTING_COUNTS_DIR_KEY: value}
            return compute_tpu_compilation_hash(config)

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            assert counted("/tmp/counts") == counted("/data/counts") != counted("")

    def test_runtime_hash_covers_custom_op_boundaries(self):
        source_root, hashed = _runtime_hashed_files()
        custom_op_boundaries = {
            path.relative_to(source_root).as_posix()
            for path in (source_root / "vllm_torchtpu").rglob("*.py")
            # sharded_jax_op registers its ops as jax_op does.
            if re.search(r"\b(?:sharded_)?jax_op\s*\(", path.read_text())
        }
        assert custom_op_boundaries <= hashed
        assert {
            "vllm_torchtpu/gdn_pool_layout.py",
            "vllm_torchtpu/kv_cache_spec_normalizer.py",
            "vllm_torchtpu/runner/verify_prefill_stage.py",
            "vllm_torchtpu/kernels/quantized_matmul/blockwise_kernel.py",
            "vllm_torchtpu/kernels/pool_adapters.py",
            "vllm_torchtpu/layers/adapter/fused_moe_decode.py",
            "vllm_torchtpu/models/vllm/kimi_k3/collective_ops.py",
            "vllm_torchtpu/models/vllm/kimi_k3/layers.py",
        } <= hashed

    @staticmethod
    def _graph_neutral_reads(source_root: Path) -> list[str]:
        """``file:line: field`` for each attribute read of a graph-neutral
        shared feature in a file whose bytes are in the compile cache key."""
        from vllm_torchtpu import model_features

        neutral = model_features.graph_neutral_fields()
        reads = []
        for path in _iter_runtime_cache_key_files(source_root):
            rel = path.relative_to(source_root).as_posix()
            for node in ast.walk(ast.parse(path.read_text(), filename=rel)):
                if isinstance(node, ast.Attribute) and node.attr in neutral:
                    reads.append(f"{rel}:{node.lineno}: {node.attr}")
        return reads

    def test_cache_key_files_read_no_graph_neutral_field(self, tmp_path, monkeypatch):
        """A graph-neutral field stays out of the key, so no kernel, op or
        custom-op boundary (the files hashed into the key) may read it: the
        cache would replay a program built with another value."""
        import dataclasses

        from vllm_torchtpu import model_features

        source_root = Path(tpu_compiler_module.__file__).resolve().parents[2]
        assert self._graph_neutral_reads(source_root) == []

        # The guard sees such a read: a model kernel that reads a marked field.
        @dataclasses.dataclass(frozen=True)
        class Features(model_features.SharedFeatures):
            neutral_feature: bool = dataclasses.field(
                default=False, metadata=model_features.GRAPH_NEUTRAL
            )

        monkeypatch.setattr(model_features, "SharedFeatures", Features)
        kernels = tmp_path / "vllm_torchtpu" / "models" / "fake_model" / "kernels"
        kernels.mkdir(parents=True)
        (kernels / "k.py").write_text(
            "from vllm_torchtpu import model_features\n"
            "\n"
            "WIDE = model_features.current().neutral_feature\n"
        )
        assert self._graph_neutral_reads(tmp_path) == [
            "vllm_torchtpu/models/fake_model/kernels/k.py:3: neutral_feature"
        ]

    def test_runtime_hash_covers_trace2_overlap_helpers(self) -> None:
        """Hash modules only inlined on a later trace: Trace 2 of Qwen3.5
        overlap warmup, or a sequence-parallel bucket."""
        _, hashed = _runtime_hashed_files()
        assert {
            "vllm_torchtpu/distributed/collectives.py",
            "vllm_torchtpu/layers/adapter/dense_sequence_parallel.py",
            "vllm_torchtpu/distributed/sequence_parallel.py",
            "vllm_torchtpu/models/vllm/qwen3_next_patch.py",
        } <= hashed

    def test_serving_only_kv_knobs_stay_out_of_the_compile_cache_key(self):
        """Serving-time knobs must stay out of the compile-cache key.

        Every `envs.py` entry not in `_TPU_COMPILE_ENV_IGNORED` is hashed, so
        a knob added there recompiles the world once on upgrade and again
        every time an operator retunes it.
        """
        from vllm_torchtpu.compilation.tpu_compiler import (
            _TPU_COMPILE_ENV_IGNORED,
            _tpu_compile_env_factors,
        )

        serving_only = {
            "TPU_KV_RESHARD_TRANSPORT",
            "TPU_KV_TRANSFER_PORT",
            "TPU_P2P_WAIT_PULL_TIMEOUT",
            "TPU_RAIDEN_INLINE_LOAD",
            "TPU_RAIDEN_POOL_STAGING_LEASES",
            "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
            "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
            "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
            "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
            "TPU_RAIDEN_TRANSFER_STREAMS",
            "TPU_RAIDEN_ADVERTISE_HOST",
            "TPU_RAIDEN_RESHARD_PORT_BASE",
            "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
            "DEBUG_TPU_LOCAL_RANK_OFFSET",
            "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK",
            "RAIDEN_DISABLE_SINGLETON_WORKER",
            "RAIDEN_SHM_KEY",
            "RAIDEN_STORAGE_CAPACITY_GB",
            "RAIDEN_STORAGE_PATH",
            "RAIDEN_STORAGE_PROPERTIES",
            "RAIDEN_STORAGE_TYPE",
            "SPEC_WARMUP",
            "TORCH_TPU_BASE_PORT",
            "TORCH_TPU_MP_RENDEZVOUS_PORT",
            "TPU_LOCAL_RANK_OFFSET",
            "TPU_SHARDED_LOAD_SYNC_EVERY",
            "RUNAI_STREAMER_MEMORY_LIMIT",
            "OPENCV_FFMPEG_THREADS",
            "VLLM_TPU_ONE_PASS_VIDEO_DECODE",
            "VLLM_TPU_DEBUG_PCP_LAYOUT",
            "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
            "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
            "TPU_LIBRARY_PATH",
            "TPU_VISIBLE_DEVICE_PATHS",
            "LWS_WORKER_INDEX",
            "LWS_LEADER_ADDRESS",
            "TPU_WORKER_HOSTNAMES",
        }

        assert serving_only <= _TPU_COMPILE_ENV_IGNORED
        assert not serving_only & set(_tpu_compile_env_factors())

    def test_every_registry_entry_is_hashed_or_deliberately_ignored(self):
        """The two sets must partition the registry, so a new entry forces a
        deliberate hash-or-ignore choice, and a stale exemption cannot sit
        waiting for a later knob to reuse its name."""
        from vllm_torchtpu import envs
        from vllm_torchtpu.compilation.tpu_compiler import (
            _TPU_COMPILE_ENV_IGNORED,
            _tpu_compile_env_factors,
        )

        registry = set(envs.environment_variables)
        stale = _TPU_COMPILE_ENV_IGNORED - registry
        assert not stale, f"ignored but no longer in envs.py: {sorted(stale)}"
        assert set(_tpu_compile_env_factors()) | _TPU_COMPILE_ENV_IGNORED == registry

    def test_aot_hash_includes_tpu_compiler_hash(self):
        from vllm.compilation import caching

        from vllm_torchtpu import _patch_vllm_aot_compile_cache_key

        def upstream_factors(_):
            return ["upstream"]

        with patch.object(caching, "aot_compile_hash_factors", upstream_factors):
            _patch_vllm_aot_compile_cache_key()
            with patch(
                "vllm_torchtpu.compilation.tpu_compiler.compute_tpu_compilation_hash",
                return_value="tpu",
            ):
                factors = caching.aot_compile_hash_factors(self._config())

        assert factors == ["upstream", "tpu"]

    @staticmethod
    def _sc_offload_flags() -> list[str]:
        return [
            token
            for token in os.environ.get("LIBTPU_INIT_ARGS", "").split()
            if "offload_min_size_in_bytes" in token
        ]

    @pytest.mark.parametrize(
        "value,expected_threshold",
        [
            ("12345", 12345),
            ("auto", _TPU_VMEM_BYTES_PER_TENSOR_CORE["v6e"]),
            ("", _TPU_VMEM_BYTES_PER_TENSOR_CORE["v6e"]),
            ("0", None),
        ],
    )
    def test_env_override_sc_offload_threshold(self, value, expected_threshold):
        """An explicit value is used as given, unset/empty/auto resolves
        from the chip family, and 0 sets no flag at all."""
        env_mock = {
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": value,
            "TPU_ACCELERATOR_TYPE": "v6e-8",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            expected = (
                []
                if expected_threshold is None
                else [
                    f"--xla_tpu_sparse_core_{op}_offload_min_size_in_bytes="
                    f"{expected_threshold}"
                    for op in ("all_reduce", "all_gather")
                ]
            )
            assert self._sc_offload_flags() == expected

    @pytest.mark.parametrize("value", ["banana", "-1"])
    def test_env_override_sc_offload_bad_value_raises(self, value):
        """A value that is not "auto" or a non-negative integer stops the
        package import with an error that names the variable, rather than
        silently running without the SC-offload flag."""
        env_mock = {
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": value,
            "TPU_ACCELERATOR_TYPE": "v6e-8",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            with pytest.raises(
                ValueError, match="SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES"
            ):
                importlib.reload(vllm_torchtpu.env_override)

    def test_experimental_libtpu_init_args_lists_the_flags_libtpu_will_read(self):
        """The user's flags, env_override's defaults, and flags set later."""
        env_mock = {
            "LIBTPU_INIT_ARGS": "--xla_user_flag=1 --tpu_user_flag",
            "TPU_ACCELERATOR_TYPE": "v6e-8",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)
            vllm_torchtpu.env_override.set_libtpu_flag_default("--xla_later", "2")

            args = vllm_torchtpu.env_override.experimental_libtpu_init_args()
            assert {
                "--xla_user_flag=1",
                "--tpu_user_flag",
                "--xla_tpu_use_dynamic_smem_negotiation=true",
                "--xla_later=2",
            } <= set(args)
            assert args == os.environ["LIBTPU_INIT_ARGS"].split()

    def test_envs_module_imports_only_the_standard_library(self):
        """env_override.py imports envs while the package's own __init__ is
        still running, which is only safe while envs.py depends on nothing
        in this package."""
        import ast
        import sys

        import vllm_torchtpu.envs

        tree = ast.parse(Path(vllm_torchtpu.envs.__file__).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        assert imported <= sys.stdlib_module_names, (
            f"envs.py imports non-stdlib modules: "
            f"{sorted(imported - sys.stdlib_module_names)}"
        )

    def test_env_override_disables_breakable_cudagraph(self):
        """Verify that the TPU plugin always disables breakable cudagraph."""
        with patch.dict(os.environ, {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1"}):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"

    def test_tpu_compilation_handle_serialization(self):
        """Round-trip the artifact payload TpuCompilerAdaptor.compile writes."""
        import pickle

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilationHandle

        handle = TpuCompilationHandle(
            key="test_key_123",
            entry="mock_entry",
            signature=(("torch.int32", (16,)),),
            was_wrapped=True,
        )
        loaded = pickle.loads(pickle.dumps(handle))
        assert isinstance(loaded, TpuCompilationHandle)
        assert loaded.key == "test_key_123"
        assert loaded.entry == "mock_entry"
        assert loaded.signature == (("torch.int32", (16,)),)
        assert loaded.was_wrapped is True

    def test_replay_refuses_artifacts_it_cannot_vouch_for(self, tmp_path):
        """Stale or damaged artifacts recompile instead of being replayed.

        The older format stored a bare executable picked off a shared list by
        index, with nothing tying it to the graph it was saved under, so
        replaying one can run the wrong program. Restoring such a pickle leaves
        `entry` at its class default of None, and it is refused on that basis.
        """
        import pickle

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilationHandle,
            TpuCompilerAdaptor,
        )

        compiler = TpuCompilerAdaptor()
        path = tmp_path / "artifact"

        legacy = object.__new__(TpuCompilationHandle)
        legacy.__dict__.update(key="k", executable="mock_exe")
        assert legacy.entry is None
        path.write_bytes(pickle.dumps(legacy))
        assert compiler._replay(str(path), graph=None, was_wrapped=False) is None

        path.write_bytes(pickle.dumps({"key": "k", "executable": "mock_exe"}))
        assert compiler._replay(str(path), graph=None, was_wrapped=False) is None

        path.write_bytes(b"not a pickle")
        assert compiler._replay(str(path), graph=None, was_wrapped=False) is None

        assert (
            compiler._replay(str(tmp_path / "missing"), graph=None, was_wrapped=False)
            is None
        )

    @staticmethod
    @contextlib.contextmanager
    def _capture_vllm_info():
        import logging

        import vllm.logger  # noqa: F401

        messages: list[str] = []
        handler = logging.Handler(logging.INFO)
        handler.emit = lambda record: messages.append(record.getMessage())
        vllm_logger = logging.getLogger("vllm")
        old_level = vllm_logger.level
        old_disable = logging.root.manager.disable
        vllm_logger.addHandler(handler)
        if vllm_logger.level == logging.NOTSET or vllm_logger.level > logging.INFO:
            vllm_logger.setLevel(logging.INFO)
        logging.disable(logging.NOTSET)
        try:
            yield messages
        finally:
            vllm_logger.removeHandler(handler)
            vllm_logger.setLevel(old_level)
            logging.disable(old_disable)

    @pytest.mark.parametrize(
        ("init_cache", "disable_cache", "key"),
        [
            (False, False, "bucket_1"),
            (True, False, None),
            (True, True, "bucket_1"),
        ],
    )
    def test_compile_without_cache_skips_saving(
        self, tmp_path, fake_backend, init_cache, disable_cache, key
    ):
        """`compile` returns a runnable and `handle=None` without writing to disk
        before `initialize_cache`, when `key=None`, and when `disable_cache=True`."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        fake_backend.set_tag("compiled")
        graph = torch.fx.symbolic_trace(lambda x: x + 1)
        cache_dir = tmp_path / "cache"

        c = TpuCompilerAdaptor()
        if init_cache:
            c.initialize_cache(cache_dir=str(cache_dir), disable_cache=disable_cache)
        fn, handle = c.compile(graph, [], {}, Range(start=1, end=1), key=key)

        assert handle is None
        assert fn() == "compiled"
        assert not cache_dir.exists()
        assert fake_backend.compiled == ["compiled"]

    def test_compile_logs_and_skips_saving_when_unserializable(
        self, tmp_path, fake_backend
    ):
        """When `compile` has an active cache and the backend output has no
        `serialize`, `handle` is `None`, no artifact is written, and the log
        names the artifact path."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        fake_backend.set_tag("compiled")
        fake_backend.state["serializable"] = False
        cache_dir = tmp_path / "cache"
        artifact = cache_dir / "bucket_1"
        c = TpuCompilerAdaptor()
        c.initialize_cache(cache_dir=str(cache_dir))
        graph = torch.fx.symbolic_trace(lambda x: x + 1)

        with self._capture_vllm_info() as messages:
            fn, handle = c.compile(graph, [], {}, Range(start=1, end=1), key="bucket_1")

        assert handle is None
        assert fn() == "compiled"
        assert not artifact.exists()
        assert any(
            f"[TpuCompilerAdaptor] No serializable artifact for {artifact}; it "
            "will be recompiled on the next start" in m
            for m in messages
        )

    def test_load_self_heal_overwrites_stale_artifact(self, tmp_path, fake_backend):
        """When `load` encounters an unreadable artifact, it recompiles,
        overwrites the file so the next `load` replays from disk, and runs the
        artifact it just saved rather than the in-process result."""
        import pickle

        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilationHandle,
            TpuCompilerAdaptor,
        )

        fake_backend.set_tag("compiled")
        c = TpuCompilerAdaptor()
        c.initialize_cache(cache_dir=str(tmp_path / "cache"))
        stale = tmp_path / "cache" / "stale_bucket"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"corrupt")
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)

        healed = c.load(
            ("stale_bucket", str(stale), True), graph, [], 0, Range(start=2, end=2)
        )
        assert fake_backend.compiled == ["compiled"]
        assert fake_backend.replayed == ["entry-from-rank-compiled"]
        assert healed() == "entry-from-rank-compiled"
        with open(stale, "rb") as f:
            saved = pickle.load(f)
        assert isinstance(saved, TpuCompilationHandle)
        assert saved.entry == "entry-from-rank-compiled"

        warm = c.load(
            ("stale_bucket", str(stale), True), graph, [], 0, Range(start=2, end=2)
        )
        assert fake_backend.compiled == ["compiled"]
        assert fake_backend.replayed == ["entry-from-rank-compiled"] * 2
        assert warm() == "entry-from-rank-compiled"

    def test_load_with_disabled_cache_keeps_stale_file(self, tmp_path, fake_backend):
        """When `disable_cache=True`, `load` recompiles an unreadable artifact
        without overwriting the stale file."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        fake_backend.set_tag("compiled")
        c = TpuCompilerAdaptor()
        c.initialize_cache(cache_dir=str(tmp_path / "cache"), disable_cache=True)
        stale = tmp_path / "cache" / "stale_bucket"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"corrupt")
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)

        fn = c.load(
            ("stale_bucket", str(stale), True), graph, [], 0, Range(start=2, end=2)
        )

        assert fake_backend.compiled == ["compiled"]
        assert fake_backend.replayed == []
        assert fn() == "compiled"
        assert stale.read_bytes() == b"corrupt"

    def test_load_self_heal_logs_and_keeps_stale_file_when_unserializable(
        self, tmp_path, fake_backend
    ):
        """When `load` recompiles a stale artifact whose backend output has no
        `serialize`, it leaves the stale file untouched and logs the path."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        fake_backend.set_tag("compiled")
        fake_backend.state["serializable"] = False
        c = TpuCompilerAdaptor()
        c.initialize_cache(cache_dir=str(tmp_path / "cache"))
        stale = tmp_path / "cache" / "stale_bucket"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"corrupt")
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)

        with self._capture_vllm_info() as messages:
            fn = c.load(
                ("stale_bucket", str(stale), True), graph, [], 0, Range(start=2, end=2)
            )

        assert fn() == "compiled"
        assert stale.read_bytes() == b"corrupt"
        assert any(
            f"[TpuCompilerAdaptor] No serializable artifact for {stale}; it "
            "will be recompiled on the next start" in m
            for m in messages
        )

    def test_compiler_initialize_cache(self):
        """Verify that TpuCompilerAdaptor sets cache_dir accurately."""
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        compiler = TpuCompilerAdaptor()
        compiler.initialize_cache(cache_dir="/tmp/test_cache_dir")
        assert compiler.cache_dir == "/tmp/test_cache_dir"

    @staticmethod
    def _first_ids_per_compile(monkeypatch, *reservers, compiles=2, count=3):
        """Compile `compiles` programs with a stub backend; in each, every
        reserver asks for `count` scheduling group ids. Returns, per program,
        the first id each reserver got."""
        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        firsts = []

        def fake_backend(graph, example_inputs):
            firsts.append(tuple(reserve(count) for reserve in reservers))
            return lambda *args: args

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        compiler = TpuCompilerAdaptor()
        for _ in range(compiles):
            compiler._run_backend(None, [])
        return firsts

    def test_run_backend_restarts_scheduling_group_ids(self, monkeypatch):
        """A bucket's HLO, and so its cache key, must not depend on what the
        rank compiled before it."""
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config

        # As if this process had already traced other programs.
        config.reserve_scheduling_group_ids(5)
        firsts = self._first_ids_per_compile(
            monkeypatch, config.reserve_scheduling_group_ids
        )
        assert firsts == [(1,), (1,)]

    def test_kernels_share_one_scheduling_group_counter(self, monkeypatch):
        """Two kernels in one program (say the reference kernel and a
        per-model copy) get disjoint ids, and every program starts at 1."""
        from vllm_torchtpu.kernels import scheduling_groups
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config

        scheduling_groups.reserve_scheduling_group_ids(5)
        firsts = self._first_ids_per_compile(
            monkeypatch,
            config.reserve_scheduling_group_ids,
            scheduling_groups.reserve_scheduling_group_ids,
        )
        assert firsts == [(1, 4), (1, 4)]

    def test_streamindex_config_reexports_shared_scheduling_groups(self, monkeypatch):
        """The reference config hands out ids, slots included, from the shared
        module, so a copy importing either gets one fallback slot table."""
        from vllm_torchtpu.kernels import scheduling_groups
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config

        for name in (
            "reserve_scheduling_group_ids",
            "reset_scheduling_group_ids",
            "slot_scheduling_group_ids",
            "layer_scheduling_group_slot",
            "SLOT_ID_BASE",
            "MAX_IDS_PER_SLOT",
            "MAX_SCHEDULING_GROUP_SLOT",
        ):
            assert getattr(config, name) is getattr(scheduling_groups, name), name
        assert not hasattr(config, "_fallback_slots")

        monkeypatch.setattr(scheduling_groups, "_fallback_slots", {})
        first = config.layer_scheduling_group_slot("model.mtp.indexer")
        second = scheduling_groups.layer_scheduling_group_slot("model.norm.indexer")
        assert second == first + 1
        assert scheduling_groups._fallback_slots == {
            "model.mtp.indexer": first,
            "model.norm.indexer": second,
        }

    def test_only_scheduling_groups_defines_id_allocators(self):
        """Every kernel takes scheduling-group ids from `scheduling_groups`.

        A module that defines its own allocator (say a per-model copy of
        `streamindex_topk/config.py`) keeps a counter or slot table the
        compiler never resets, so its ids collide with the shared ones and
        depend on compile order again. Re-exporting the shared names is fine.
        """
        from vllm_torchtpu.compilation import tpu_compiler

        source_root = Path(tpu_compiler.__file__).resolve().parents[2]
        allocator_def = re.compile(
            r"^\s*def\s+(reserve_scheduling_group_ids|reset_scheduling_group_ids"
            r"|slot_scheduling_group_ids|layer_scheduling_group_slot)\b",
            re.MULTILINE,
        )
        definers = {
            path.relative_to(source_root).as_posix(): sorted(
                set(allocator_def.findall(path.read_text()))
            )
            for path in (source_root / "vllm_torchtpu").rglob("*.py")
            if allocator_def.search(path.read_text())
        }
        assert definers == {
            "vllm_torchtpu/kernels/scheduling_groups.py": [
                "layer_scheduling_group_slot",
                "reserve_scheduling_group_ids",
                "reset_scheduling_group_ids",
                "slot_scheduling_group_ids",
            ]
        }

    def test_runtime_hash_covers_model_kernel_dirs(self, tmp_path, monkeypatch):
        """Adding or editing a file in any `models/**/kernels/` or
        `models/**/ops/` directory changes the compile cache key; a model
        without one is a no-op. In kernel-iteration mode only the hot-reloaded
        module drops out."""
        from vllm_torchtpu.compilation import tpu_compiler

        repo_root = tmp_path.resolve()
        package = repo_root / "vllm_torchtpu"
        (package / "compilation").mkdir(parents=True)
        (package / "kernels").mkdir()
        (package / "kernels" / "reference.py").write_text("REF = 1\n")
        (package / "models" / "plain_model").mkdir(parents=True)
        (package / "models" / "plain_model" / "model.py").write_text("M = 1\n")
        # A plain file named like a discovered directory is not a package.
        (package / "models" / "plain_model" / "ops").write_text("not python\n")
        # compute_tpu_compilation_hash finds the source root from __file__.
        monkeypatch.setattr(
            tpu_compiler,
            "__file__",
            str(package / "compilation" / "tpu_compiler.py"),
        )

        def hashed_relpaths():
            return [
                path.relative_to(repo_root).as_posix()
                for path in tpu_compiler._iter_runtime_cache_key_files(repo_root)
            ]

        def cache_key():
            return tpu_compiler.compute_tpu_compilation_hash(self._config())

        keys = [cache_key()]
        assert not [p for p in hashed_relpaths() if "/models/" in p]

        nested = package / "models" / "vllm" / "fake_model" / "kernels" / "topk"
        nested.mkdir(parents=True)
        (nested / "config.py").write_text("TOP_K = 512\n")
        keys.append(cache_key())

        (nested / "config.py").write_text("TOP_K = 256\n")
        keys.append(cache_key())

        flat = package / "models" / "flat_model" / "kernels"
        flat.mkdir(parents=True)
        (flat / "kernel.py").write_text("K = 1\n")
        keys.append(cache_key())

        ops = package / "models" / "vllm" / "fake_model" / "ops"
        ops.mkdir(parents=True)
        (ops / "topk_op.py").write_text("OP = 1\n")
        keys.append(cache_key())

        assert len(set(keys)) == len(keys)
        relpaths = hashed_relpaths()
        assert relpaths == sorted(relpaths)
        model_files = {
            "vllm_torchtpu/models/flat_model/kernels/kernel.py",
            "vllm_torchtpu/models/vllm/fake_model/kernels/topk/config.py",
            "vllm_torchtpu/models/vllm/fake_model/ops/topk_op.py",
        }
        assert model_files <= set(relpaths)
        assert "vllm_torchtpu/models/plain_model/model.py" not in relpaths
        assert "vllm_torchtpu/models/plain_model/ops" not in relpaths

        # Kernel-iteration mode: the module listed for hot reload leaves the
        # key, every other discovered file stays.
        reloaded = "vllm_torchtpu.models.vllm.fake_model.kernels.topk.config"
        monkeypatch.setenv("TPU_KERNEL_ITER_MODE", "1")
        monkeypatch.setenv("TPU_KERNEL_RELOAD_MODULES", reloaded)
        real_find_spec = importlib.util.find_spec

        def find_spec(name, *args, **kwargs):
            if name != reloaded:
                return real_find_spec(name, *args, **kwargs)
            return SimpleNamespace(
                origin=str(repo_root / (name.replace(".", "/") + ".py"))
            )

        monkeypatch.setattr(importlib.util, "find_spec", find_spec)
        iter_relpaths = hashed_relpaths()
        assert set(relpaths) - set(iter_relpaths) == {
            "vllm_torchtpu/models/vllm/fake_model/kernels/topk/config.py"
        }
        assert model_files - set(iter_relpaths) == {
            "vllm_torchtpu/models/vllm/fake_model/kernels/topk/config.py"
        }

    @staticmethod
    def _peer_compilers(tmp_path, monkeypatch, n=2, peer_replay="1"):
        """Compilers for local ranks 0..n-1 of one host, with a fake backend
        that records which ranks really compiled. peer_replay=None leaves
        TPU_PRECOMPILE_PEER_REPLAY unset."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        if peer_replay is None:
            monkeypatch.delenv("TPU_PRECOMPILE_PEER_REPLAY", raising=False)
        else:
            monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", peer_replay)
        fb = _install_fake_backend(monkeypatch)

        def compilers():
            for rank in range(n):
                compiler = TpuCompilerAdaptor()
                compiler.initialize_cache(
                    cache_dir=str(tmp_path / "hash" / f"rank_{rank}_0" / "backbone")
                )
                compiler.rank = rank
                yield compiler

        monkeypatch.setattr(tpu_compiler, "_PEER_POLL_S", 0.01)

        def compile(compiler, graph=None):
            fb.set_tag(compiler.rank)
            if graph is None:
                graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
            return compiler.compile(
                graph, [], {}, Range(start=1, end=4096), key="artifact_bucket"
            )

        return list(compilers()), compile, fb.compiled, fb.replayed

    def test_a_peer_artifact_is_replayed_instead_of_compiled(
        self, tmp_path, monkeypatch
    ):
        """The second rank of a host replays what the first one saved, and its
        own cache entry is the same file, not a copy."""
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a)
        fn, handle = compile(b)

        assert compiled == [0]
        # Each compiling rank also reloads the artifact it saved.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        key, path, _ = handle
        assert path == os.path.join(b.cache_dir, key)
        assert os.path.samefile(path, os.path.join(a.cache_dir, key))
        assert sorted(os.listdir(tmp_path / "hash")) == ["rank_0_0", "rank_1_0"]
        assert sorted(os.listdir(b.cache_dir)) == [key, f"{key}.fp"]

    def test_a_compiled_bucket_runs_from_its_saved_artifact(
        self, tmp_path, monkeypatch
    ):
        """The compiling rank runs the runnable rebuilt from the artifact it
        saved, as replaying ranks and warm starts do, and drops the in-process
        compile result, whose device tensors would otherwise count against
        the KV budget."""
        from vllm_torchtpu.compilation import tpu_compiler

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        built = []
        real_backend = tpu_compiler._tpu_backend

        def backend(graph, example_inputs):
            result = real_backend(graph, example_inputs)
            built.append(weakref.ref(result))
            return result

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
        fn, handle = compile(a)

        assert compiled == [0]
        assert replayed == ["entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        assert handle is not None
        assert built[0]() is None

    def test_a_stale_artifact_recompiled_in_load_runs_from_the_new_one(
        self, tmp_path, monkeypatch
    ):
        """`load`'s self-heal path also runs the artifact it re-saved, not the
        in-process result, so a warm start that recompiles a stale artifact
        holds no extra HBM either."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation import tpu_compiler

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        _, handle = compile(a)
        with open(handle[1], "wb") as f:
            f.write(b"stale")

        built = []
        real_backend = tpu_compiler._tpu_backend

        def backend(graph, example_inputs):
            result = real_backend(graph, example_inputs)
            built.append(weakref.ref(result))
            return result

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
        fn = a.load(
            handle,
            torch.fx.symbolic_trace(lambda x: x * 2 + 1),
            [],
            0,
            Range(start=1, end=4096),
        )

        assert compiled == [0, 0]
        assert fn() == "entry-from-rank-0"
        assert replayed[-1] == "entry-from-rank-0"
        assert built[0]() is None

    def test_the_in_process_result_is_kept_when_the_reload_fails(
        self, tmp_path, monkeypatch
    ):
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        monkeypatch.setattr(TpuCompilerAdaptor, "_replay", lambda *args, **kw: None)
        fn, handle = compile(a)

        assert compiled == [0]
        assert fn() == 0
        assert handle is not None

    def test_nothing_is_reloaded_without_a_saved_artifact(self, tmp_path, monkeypatch):
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        monkeypatch.setattr(TpuCompilerAdaptor, "_save_handle", lambda *a, **k: False)
        fn, handle = compile(a)

        assert compiled == [0]
        assert replayed == []
        assert fn() == 0
        assert handle is None

    def test_a_peer_artifact_of_another_graph_is_not_replayed(
        self, tmp_path, monkeypatch
    ):
        """vLLM's key names a bucket, not a graph: a rank that traced
        something else, e.g. with its rank baked in, compiles its own."""
        import torch

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a, torch.fx.symbolic_trace(lambda x: x * 2 + 1))
        compile(b, torch.fx.symbolic_trace(lambda x: x * 2 + 2))

        assert compiled == [0, 1]
        # Each compiling rank also reloads the artifact it saved.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-1"]
        assert not os.path.samefile(
            os.path.join(a.cache_dir, "artifact_bucket"),
            os.path.join(b.cache_dir, "artifact_bucket"),
        )

    def test_a_rank_waits_for_the_peer_that_compiles_a_bucket(
        self, tmp_path, monkeypatch
    ):
        import threading

        import torch

        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        result = {}
        # Pre-trace on the main thread: torch.fx.symbolic_trace is not thread-safe.
        graph_a = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        graph_b = torch.fx.symbolic_trace(lambda x: x * 2 + 1)

        def waiter():
            with wait_for_peer_artifact(30.0):
                result["fn"], _ = compile(b, graph_b)

        thread = threading.Thread(target=waiter)
        thread.start()
        thread.join(0.2)
        assert thread.is_alive()
        compile(a, graph_a)
        thread.join(30.0)

        assert not thread.is_alive()
        assert compiled == [0]
        assert result["fn"]() == "entry-from-rank-0"

    def test_a_rank_compiles_itself_when_no_peer_saves_in_time(
        self, tmp_path, monkeypatch
    ):
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (_, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        with wait_for_peer_artifact(0.05):
            compile(b)
        assert compiled == [1]
        # Each compiling rank also reloads the artifact it saved.
        assert replayed == ["entry-from-rank-1"]

    def test_a_rank_stops_waiting_when_the_owner_cannot_save(
        self, tmp_path, monkeypatch
    ):
        """An owner with nothing to save leaves a marker; its waiter compiles
        the bucket at once instead of waiting out the full timeout."""
        import time

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        backend = tpu_compiler._tpu_backend
        # No serialize(): nothing the owner can hand over.
        monkeypatch.setattr(
            tpu_compiler,
            "_tpu_backend",
            lambda graph, inputs: (lambda *args: backend(graph, inputs)(*args)),
        )
        compile(a)
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))
        start = time.monotonic()
        with wait_for_peer_artifact(30.0):
            fn, _ = compile(b)
        assert time.monotonic() - start < 10.0
        assert replayed == []
        # The lazy backend compiles on the first call: b built its own.
        fn()
        assert compiled == [1]

    def test_a_rank_stops_waiting_when_the_owner_save_fails(
        self, tmp_path, monkeypatch
    ):
        """An owner whose save fails (e.g. a full disk) leaves a marker; its
        waiter compiles the bucket at once instead of waiting out the timeout."""
        import time

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        monkeypatch.setattr(
            TpuCompilerAdaptor, "_save_handle", lambda self, *args: False
        )
        _, handle = compile(a)
        assert handle is None
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))
        start = time.monotonic()
        with wait_for_peer_artifact(30.0):
            compile(b)
        assert time.monotonic() - start < 10.0
        assert compiled == [0, 1]
        assert replayed == []

    def test_a_rank_tracing_another_graph_claims_the_bucket_at_once(
        self, tmp_path, monkeypatch
    ):
        """A failed marker from another graph does not hold a waiter back:
        the waiter claims the bucket for its own graph and compiles at once."""
        import time

        import torch

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        monkeypatch.setattr(
            TpuCompilerAdaptor, "_save_handle", lambda self, *args: False
        )
        compile(a, graph=torch.fx.symbolic_trace(lambda x: x * 3 - 1))
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))
        start = time.monotonic()
        with wait_for_peer_artifact(30.0):
            compile(b)
        assert time.monotonic() - start < 10.0
        assert compiled == [0, 1]

    def test_a_marker_from_an_earlier_run_is_ignored(self, tmp_path, monkeypatch):
        """A marker older than this process does not cut the wait short."""
        import time

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        os.makedirs(a.cache_dir)
        marker = os.path.join(a.cache_dir, "artifact_bucket.failed")
        open(marker, "w").close()
        old = tpu_compiler._PROCESS_START - 3600
        os.utime(marker, (old, old))
        start = time.monotonic()
        with wait_for_peer_artifact(0.3):
            compile(b)
        assert time.monotonic() - start >= 0.3
        assert compiled == [1]

    def test_a_saved_artifact_clears_an_old_marker(self, tmp_path, monkeypatch):
        (a, _), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        os.makedirs(a.cache_dir)
        marker = os.path.join(a.cache_dir, "artifact_bucket.failed")
        open(marker, "w").close()
        compile(a)
        assert not os.path.exists(marker)
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket"))

    def test_no_peer_replay_outside_a_rank_cache_dir(self, tmp_path, monkeypatch):
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        a.initialize_cache(cache_dir=str(tmp_path / "x" / "backbone"))
        b.initialize_cache(cache_dir=str(tmp_path / "y" / "backbone"))
        compile(a)
        compile(b)
        assert compiled == [0, 1]

    @pytest.mark.parametrize("peer_replay", ["0", None])
    def test_peer_replay_off_compiles_every_rank_itself(
        self, tmp_path, monkeypatch, peer_replay
    ):
        """TPU_PRECOMPILE_PEER_REPLAY off, explicitly or by default (None): no
        peer lookup, no wait, no link, and no fingerprint recorded; each rank
        compiles and saves its own."""
        import pickle

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, peer_replay=peer_replay
        )

        def no_peer_lookup(*args, **kwargs):
            raise AssertionError("looked for a peer artifact")

        monkeypatch.setattr(TpuCompilerAdaptor, "_peer_paths", no_peer_lookup)
        monkeypatch.setattr(TpuCompilerAdaptor, "_claim", no_peer_lookup)
        monkeypatch.setattr(TpuCompilerAdaptor, "_link_artifact", no_peer_lookup)
        monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", no_peer_lookup)

        compile(a)
        with wait_for_peer_artifact(30.0):
            _, handle = compile(b)

        assert compiled == [0, 1]
        # Each compiling rank also reloads the artifact it saved.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-1"]
        key, path, _ = handle
        assert not os.path.samefile(path, os.path.join(a.cache_dir, key))
        with open(path, "rb") as f:
            assert pickle.load(f).fingerprint is None

    def test_a_peer_artifact_is_replayed_for_another_handle_of_the_same_group(
        self, tmp_path, monkeypatch, group_stand_ins
    ):
        """Ranks trace different rank-local c10d group_name strings for the
        same process group, yet replay the first rank's compiled artifact."""
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a, _trace_all_reduce_graph("1"))
        fn, handle = compile(b, _trace_all_reduce_graph("17"))

        assert compiled == [0]
        # Each compiling rank also reloads the artifact it saved.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        key, path, _ = handle
        assert a.cache_dir is not None
        assert os.path.samefile(path, os.path.join(a.cache_dir, key))

    def test_another_c10d_subgroup_compiles_its_own_artifact(
        self, tmp_path, monkeypatch, group_stand_ins
    ):
        """torch_tpu compiles a group's collective for the group's own
        devices, so a TP subgroup on other ranks must not replay the artifact
        of the first one: it fingerprints differently and compiles."""
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a, _trace_all_reduce_graph("1"))
        fn, handle = compile(b, _trace_all_reduce_graph("7"))

        assert compiled == [0, 1]
        # Each compiling rank reloads only the artifact it saved itself.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-1"]
        assert fn() == "entry-from-rank-1"
        key, path, _ = handle
        assert b.cache_dir is not None
        assert os.path.samefile(path, os.path.join(b.cache_dir, key))

    def test_a_subgroup_replays_its_own_owner_past_another_subgroups_artifact(
        self, tmp_path, monkeypatch, group_stand_ins
    ):
        """Ranks 1 and 2, of TP subgroup "7", wait while rank 0, of subgroup
        "1", compiles the bucket: they do not replay rank 0's artifact or wait
        out the timeout, one of them claims and compiles the bucket for their
        subgroup, and the other replays that one's artifact."""
        import threading
        import time

        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b, c), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=3
        )
        compile(a, _trace_all_reduce_graph("1"))
        results = {}

        # Pre-trace on the main thread: torch.fx.symbolic_trace mutates a
        # process-global CURRENT_PATCHER and is not thread-safe.
        waiter_graphs = [(r, _trace_all_reduce_graph("7")) for r in (b, c)]

        def waiter(compiler, graph):
            with wait_for_peer_artifact(30.0, run_id="test_run"):
                results[compiler.rank] = compile(compiler, graph)

        start = time.monotonic()
        threads = [
            threading.Thread(target=waiter, args=(r, g)) for r, g in waiter_graphs
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30.0)
        assert time.monotonic() - start < 10.0
        assert not any(thread.is_alive() for thread in threads)

        assert compiled[0] == 0 and len(compiled) == 2 and compiled[1] in (1, 2)
        owner = compiled[1]
        tag = f"entry-from-rank-{owner}"
        assert replayed.count("entry-from-rank-0") == 1
        assert replayed.count(tag) == 2
        for rank in (1, 2):
            fn, (key, path, _) = results[rank]
            assert fn() == tag
            owner_dir = (b, c)[owner - 1].cache_dir
            assert owner_dir is not None
            assert os.path.samefile(path, os.path.join(owner_dir, key))

    def test_subgroup_stops_waiting_when_other_subgroup_and_owner_fail(
        self, tmp_path, monkeypatch, group_stand_ins
    ):
        """When subgroup "1" leaves a failed marker and subgroup "7"'s claimant
        also cannot save, subgroup "7" waiters exit via
        `peer_artifacts.owner_failed` instead of waiting until the deadline."""
        import threading
        import time

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b, c), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=3
        )
        both_claimed = threading.Event()
        claim_lock = threading.Lock()
        claim_count = 0
        orig_claim = TpuCompilerAdaptor._claim

        def spy_claim(self, key, fingerprint, run_id):
            nonlocal claim_count
            owner = orig_claim(self, key, fingerprint, run_id)
            with claim_lock:
                claim_count += 1
                if claim_count == 2:
                    both_claimed.set()
            return owner

        def fail_save(self, *args, **kwargs):
            if self.rank != 0:
                both_claimed.wait(5.0)
            return False

        monkeypatch.setattr(TpuCompilerAdaptor, "_claim", spy_claim)
        monkeypatch.setattr(TpuCompilerAdaptor, "_save_handle", fail_save)

        compile(a, _trace_all_reduce_graph("1"))
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))

        # Pre-trace on the main thread: torch.fx.symbolic_trace is not thread-safe.
        waiter_graphs = [(r, _trace_all_reduce_graph("7")) for r in (b, c)]

        def waiter(compiler, graph):
            with wait_for_peer_artifact(30.0, run_id="test_run"):
                compile(compiler, graph)

        start = time.monotonic()
        threads = [
            threading.Thread(target=waiter, args=(r, g)) for r, g in waiter_graphs
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30.0)
        assert both_claimed.is_set()
        assert time.monotonic() - start < 10.0
        assert not any(thread.is_alive() for thread in threads)
        assert sorted(compiled) == [0, 1, 2]
        assert replayed == []

    def test_prior_run_static_claim_does_not_block_waiting_subgroup(
        self, tmp_path, monkeypatch, group_stand_ins
    ):
        """A claim under an earlier run_id naming a missing rank does not block
        a new run: one waiter of subgroup "7" compiles and the other replays."""
        import threading
        import time

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b, c), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=3
        )
        compile(a, _trace_all_reduce_graph("1"))
        wrapped7, _ = tpu_compiler._ensure_tuple_output(_trace_all_reduce_graph("7"))
        fp7 = tpu_compiler._graph_fingerprint(wrapped7)
        assert fp7 is not None
        old_dir = tmp_path / "hash" / "peer_claims" / "old_run" / "static" / "backbone"
        old_dir.mkdir(parents=True)
        old_claim = old_dir / f"artifact_bucket.{fp7}"
        old_claim.write_text("rank_9_0")

        results = {}

        # Pre-trace on the main thread: torch.fx.symbolic_trace is not thread-safe.
        waiter_graphs = [(r, _trace_all_reduce_graph("7")) for r in (b, c)]

        def waiter(compiler, graph):
            with wait_for_peer_artifact(30.0, run_id="new_run"):
                results[compiler.rank] = compile(compiler, graph)

        start = time.monotonic()
        threads = [
            threading.Thread(target=waiter, args=(r, g)) for r, g in waiter_graphs
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30.0)
        assert time.monotonic() - start < 10.0
        assert not any(thread.is_alive() for thread in threads)
        assert compiled[0] == 0 and len(compiled) == 2 and compiled[1] in (1, 2)
        owner = compiled[1]
        owner_dir = (b, c)[owner - 1].cache_dir
        assert owner_dir is not None
        expected_path = os.path.join(owner_dir, "artifact_bucket")
        new_claim = (
            tmp_path
            / "hash"
            / "peer_claims"
            / "new_run"
            / "static"
            / "backbone"
            / f"artifact_bucket.{fp7}"
        )
        assert new_claim.read_text() == f"rank_{owner}_0"
        assert old_claim.read_text() == "rank_9_0"
        tag = f"entry-from-rank-{owner}"
        assert replayed.count(tag) == 2
        for rank in (1, 2):
            fn, (_, path, _) = results[rank]
            assert fn() == tag
            assert os.path.samefile(path, expected_path)

    def test_the_third_rank_replays_the_second_ranks_artifact(
        self, tmp_path, monkeypatch, group_stand_ins
    ):
        """Ranks on groups "1", "7", "7": the third rank does not stop at the
        first rank's artifact, which is for another subgroup, and replays the
        second rank's."""
        (a, b, c), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=3
        )
        compile(a, _trace_all_reduce_graph("1"))
        compile(b, _trace_all_reduce_graph("7"))
        fn, (key, path, _) = compile(c, _trace_all_reduce_graph("7"))

        assert compiled == [0, 1]
        assert replayed == [
            "entry-from-rank-0",
            "entry-from-rank-1",
            "entry-from-rank-1",
        ]
        assert fn() == "entry-from-rank-1"
        assert b.cache_dir is not None
        assert os.path.samefile(path, os.path.join(b.cache_dir, key))

    def test_replay_from_peer_tries_later_candidates_and_honors_allowed_dirs(
        self, tmp_path, monkeypatch
    ):
        """When the first peer's artifact belongs to another graph (or is
        excluded by allowed_dirs), _replay_from_peer skips it without
        unpickling and replays a matching peer's artifact instead."""
        import pickle

        import torch

        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (r0, r1, r2, r3), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=4
        )
        other_graph = torch.fx.symbolic_trace(lambda x: x * 3 - 1)
        same_graph = torch.fx.symbolic_trace(lambda x: x + 1)

        compile(r0, graph=other_graph)
        compile(r1, graph=same_graph)

        real_load = pickle.load
        loaded_paths = []

        def spy_load(f, *a, **kw):
            loaded_paths.append(getattr(f, "name", None))
            return real_load(f, *a, **kw)

        monkeypatch.setattr(pickle, "load", spy_load)
        fn, _ = compile(r2, graph=same_graph)
        assert compiled == [0, 1]
        assert fn() == "entry-from-rank-1"
        # r0's mismatched artifact was rejected by its .fp sidecar before pickle.load.
        assert len(loaded_paths) == 1
        assert "rank_1_0" in (loaded_paths[0] or "")

        # With allowed_dirs={"rank_0_0"}, r3 ignores r1's matching artifact
        # and skips r0's non-matching artifact, so r3 compiles locally.
        with wait_for_peer_artifact(0.0, allowed_dirs={"rank_0_0"}):
            compile(r3, graph=same_graph)
        assert compiled == [0, 1, 3]
        assert replayed == [
            "entry-from-rank-0",
            "entry-from-rank-1",
            "entry-from-rank-1",
            "entry-from-rank-3",
        ]

    def test_peer_replay_sidecar_ordering_and_missing_or_stale_fp(
        self, tmp_path, monkeypatch
    ):
        """Sidecar `.fp` is written/linked before the artifact, removed when
        fingerprint is None, and missing `.fp` skips unpickling."""
        import os
        import pickle

        import torch

        from vllm_torchtpu.compilation import tpu_compiler

        (r0, r1), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=2
        )
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)

        order: list[str] = []
        orig_replace = os.replace

        def spy_replace(src, dst):
            order.append(os.path.basename(dst))
            return orig_replace(src, dst)

        monkeypatch.setattr(os, "replace", spy_replace)
        compile(r0, graph=graph)
        assert order == ["artifact_bucket.fp", "artifact_bucket"]

        order.clear()
        with tpu_compiler.wait_for_peer_artifact(0.0):
            compile(r1, graph=graph)
        assert order == ["artifact_bucket.fp", "artifact_bucket"]
        assert replayed == ["entry-from-rank-0", "entry-from-rank-0"]

        # Removing .fp causes a fresh peer to skip the artifact without unpickling.
        fp_path = tmp_path / "hash" / "rank_0_0" / "backbone" / "artifact_bucket.fp"
        fp_path.unlink()
        (tmp_path / "hash" / "rank_1_0" / "backbone" / "artifact_bucket").unlink()
        (tmp_path / "hash" / "rank_1_0" / "backbone" / "artifact_bucket.fp").unlink()
        unpickled = []
        orig_load = pickle.load
        monkeypatch.setattr(
            pickle, "load", lambda f: unpickled.append(f.name) or orig_load(f)
        )
        fp = tpu_compiler._graph_fingerprint(graph)
        assert fp is not None
        with tpu_compiler.wait_for_peer_artifact(0.0):
            assert r1._replay_from_peer("artifact_bucket", graph, False, fp) is None
        assert unpickled == []

        # _save_handle removes any stale .fp when fingerprint is None.
        fp_path.write_text("stale_fp")
        r0._save_handle(
            "artifact_bucket", str(fp_path.with_suffix("")), "e", graph, False, None
        )
        assert not fp_path.exists()

        # Hard-linked peers sharing an inode are only unpickled once if _replay refuses.
        r2 = self._peer_compilers(tmp_path, monkeypatch, n=3)[0][2]
        r0._save_handle(
            "shared_inode",
            str(tmp_path / "hash" / "rank_0_0" / "backbone" / "shared_inode"),
            "e",
            graph,
            False,
            fp,
        )
        assert r1._link_artifact(
            str(tmp_path / "hash" / "rank_0_0" / "backbone" / "shared_inode"),
            str(tmp_path / "hash" / "rank_1_0" / "backbone" / "shared_inode"),
        )
        replay_calls = []
        monkeypatch.setattr(
            r2, "_replay", lambda *args, **kwargs: replay_calls.append(args[0]) or None
        )
        with tpu_compiler.wait_for_peer_artifact(0.0):
            assert r2._replay_from_peer("shared_inode", graph, False, fp) is None
        assert len(replay_calls) == 1

        # Failed .fp replace cleans up fp_tmp instead of leaving it behind.
        def fail_fp_replace(src, dst):
            if dst.endswith(".fp"):
                raise OSError("disk full")
            return orig_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_fp_replace)
        r0._save_handle(
            "fp_cleanup",
            str(tmp_path / "hash" / "rank_0_0" / "backbone" / "fp_cleanup"),
            "e",
            graph,
            False,
            fp,
        )
        assert not list((tmp_path / "hash" / "rank_0_0" / "backbone").glob("*.tmp"))

    @pytest.mark.parametrize("peer_replay", ["1", None])
    def test_load_refuses_another_ranks_rank_dependent_artifact(
        self, tmp_path, monkeypatch, peer_replay
    ):
        """A cache written before rank salting can hold rank 0's artifact of
        a rank-dependent graph hard-linked into rank 1's dir. `load` on rank 1
        recompiles instead of serving rank 0's shard and overwrites the entry;
        rank 0 still replays its own artifact."""
        import pickle

        import torch
        import torch.distributed as dist
        from vllm.config.utils import Range

        from tests.compilation.test_rank_dependent_fingerprint import SP

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, peer_replay=peer_replay
        )
        rank = {"value": 0}
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: rank["value"])

        _, handle_a = compile(a, torch.fx.symbolic_trace(SP()))
        key, path_a, was_wrapped = handle_a
        with open(path_a, "rb") as f:
            assert pickle.load(f).fingerprint is not None
        assert b.cache_dir is not None
        os.makedirs(b.cache_dir)
        path_b = os.path.join(b.cache_dir, key)
        os.link(path_a, path_b)

        def load(compiler, path):
            return compiler.load(
                (key, path, was_wrapped),
                torch.fx.symbolic_trace(SP()),
                [],
                0,
                Range(start=1, end=4096),
            )

        rank["value"] = 0
        assert load(a, path_a)() == "entry-from-rank-0"
        assert compiled == [0]

        class Rank1Entry:
            def __call__(self, *args):
                return (1,)

            def serialize(self):
                return "entry-from-rank-1"

        rank["value"] = 1
        b.rank = 1
        monkeypatch.setattr(
            "vllm_torchtpu.compilation.tpu_compiler._tpu_backend",
            lambda graph, example_inputs: compiled.append(1) or Rank1Entry(),
        )
        replayed.clear()
        assert load(b, path_b)() == "entry-from-rank-1"
        assert compiled == [0, 1]
        # The overwrite replaced rank 1's entry, not the file it shared with
        # rank 0.
        assert not os.path.samefile(path_a, path_b)

        # Next start: each rank replays its own entry, nothing compiles.
        assert load(b, path_b)() == "entry-from-rank-1"
        rank["value"] = 0
        assert load(a, path_a)() == "entry-from-rank-0"
        assert compiled == [0, 1]
        assert replayed == [
            "entry-from-rank-1",
            "entry-from-rank-1",
            "entry-from-rank-0",
        ]

    def test_load_recompiles_a_rank_dependent_artifact_without_fingerprint(
        self, tmp_path, monkeypatch
    ):
        """An artifact saved before rank salting carries no fingerprint, so
        `load` cannot tell whose shard it holds and recompiles it."""
        import pickle

        import torch
        from vllm.config.utils import Range

        from tests.compilation.test_rank_dependent_fingerprint import SP

        (a, _), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, peer_replay=None
        )
        _, (key, path, was_wrapped) = compile(a, torch.fx.symbolic_trace(SP()))
        # `compile` runs the artifact it just saved; only `load` matters here.
        replayed.clear()
        with open(path, "rb") as f:
            payload = pickle.load(f)
        payload.fingerprint = None
        with open(path, "wb") as f:
            pickle.dump(payload, f)

        a.load(
            (key, path, was_wrapped),
            torch.fx.symbolic_trace(SP()),
            [],
            0,
            Range(start=1, end=4096),
        )
        assert compiled == [0, 0]
        # Only the recompiled artifact runs, reloaded after it is overwritten.
        assert replayed == ["entry-from-rank-0"]
        with open(path, "rb") as f:
            assert pickle.load(f).fingerprint is not None

    def test_load_replays_a_rank_dependent_graph_without_fingerprint(
        self, tmp_path, monkeypatch
    ):
        """A rank-dependent graph that cannot be fingerprinted (a rooted
        collective, an unresolved group) is never peer-replayed or stored, so
        its artifact is this rank's own: `load` replays it on every warm start
        instead of recompiling each time."""
        import pickle

        import torch
        from vllm.config.utils import Range

        from tests.compilation.test_rank_dependent_fingerprint import SP

        (a, _), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, peer_replay="1"
        )
        monkeypatch.setattr(
            "vllm_torchtpu.compilation.tpu_compiler._graph_fingerprint",
            lambda graph: None,
        )
        _, (key, path, was_wrapped) = compile(a, torch.fx.symbolic_trace(SP()))
        with open(path, "rb") as f:
            assert pickle.load(f).fingerprint is None
        replayed.clear()

        for _ in range(2):
            out = a.load(
                (key, path, was_wrapped),
                torch.fx.symbolic_trace(SP()),
                [],
                0,
                Range(start=1, end=4096),
            )
            assert out() == "entry-from-rank-0"
        assert compiled == [0]
        assert replayed == ["entry-from-rank-0", "entry-from-rank-0"]


class TestTpuArtifactStore:
    """additional_config["tpu_artifact_store"]: a bucket compiled under one
    vLLM cache directory is replayed under another, as long as what decides
    the program is the same."""

    @staticmethod
    def _setup(tmp_path, monkeypatch, peer_replay="0"):
        """`compile(...)` builds a fresh adaptor (as a new process would),
        sets its hashes through compile_factors, and compiles one bucket."""
        import torch

        from vllm_torchtpu.compilation import tpu_compiler

        fb = _install_fake_backend(monkeypatch)
        root = tmp_path / "vllm"
        monkeypatch.setenv("VLLM_CACHE_ROOT", str(root))
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", peer_replay)
        # compile_factors' TPU hash: the stub config carries it, unless a test
        # passes a real config to hash.
        real_hash = tpu_compiler.compute_tpu_compilation_hash
        monkeypatch.setattr(
            tpu_compiler,
            "compute_tpu_compilation_hash",
            lambda config: getattr(config, "tpu_hash", None) or real_hash(config),
        )

        def config(tpu_hash="tpu1", config_hash="cfg1", store=True, base=None):
            cfg = base if base is not None else SimpleNamespace(tpu_hash=tpu_hash)
            cfg.compile_factors = lambda: {"config": config_hash}
            cfg.additional_config = {"tpu_artifact_store": store}
            return cfg

        def compile(
            vllm_hash="hashA",
            graph=None,
            inputs=None,
            key="artifact_compile_range_8_8_subgraph_0",
            rank="rank_0_0",
            cache_dir=None,
            cfg=None,
            hash_it=True,
            tag=0,
            disable_cache=False,
        ):
            from vllm.config.utils import Range

            compiler = tpu_compiler.TpuCompilerAdaptor()
            compiler.initialize_cache(
                cache_dir=cache_dir
                or str(root / "torch_compile_cache" / vllm_hash / rank / "backbone"),
                disable_cache=disable_cache,
            )
            if hash_it:
                compiler.compile_factors(cfg if cfg is not None else config())
            if graph is None:
                graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
            if inputs is None:
                inputs = [torch.zeros(8, 4)]
            fb.set_tag(tag)
            fn, handle = compiler.compile(
                graph, inputs, {}, Range(start=8, end=8), key=key
            )
            return compiler, fn, handle

        return SimpleNamespace(
            compile=compile,
            config=config,
            fb=fb,
            root=root,
            store=root / "tpu_artifact_store",
        )

    def test_a_new_vllm_cache_dir_replays_from_the_store(self, tmp_path, monkeypatch):
        t = self._setup(tmp_path, monkeypatch)
        _, _, first = t.compile(vllm_hash="hashA")
        _, fn, handle = t.compile(vllm_hash="hashB")

        assert t.fb.compiled == [0]
        # The reload of the freshly compiled bucket, then the store replay.
        assert t.fb.replayed == ["entry-from-rank-0", "entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        # vLLM's new directory gets the artifact too, as the same file.
        assert os.path.samefile(handle[1], first[1])
        (entry,) = [n for n in os.listdir(t.store) if not n.endswith(".fp")]
        assert os.path.samefile(t.store / entry, first[1])

    @pytest.mark.parametrize(
        "change",
        ["tpu_hash", "config_hash", "graph", "inputs", "key"],
    )
    def test_anything_that_decides_the_program_misses_the_store(
        self, tmp_path, monkeypatch, change
    ):
        import torch

        t = self._setup(tmp_path, monkeypatch)
        t.compile(vllm_hash="hashA")
        changed = {
            "tpu_hash": {"cfg": t.config(tpu_hash="tpu2")},
            "graph": {"graph": torch.fx.symbolic_trace(lambda x: x * 3 + 1)},
            "inputs": {"inputs": [torch.zeros(16, 4)]},
            "key": {"key": "artifact_compile_range_16_16_subgraph_0"},
            # Same graph and inputs, a config value a custom op bakes in
            # (e.g. another attention soft cap or KV scale), or another
            # parallel layout: vLLM's config hash differs.
            "config_hash": {"cfg": t.config(config_hash="cfg2")},
        }[change]
        t.compile(vllm_hash="hashB", **changed)

        assert t.fb.compiled == [0, 0]

    def test_a_larger_kv_pool_misses_the_store(self, tmp_path, monkeypatch):
        """The KV extent is a literal in the program: a start that sizes more
        blocks gets a new TPU hash through compile_factors and compiles again."""
        t = self._setup(tmp_path, monkeypatch)
        monkeypatch.setattr(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            lambda repo_root: [],
        )

        def kv_config(num_gpu_blocks):
            base = TestTpuCompilerCache._config(num_gpu_blocks=num_gpu_blocks)
            return t.config(base=base)

        t.compile(vllm_hash="hashA", cfg=kv_config(1024))
        t.compile(vllm_hash="hashB", cfg=kv_config(1024))
        assert t.fb.compiled == [0]
        t.compile(vllm_hash="hashC", cfg=kv_config(2048))
        assert t.fb.compiled == [0, 0]

    def test_store_off_compiles_under_a_new_vllm_cache_dir(self, tmp_path, monkeypatch):
        t = self._setup(tmp_path, monkeypatch)
        t.compile(vllm_hash="hashA", cfg=t.config(store=False))
        t.compile(vllm_hash="hashB", cfg=t.config(store=False))

        assert t.fb.compiled == [0, 0]
        assert not t.store.exists()

    @pytest.mark.parametrize(
        "where", ["profile_cache", "custom_under_root", "torch_compile_cache_elsewhere"]
    )
    def test_only_vllms_compile_cache_uses_the_store(
        self, tmp_path, monkeypatch, where
    ):
        """The profile run compiles under <VLLM_CACHE_ROOT>/profile_cache,
        which stays off persistent storage so the free-HBM probe runs fresh;
        a cache_dir set elsewhere, even one named torch_compile_cache, is not
        under VLLM_CACHE_ROOT/torch_compile_cache. None of them may write
        into, or replay from, a store."""
        t = self._setup(tmp_path, monkeypatch)
        parent = {
            "profile_cache": t.root / "profile_cache",
            "custom_under_root": t.root / "my_cache",
            "torch_compile_cache_elsewhere": tmp_path / "data" / "torch_compile_cache",
        }[where]
        for vllm_hash in ("hashA", "hashB"):
            t.compile(cache_dir=str(parent / vllm_hash / "rank_0_0" / "backbone"))

        assert t.fb.compiled == [0, 0]
        assert not t.store.exists()
        assert not (parent.parent / "tpu_artifact_store").exists()

    def test_a_dynamic_shape_graph_does_not_use_the_store(self, tmp_path, monkeypatch):
        """Symbolic input sizes cannot be keyed (int() on a SymInt fails or
        specializes), so such a graph compiles under each vLLM directory and
        writes no store entry."""
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic,
            ShapeEnv,
            StatelessSymbolicContext,
        )

        t = self._setup(tmp_path, monkeypatch)
        mode = FakeTensorMode(shape_env=ShapeEnv())
        dynamic = mode.from_tensor(
            torch.zeros(8, 4),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
            ),
        )
        assert isinstance(dynamic.shape[0], torch.SymInt)
        t.compile(vllm_hash="hashA", inputs=[dynamic])
        t.compile(vllm_hash="hashB", inputs=[dynamic])

        assert t.fb.compiled == [0, 0]
        assert not t.store.exists()

    def test_no_store_without_compile_factors(self, tmp_path, monkeypatch):
        """compile_factors has not run, so the key would miss what lies behind
        custom ops (and the switch is unread): do not use the store at all."""
        t = self._setup(tmp_path, monkeypatch)
        t.compile(vllm_hash="hashA", hash_it=False)
        t.compile(vllm_hash="hashB", hash_it=False)

        assert t.fb.compiled == [0, 0]
        assert not t.store.exists()

    @pytest.mark.parametrize("store", [True, False])
    def test_a_disabled_compile_cache_warns_once_with_the_store_on(
        self, tmp_path, monkeypatch, store
    ):
        """vLLM can turn its compile cache off (e.g. force_disable_caches)
        after startup's VLLM_DISABLE_COMPILE_CACHE check: the store cannot
        work then, so say so instead of compiling every bucket silently."""
        from vllm_torchtpu.compilation import tpu_compiler

        warnings = []
        monkeypatch.setattr(
            tpu_compiler.logger,
            "warning_once",
            lambda msg, *args, **kwargs: warnings.append(msg),
        )
        t = self._setup(tmp_path, monkeypatch)
        t.compile(vllm_hash="hashA", cfg=t.config(store=store), disable_cache=True)
        t.compile(vllm_hash="hashB", cfg=t.config(store=store), disable_cache=True)

        assert t.fb.compiled == [0, 0]
        assert not t.store.exists()
        store_warnings = [w for w in warnings if "tpu_artifact_store" in w]
        if store:
            assert store_warnings
            assert "compile cache is disabled" in store_warnings[0]
        else:
            assert not store_warnings

    def test_compile_factors_records_the_hashes_and_the_switch(self, monkeypatch):
        from vllm_torchtpu.compilation import tpu_compiler

        monkeypatch.setattr(
            tpu_compiler, "compute_tpu_compilation_hash", lambda config: "tpu1"
        )

        def hashed(additional_config):
            compiler = tpu_compiler.TpuCompilerAdaptor()
            cfg = SimpleNamespace(
                compile_factors=lambda: {"config": "cfg1"},
                additional_config=additional_config,
            )
            assert compiler.compile_factors(cfg) == {"tpu": "tpu1"}
            return compiler

        from vllm.config.utils import hash_config

        compiler = hashed({"tpu_artifact_store": True})
        assert compiler._tpu_hash == "tpu1"
        assert compiler._config_hash == hash_config(
            SimpleNamespace(compile_factors=lambda: {"config": "cfg1"})
        )
        assert compiler._store_enabled
        assert not hashed({})._store_enabled
        assert hashed({})._config_hash is None
        assert not hashed({"tpu_artifact_store": False})._store_enabled
        with pytest.raises(ValueError, match="must be a bool"):
            hashed({"tpu_artifact_store": "true"})

    def test_the_switch_changes_no_cache_hash(self):
        from vllm_torchtpu.runner.utils import (
            HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
            TPU_ARTIFACT_STORE_KEY,
        )

        assert TPU_ARTIFACT_STORE_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    def test_a_refused_store_entry_is_compiled_and_replaced(
        self, tmp_path, monkeypatch
    ):
        t = self._setup(tmp_path, monkeypatch)
        t.compile(vllm_hash="hashA")
        (entry,) = [n for n in os.listdir(t.store) if not n.endswith(".fp")]
        # A damaged entry, as a new file: the vLLM directory keeps its own.
        os.remove(t.store / entry)
        (t.store / entry).write_bytes(b"corrupt")

        _, _, handle = t.compile(vllm_hash="hashB")
        assert t.fb.compiled == [0, 0]
        assert os.path.samefile(t.store / entry, handle[1])

        t.compile(vllm_hash="hashC")
        assert t.fb.compiled == [0, 0]

    def test_another_rank_replays_from_the_store_without_peer_replay(
        self, tmp_path, monkeypatch
    ):
        """Two ranks under one vLLM directory, peer replay off: the second
        replays the first rank's bucket through the store (the cold seed's
        store replays)."""
        t = self._setup(tmp_path, monkeypatch, peer_replay="0")
        _, _, first = t.compile(rank="rank_0_0", tag=0)
        _, fn, second = t.compile(rank="rank_1_0", tag=1)

        assert t.fb.compiled == [0]
        assert t.fb.replayed[-1] == "entry-from-rank-0"
        assert fn() == "entry-from-rank-0"
        assert os.path.samefile(second[1], first[1])

    def test_load_refreshes_the_store_after_recompiling_a_stale_entry(
        self, tmp_path, monkeypatch
    ):
        """load() recompiles a stale artifact and replaces vLLM's file; the
        store entry, a link to the stale file, must follow it so the next
        miss does not read the broken artifact and compile a second time."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation import tpu_compiler

        t = self._setup(tmp_path, monkeypatch)
        _, _, handle = t.compile(vllm_hash="hashA")
        (entry,) = [n for n in os.listdir(t.store) if not n.endswith(".fp")]
        # Damage the shared file: both names now hold the stale artifact.
        with open(handle[1], "wb") as f:
            f.write(b"corrupt")

        compiler = tpu_compiler.TpuCompilerAdaptor()
        compiler.initialize_cache(cache_dir=os.path.dirname(handle[1]))
        compiler.compile_factors(t.config())
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        compiler.load(handle, graph, [torch.zeros(8, 4)], 0, Range(start=8, end=8))
        assert t.fb.compiled == [0, 0]
        assert os.path.samefile(t.store / entry, handle[1])

        t.compile(vllm_hash="hashB")
        assert t.fb.compiled == [0, 0]

    def test_a_peer_replayed_bucket_is_linked_into_the_store(
        self, tmp_path, monkeypatch
    ):
        """With peer replay on, a bucket replayed from another rank's artifact
        also lands in the store, so a later vLLM cache dir replays it too."""
        t = self._setup(tmp_path, monkeypatch, peer_replay="1")
        # The owner saves its artifact with the graph fingerprint, as under
        # peer replay; the store is still off.
        _, _, peer = t.compile(rank="rank_1_0", cfg=t.config(store=False), tag=1)
        assert not t.store.exists()

        t.compile(rank="rank_0_0")
        assert t.fb.compiled == [1]
        (entry,) = [n for n in os.listdir(t.store) if not n.endswith(".fp")]
        assert os.path.samefile(t.store / entry, peer[1])

        t.compile(vllm_hash="hashB", rank="rank_0_0")
        assert t.fb.compiled == [1]

    def test_save_handle_uses_a_unique_temp_name(self, tmp_path, monkeypatch):
        """Pods sharing a cache root can share a PID: two writers of one path
        must not interleave into one temp file."""
        import torch

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        temps = []
        real_replace = os.replace

        def replace(src, dst):
            temps.append(os.path.basename(src))
            real_replace(src, dst)

        monkeypatch.setattr(os, "replace", replace)
        path = tmp_path / "artifact"
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        for _ in range(2):
            assert TpuCompilerAdaptor()._save_handle(
                "k", str(path), "entry", graph, False, None
            )

        assert len(set(temps)) == 2
        assert not any(f".{os.getpid()}.tmp" in name for name in temps)

    def test_link_artifact_uses_a_unique_temp_name(self, tmp_path, monkeypatch):
        """Two ranks with one PID (on two hosts sharing a cache root) must not
        share a temp file: the copy fallback would write through a link."""
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        src = tmp_path / "src"
        src.write_bytes(b"artifact")
        temps = []
        real_link = os.link

        def link(a, b):
            temps.append(b)
            real_link(a, b)

        monkeypatch.setattr(os, "link", link)
        dst = tmp_path / "store" / "entry"
        assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))
        dst.unlink()
        assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))

        assert len(set(temps)) == 2
        assert dst.read_bytes() == b"artifact"
        assert os.listdir(dst.parent) == ["entry"]

    def test_relinking_the_same_file_leaves_no_temp_file(self, tmp_path):
        """rename(2) onto a link of the same file is a no-op that keeps both
        names, so relinking must not leave its temp file behind."""
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        src = tmp_path / "src"
        src.write_bytes(b"artifact")
        dst = tmp_path / "store" / "entry"
        for _ in range(3):
            assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))

        assert os.path.samefile(src, dst)
        assert os.listdir(dst.parent) == ["entry"]


def test_deserialize_entry_does_not_copy_the_entry():
    """Replay rebuilds the runnable from the entry itself: a deepcopy would load
    a second TPU executable."""
    from vllm_torchtpu.compilation.tpu_compiler import _deserialize_entry

    class Entry:
        def __init__(self):
            self.guards_expr = "guards"
            self.sanitized_aot_config = object()

        def wrap_post_compile(self, example_inputs, aot_config, options):
            return lambda boxed_args: sum(boxed_args)

        def __deepcopy__(self, memo):
            raise AssertionError("replay must not deepcopy the entry")

    assert _deserialize_entry(Entry())(2, 3, 7) == 12


def _sp_chunk_graph(size: int, tp: int = 8, hidden: int = 16, device: str = "cpu"):
    """A Dynamo-style graph doing sequence-parallel size arithmetic.

    Each rank takes `s // tp` rows, then an all-gather writes them into a
    `torch.empty` of `s // tp * tp` rows that is narrowed back to `s`, as
    vLLM's `_all_gather_out_place` does (a copy_ stands in for the collective).
    Nothing ties `s` to a concrete tensor dim, so the buffer size is static
    only if `s` itself is.
    """
    shape_env = ShapeEnv()
    s_val = shape_env.create_symintnode(
        shape_env.create_symbol(size, ConstantSource("s72")), hint=size
    )
    with FakeTensorMode(shape_env=shape_env):
        x_val = torch.empty(s_val, hidden, device=device)

    g = fx.Graph()
    s = g.placeholder("s72")
    s.meta["example_value"] = s_val
    x = g.placeholder("l_hidden_states_")
    x.meta["example_value"] = x_val
    rows = g.call_function(operator.floordiv, (s, tp))
    shards = g.call_method("reshape", (x, tp, rows, hidden))
    shard = g.call_function(operator.getitem, (shards, 0))
    total = g.call_function(operator.mul, (rows, tp))
    buf = g.call_function(
        torch.empty, ([total, hidden],), {"dtype": torch.float32, "device": device}
    )
    gathered = g.call_method("copy_", (buf, g.call_method("repeat", (shard, tp, 1))))
    g.output(g.call_method("narrow", (gathered, 0, 0, s)))
    return fx.GraphModule(torch.nn.Module(), g)


def _static_tpu_backend(graph, example_inputs):
    """TpuBackend's aot_autograd setup, refusing symbolic sizes as fx_to_mlir
    does ("SymIntArrayRef expected to contain only concrete integers")."""

    def fw_compiler(fw_graph, _inputs):
        for node in fw_graph.graph.nodes:
            if node.op == "call_function":
                assert not free_symbols(node.meta.get("val")), node.format_node()
        return make_boxed_func(fw_graph.forward)

    return aot_autograd(
        fw_compiler=fw_compiler,
        partition_fn=min_cut_rematerialization_partition,
        keep_inference_input_mutations=False,
    )(graph, example_inputs)


def _sp_gather_graph(size: int, tp: int = 8, hidden: int = 16):
    """The all-gather half of `_sp_chunk_graph`, as a piecewise split hands it on.

    split_module turns a SymInt computed in an earlier piece into an input of
    the next, so this piece's int placeholder is `s72 // tp`, not `s72`. It
    takes the rank's `s72 // tp` rows of the hidden states and gathers them
    into a `torch.empty` of `s72 // tp * tp` rows. As in `_sp_chunk_graph`,
    nothing ties the row count to a concrete tensor dim (slicing only bounds
    it), so the buffer size is static only if the row count is.
    """
    shape_env = ShapeEnv()
    s_val = shape_env.create_symintnode(
        shape_env.create_symbol(size, ConstantSource("s72")), hint=size
    )
    with FakeTensorMode(shape_env=shape_env):
        x_val = torch.empty(s_val, hidden)

    g = fx.Graph()
    rows = g.placeholder("floordiv")
    rows.meta["example_value"] = s_val // tp
    x = g.placeholder("l_hidden_states_")
    x.meta["example_value"] = x_val
    shard = g.call_method("narrow", (x, 0, 0, rows))
    total = g.call_function(operator.mul, (rows, tp))
    buf = g.call_function(torch.empty, ([total, hidden],), {"dtype": torch.float32})
    g.output(g.call_method("copy_", (buf, g.call_method("repeat", (shard, tp, 1)))))
    return fx.GraphModule(torch.nn.Module(), g)


def _sp_two_int_graph(size: int, tp: int = 8, hidden: int = 16):
    """`_sp_gather_graph` narrowed back to `s72` rows: a piece whose int
    placeholders are both the token count `s72` and the row count `s72 // tp`.

    The row count sizes the shard and the gather buffer, and the token count
    sizes the output, so every size is static only if both ints are.
    """
    shape_env = ShapeEnv()
    s_val = shape_env.create_symintnode(
        shape_env.create_symbol(size, ConstantSource("s72")), hint=size
    )
    with FakeTensorMode(shape_env=shape_env):
        x_val = torch.empty(s_val, hidden)

    g = fx.Graph()
    s = g.placeholder("s72")
    s.meta["example_value"] = s_val
    rows = g.placeholder("floordiv")
    rows.meta["example_value"] = s_val // tp
    x = g.placeholder("l_hidden_states_")
    x.meta["example_value"] = x_val
    shard = g.call_method("narrow", (x, 0, 0, rows))
    total = g.call_function(operator.mul, (rows, tp))
    buf = g.call_function(torch.empty, ([total, hidden],), {"dtype": torch.float32})
    gathered = g.call_method("copy_", (buf, g.call_method("repeat", (shard, tp, 1))))
    g.output(g.call_method("narrow", (gathered, 0, 0, s)))
    return fx.GraphModule(torch.nn.Module(), g)


def _compile_single_size(graph, args, size, entry_point, tmp_path):
    """Compile `graph` for one size, through `compile` or through `load`,
    which recompiles the same way when its artifact is missing."""
    from vllm_torchtpu.compilation import tpu_compiler

    compiler = tpu_compiler.TpuCompilerAdaptor()
    if entry_point == "compile":
        fn, _ = compiler.compile(graph, args, {}, Range(size, size))
        return fn
    handle = ("key", str(tmp_path / "missing"), False)
    return compiler.load(handle, graph, args, 0, Range(size, size))


def _verify_sp_chunk_graph_on_tpu(size: int) -> None:
    if get_num_chips() == 0:
        pytest.skip("TPU hardware required")

    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    graph = _sp_chunk_graph(size, device="tpu")
    args = create_concrete_args(graph, size)
    fn, _ = TpuCompilerAdaptor().compile(graph, args, {}, Range(size, size))

    x = torch.randn(size, 16)
    expected = _sp_chunk_graph(size)(size, x)
    torch.testing.assert_close(fn(size, x.to("tpu")).cpu(), expected)


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_sp_chunk_graph_compiles_on_tpu(tmp_path, monkeypatch):
    """The real TpuBackend lowers and runs the `s // tp * tp` arithmetic of a
    single-size compile, which fx_to_mlir refuses while the size is symbolic."""
    from tests.distributed.tpu_test_utils import run_in_isolated_process

    # Compile in the child: no persistent torch_tpu cache or AOTAutograd cache
    # may serve the program.
    monkeypatch.setenv("TORCH_TPU_TIER2_COMPILATION_CACHE", "disabled")
    monkeypatch.delenv("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", raising=False)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")

    run_in_isolated_process(partial(_verify_sp_chunk_graph_on_tpu, 512), timeout=180)


class TestSingleSizeCompile:
    @pytest.mark.parametrize("entry_point", ["compile", "load"])
    def test_derived_int_input_reaches_the_backend_as_its_value(
        self, monkeypatch, tmp_path, entry_point
    ):
        """An int input derived from the token count is inlined as the value
        vLLM computes for it at this size, `size // tp`, which is also what
        the earlier piece passes at run time."""
        from vllm_torchtpu.compilation import tpu_compiler

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", _static_tpu_backend)
        size, tp = 512, 8
        graph = _sp_gather_graph(size, tp)
        args = create_concrete_args(graph, size)
        assert args[0] == size // tp
        fn = _compile_single_size(graph, args, size, entry_point, tmp_path)

        x = torch.randn(size, 16)
        out = fn(size // tp, x)
        assert out.shape == (size, 16)
        torch.testing.assert_close(out, graph(size // tp, x))
        rows = next(node for node in graph.graph.nodes if node.name == "floordiv")
        assert len(rows.users) == 2

    @pytest.mark.parametrize("entry_point", ["compile", "load"])
    def test_int_input_is_inlined_at_the_compile_size_not_the_trace_size(
        self, monkeypatch, tmp_path, entry_point
    ):
        """Dynamo traces once and vLLM compiles every bucket from that graph,
        so the value inlined is vLLM's int for this size, not the hint the
        placeholder was traced with."""
        from vllm_torchtpu.compilation import tpu_compiler

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", _static_tpu_backend)
        size, tp = 512, 8
        graph = _sp_gather_graph(2 * size, tp)
        rows = next(node for node in graph.graph.nodes if node.name == "floordiv")
        assert rows.meta["example_value"].node.hint == 2 * size // tp
        args = create_concrete_args(graph, size)
        assert args[0] == size // tp
        fn = _compile_single_size(graph, args, size, entry_point, tmp_path)

        x = torch.randn(size, 16)
        out = fn(size // tp, x)
        assert out.shape == (size, 16)
        torch.testing.assert_close(out, graph(size // tp, x))

    @pytest.mark.parametrize("entry_point", ["compile", "load"])
    def test_every_int_input_reaches_the_backend_as_its_value(
        self, monkeypatch, tmp_path, entry_point
    ):
        """A piece can take the token count and a count derived from it; each
        int input is inlined as its own value."""
        from vllm_torchtpu.compilation import tpu_compiler

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", _static_tpu_backend)
        size, tp = 512, 8
        graph = _sp_two_int_graph(size, tp)
        args = create_concrete_args(graph, size)
        assert (args[0], args[1]) == (size, size // tp)
        fn = _compile_single_size(graph, args, size, entry_point, tmp_path)

        x = torch.randn(size, 16)
        out = fn(size, size // tp, x)
        assert out.shape == (size, 16)
        torch.testing.assert_close(out, graph(size, size // tp, x))

    @pytest.mark.parametrize("entry_point", ["compile", "load"])
    def test_token_count_reaches_the_backend_as_a_constant(
        self, monkeypatch, tmp_path, entry_point
    ):
        """vLLM hands a single-size compile concrete ints, but aot_autograd
        turns int inputs back into SymInts."""
        from vllm_torchtpu.compilation import tpu_compiler

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", _static_tpu_backend)
        size = 512
        graph = _sp_chunk_graph(size)
        args = create_concrete_args(graph, size)
        fn = _compile_single_size(graph, args, size, entry_point, tmp_path)

        x = torch.randn(size, 16)
        torch.testing.assert_close(fn(size, x), graph(size, x))
        # Only the compiled copy is rewritten; vLLM keeps its own graph.
        s72 = next(node for node in graph.graph.nodes if node.name == "s72")
        assert len(s72.users) == 2


def test_compile_factors_carry_the_tpu_compilation_hash(monkeypatch):
    """vLLM folds `CompilerInterface.compile_factors` into the piecewise cache
    key; without the TPU hash there, a changed TPU runtime source would reuse
    stale artifacts."""
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.setattr(
        tpu_compiler, "compute_tpu_compilation_hash", lambda config: "tpu-hash"
    )

    factors = tpu_compiler.TpuCompilerAdaptor().compile_factors(object())

    assert factors == {"tpu": "tpu-hash"}


class TestModelDirectoryCacheKey:
    """`register_compile_cache_key`, through `compute_tpu_compilation_hash`.

    The autouse `_reset_compile_cache_key_registry` fixture (tests/conftest.py)
    restores the registry and the computed-hash flag after each test.
    """

    @pytest.fixture
    def tree(self, tmp_path, monkeypatch):
        from vllm_torchtpu.compilation import tpu_compiler

        root = tmp_path.resolve()
        for rel in (
            "vllm_torchtpu/compilation/tpu_compiler.py",
            "vllm_torchtpu/models/foo/README.md",
            "vllm_torchtpu/models/foo/model.py",
            "vllm_torchtpu/models/foo/pool_layout.py",
            "vllm_torchtpu/models/foo/layout/blocks.py",
            "vllm_torchtpu/models/foo/experimental/kernels/k.py",
            "vllm_torchtpu/models/foo/experimental/ops/op.py",
        ):
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# x\n")
        # The source root (cache key paths are relative to it) comes from
        # __file__.
        monkeypatch.setattr(
            tpu_compiler,
            "__file__",
            str(root / "vllm_torchtpu/compilation/tpu_compiler.py"),
        )
        monkeypatch.setattr(tpu_compiler, "_RUNTIME_CACHE_KEY_PATHS", ())
        return root

    @staticmethod
    def _key(config=None):
        from vllm_torchtpu.compilation import tpu_compiler

        return tpu_compiler.compute_tpu_compilation_hash(
            config or TestTpuCompilerCache._config()
        )

    def test_registered_paths_and_settings_change_the_key(self, tree, monkeypatch):
        from vllm_torchtpu.compilation import tpu_compiler

        unregistered = self._key()
        # A new process: the registration hook runs before the first hash.
        monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)

        def factors(vllm_config):
            # Derived from the config, not from process state.
            return {"MAMBA_BLOCK": vllm_config.cache_config.mamba_block_size}

        tpu_compiler.register_compile_cache_key(
            "foo",
            paths=("vllm_torchtpu/models/foo/pool_layout.py",),
            env_factors=factors,
        )
        hashed = {
            p.relative_to(tree).as_posix()
            for p in tpu_compiler._iter_runtime_cache_key_files(tree)
        }
        assert "vllm_torchtpu/models/foo/pool_layout.py" in hashed
        assert "vllm_torchtpu/models/foo/model.py" not in hashed

        keys = [unregistered, self._key()]
        (tree / "vllm_torchtpu/models/foo/pool_layout.py").write_text("# y\n")
        keys.append(self._key())
        config = TestTpuCompilerCache._config()
        config.cache_config.mamba_block_size = 1024  # not in the base key
        keys.append(self._key(config))
        assert len(set(keys)) == len(keys)

        # The hash is computed: a new owner would miss the keys in use.
        with pytest.raises(RuntimeError, match="after the compile hash was computed"):
            tpu_compiler.register_compile_cache_key("bar")
        # Repeating the same registration stays harmless.
        tpu_compiler.register_compile_cache_key(
            "foo",
            paths=("vllm_torchtpu/models/foo/pool_layout.py",),
            env_factors=factors,
        )

    def test_conflicting_owner_and_bad_paths_raise(self, tree):
        from vllm_torchtpu.compilation import tpu_compiler

        def factors(vllm_config):
            return {"FOO_FLAG": 1}

        tpu_compiler.register_compile_cache_key("foo", env_factors=factors)
        # Two directories that use one owner name: the second must not
        # silently replace the first, also before the first hash.
        # Only the paths differ, so the paths comparison alone must raise.
        with pytest.raises(RuntimeError, match="already registered"):
            tpu_compiler.register_compile_cache_key(
                "foo",
                paths=("vllm_torchtpu/models/foo/pool_layout.py",),
                env_factors=factors,
            )
        with pytest.raises(RuntimeError, match="already registered"):
            tpu_compiler.register_compile_cache_key(
                "foo", env_factors=lambda vllm_config: {}
            )
        # Paths are relative to the directory holding `vllm_torchtpu`, so a
        # repo-relative `src/...` path (or a typo) would hash nothing.
        for bad in (
            "src/vllm_torchtpu/models/foo/pool_layout.py",
            "vllm_torchtpu/models/foo/missing.py",
        ):
            with pytest.raises(ValueError, match="not a file or directory"):
                tpu_compiler.register_compile_cache_key("bar", paths=(bad,))
        assert "bar" not in tpu_compiler._MODEL_CACHE_KEY_PATHS
        # The conflicts left the first registration in place.
        assert tpu_compiler._model_env_factors(TestTpuCompilerCache._config()) == {
            "model:foo": {"FOO_FLAG": 1}
        }

    def test_registered_directory_without_settings(self, tree, monkeypatch):
        from vllm_torchtpu.compilation import tpu_compiler

        unregistered = self._key()
        monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)

        # A directory (not a kernels/, ops/ or adapter/ one) and no settings.
        tpu_compiler.register_compile_cache_key(
            "foo", paths=("vllm_torchtpu/models/foo/layout",)
        )
        assert "foo" not in tpu_compiler._MODEL_ENV_FACTORS
        registered = self._key()
        (tree / "vllm_torchtpu/models/foo/layout/blocks.py").write_text("# y\n")
        edited = self._key()
        assert len({unregistered, registered, edited}) == 3


def test_runtime_cache_key_covers_the_qwen3_5_kernel_copies():
    """The Qwen3.5 kernel copies run behind custom-op boundaries like the
    shared kernels, so their source must be part of the runtime cache key.
    `_model_cache_key_relpaths` finds their directory, as it finds every
    `kernels/` directory under `vllm_torchtpu/models`. Every module of the GDN
    copy is checked, so a copied module left out of the key fails too."""
    source_root, hashed = _runtime_hashed_files()
    copy = source_root / "vllm_torchtpu/models/qwen3_5/kernels/gdn"
    modules = {path.relative_to(source_root).as_posix() for path in copy.rglob("*.py")}
    assert "vllm_torchtpu/models/qwen3_5/kernels/gdn/wrapper.py" in modules
    assert modules <= hashed, sorted(modules - hashed)


class TestCodeLayoutOverrides:
    """Per-bucket XLA deduplicated-calls overrides via additional_config."""

    @staticmethod
    def _install_fake_compiler_options(monkeypatch):
        import sys
        import types

        entered: list[dict[str, str]] = []

        @contextlib.contextmanager
        def _fake_custom_compiler_options(overrides: dict[str, str]):
            entered.append(dict(overrides))
            yield

        fake_mod = types.ModuleType("torch_tpu._internal.compiler_options")
        fake_mod.__dict__["custom_compiler_options"] = _fake_custom_compiler_options
        monkeypatch.setitem(
            sys.modules, "torch_tpu._internal.compiler_options", fake_mod
        )
        return entered

    def test_code_layout_overrides_respects_max_tokens(self):
        assert tpu_compiler_module.code_layout_overrides(32, 0) == {}
        assert tpu_compiler_module.code_layout_overrides(None, 0) == {}

        assert tpu_compiler_module.code_layout_overrides(1, 64) == {
            "xla_tpu_enable_deduplicated_calls": "DISABLED"
        }
        assert tpu_compiler_module.code_layout_overrides(64, 64) == {
            "xla_tpu_enable_deduplicated_calls": "DISABLED"
        }
        assert tpu_compiler_module.code_layout_overrides(65, 64) == {}
        assert tpu_compiler_module.code_layout_overrides(None, 64) == {}

    def test_compile_applies_code_layout_options_from_compile_factors(
        self, monkeypatch
    ):
        import torch
        from vllm.config.utils import Range

        entered = self._install_fake_compiler_options(monkeypatch)
        monkeypatch.setattr(
            tpu_compiler_module, "_tpu_backend", lambda g, inputs: lambda *a: a
        )
        monkeypatch.setattr(
            tpu_compiler_module,
            "compute_tpu_compilation_hash",
            lambda cfg: "fake_hash",
        )

        adaptor = tpu_compiler_module.TpuCompilerAdaptor()
        cfg = SimpleNamespace(
            additional_config={
                "tpu_compile": {"disable_deduplicated_calls_max_tokens": 64}
            }
        )
        adaptor.compile_factors(cfg)

        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        adaptor.compile(gm, [torch.zeros(16)], {}, Range(16, 16))
        assert entered == [{"xla_tpu_enable_deduplicated_calls": "DISABLED"}]

        adaptor.compile(gm, [torch.zeros(128)], {}, Range(128, 128))
        assert len(entered) == 1

        adaptor.compile(gm, [torch.zeros(16)], {}, Range(1, 16))
        assert len(entered) == 1

    def test_load_self_healing_recompile_applies_code_layout_options(
        self, monkeypatch, tmp_path
    ):
        import torch
        from vllm.config.utils import Range

        entered = self._install_fake_compiler_options(monkeypatch)
        monkeypatch.setattr(
            tpu_compiler_module, "_tpu_backend", lambda g, inputs: lambda *a: a
        )
        monkeypatch.setattr(
            tpu_compiler_module,
            "compute_tpu_compilation_hash",
            lambda cfg: "fake_hash",
        )

        adaptor = tpu_compiler_module.TpuCompilerAdaptor()
        adaptor.initialize_cache(str(tmp_path), disable_cache=True)
        cfg = SimpleNamespace(
            additional_config={
                "tpu_compile": {"disable_deduplicated_calls_max_tokens": 64}
            }
        )
        adaptor.compile_factors(cfg)

        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        missing_small = str(tmp_path / "missing_16.pkl")
        adaptor.load(
            ("k16", missing_small, True), gm, [torch.zeros(16)], 0, Range(16, 16)
        )
        assert entered == [{"xla_tpu_enable_deduplicated_calls": "DISABLED"}]

        missing_large = str(tmp_path / "missing_128.pkl")
        adaptor.load(
            ("k128", missing_large, True), gm, [torch.zeros(128)], 0, Range(128, 128)
        )
        assert len(entered) == 1
