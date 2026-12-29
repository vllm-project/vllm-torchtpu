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
"""GDN, KDA, and Mamba-2/Mamba-3 groups that take no scheduler blocks
(core/runner_slot_mamba.py): the gate and its TPU_SKIP_MAMBA_SCHEDULER_BLOCKS=0
opt-out, the slot-pool check, vLLM's layer grouping, admission / decode / free
through vLLM's own KVCacheManager, and vLLM's capacity estimates. No model
weights or TPU execution."""

import dataclasses
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import runner_slot_mamba
from vllm_torchtpu.core.runner_slot_mamba import (
    RunnerSlotMambaManager,
    check_runner_slot_groups,
    maybe_runner_slot_mamba_spec,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

# Qwen3.5-style layout: one attention group plus three GDN groups. With prefix
# caching off vLLM sets the GDN block size to max_model_len, one block per
# request per group.
MAX_MODEL_LEN = 1024
BLOCK = 16
TOKENS = 160  # 10 attention blocks per request
NUM_GDN_GROUPS = 3
# OLMo 3.5-style layout: 5 attention and 35 KDA layers group as 1 attention
# group plus 7 KDA groups of 5 layers.
NUM_KDA_GROUPS = 7
GDN = MambaAttentionBackendEnum.GDN_ATTN
# KDA layers (Kimi, OLMo 3.5) report LINEAR.
KDA = MambaAttentionBackendEnum.LINEAR
# Mamba-2 and Mamba-3 layers report MAMBA2.
MAMBA2 = MambaAttentionBackendEnum.MAMBA2
ATTN_PAGE_BYTES = 2 * BLOCK * 8 * 128 * 2  # K and V, 8 heads x 128, bf16
# Hybrid layouts, for the tests that count blocks per request.
MAMBA_GROUP_LAYOUTS = pytest.mark.parametrize(
    "mamba_type, num_groups",
    [(GDN, NUM_GDN_GROUPS), (KDA, NUM_KDA_GROUPS), (MAMBA2, NUM_GDN_GROUPS)],
    ids=["gdn", "kda", "mamba2"],
)


def _attn_layer() -> KVCacheLayerConfig:
    return FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=BLOCK, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
        )
    )


def _mamba_layer(
    manager_cls=MambaManager,
    spec_cls=MambaSpec,
    enable_prefix_caching: bool = False,
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
) -> KVCacheLayerConfig:
    spec = spec_cls(
        shapes=((3, 64), (8, 64, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=MAX_MODEL_LEN,
        page_size_padded=ATTN_PAGE_BYTES,
        mamba_type=mamba_type,
    )
    return manager_cls.layer_config(spec, enable_prefix_caching=enable_prefix_caching)


def _group(name: str, layer: KVCacheLayerConfig) -> KVCacheGroup:
    return KVCacheGroup.from_layers({name: layer})


def _vllm_config(
    enable_prefix_caching: bool = False,
    speculative: bool = False,
    kv_connector: bool = False,
    is_attention_free: bool = False,
) -> MagicMock:
    vllm_config = MagicMock()
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    vllm_config.model_config.is_attention_free = is_attention_free
    vllm_config.speculative_config = MagicMock() if speculative else None
    vllm_config.kv_transfer_config = MagicMock() if kv_connector else None
    return vllm_config


@pytest.fixture
def flag_default(monkeypatch):
    monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)


@pytest.fixture
def opt_out(monkeypatch):
    monkeypatch.setenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", "0")


@pytest.mark.parametrize("mamba_type", [GDN, KDA, MAMBA2], ids=["gdn", "kda", "mamba2"])
class TestGate:
    def test_opt_out_keeps_layer(self, opt_out, mamba_type):
        layer = _mamba_layer(mamba_type=mamba_type)
        out = maybe_runner_slot_mamba_spec(
            layer, _vllm_config(), runner_owns_slots=True
        )
        assert out is layer

    @pytest.mark.parametrize("env_value", [None, "1"], ids=["unset", "explicit"])
    def test_swaps_manager_by_default(self, monkeypatch, env_value, mamba_type):
        if env_value is None:
            monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        else:
            monkeypatch.setenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", env_value)
        layer = _mamba_layer(mamba_type=mamba_type)
        out = maybe_runner_slot_mamba_spec(
            layer, _vllm_config(), runner_owns_slots=True
        )
        assert isinstance(out, KVCacheLayerConfig)
        assert out.manager_cls is RunnerSlotMambaManager
        assert out.manager_config.params == layer.manager_config.params
        assert out.spec is layer.spec

    @pytest.mark.parametrize(
        "config_kwargs, owns_slots, reason",
        [
            ({}, False, "does not own the mamba slots"),
            ({"speculative": True}, True, "speculative decoding"),
            ({"enable_prefix_caching": True}, True, "prefix caching"),
            ({"kv_connector": True}, True, "KV connector"),
        ],
        ids=["unified_pool", "mtp", "prefix_caching", "kv_connector"],
    )
    def test_ineligible_keeps_stock_layer(
        self, flag_default, config_kwargs, owns_slots, reason, mamba_type
    ):
        layer = _mamba_layer(
            enable_prefix_caching=config_kwargs.get("enable_prefix_caching", False),
            mamba_type=mamba_type,
        )
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                layer, _vllm_config(**config_kwargs), runner_owns_slots=owns_slots
            )
        assert out is layer
        log.assert_called_once()
        assert reason in log.call_args.args[1]

    def test_mamba_subclass_keeps_its_layer(self, flag_default, mamba_type):
        @dataclasses.dataclass(frozen=True)
        class OtherMambaSpec(MambaSpec):
            extra: int = 0

        layer = _mamba_layer(spec_cls=OtherMambaSpec, mamba_type=mamba_type)
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                layer, _vllm_config(), runner_owns_slots=True
            )
        assert out is layer
        assert "OtherMambaSpec" in log.call_args.args[1]

    def test_custom_mamba_manager_keeps_its_layer(self, flag_default, mamba_type):
        class OtherMambaManager(MambaManager):
            pass

        layer = _mamba_layer(manager_cls=OtherMambaManager, mamba_type=mamba_type)
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                layer, _vllm_config(), runner_owns_slots=True
            )
        assert out is layer
        assert "OtherMambaManager" in log.call_args.args[1]


class TestGateOtherLayers:
    def test_other_mamba_keeps_stock_layer(self, flag_default):
        layer = _mamba_layer(mamba_type=MambaAttentionBackendEnum.SHORT_CONV)
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                layer, _vllm_config(), runner_owns_slots=True
            )
        assert out is layer
        assert "GDN, KDA, and Mamba-2/Mamba-3 layers only" in log.call_args.args[1]

    def test_attention_layer_untouched(self, flag_default):
        layer = _attn_layer()
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                layer, _vllm_config(), runner_owns_slots=True
            )
        assert out is layer
        log.assert_not_called()


class TestSlotGroupCheck:
    """check_runner_slot_groups: a group with empty block-table rows needs the
    runner's slot pool, or every request would read and write block 0."""

    @staticmethod
    def _config(manager_cls) -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                _group("attn_0", _attn_layer()),
                _group("gdn_0", _mamba_layer(manager_cls)),
            ],
        )

    def test_runner_slot_group_without_slot_pool_raises(self):
        with pytest.raises(RuntimeError, match=r"groups \[1\] take no scheduler"):
            check_runner_slot_groups(
                self._config(RunnerSlotMambaManager), runner_owns_slots=False
            )

    def test_runner_slot_group_with_slot_pool_passes(self):
        check_runner_slot_groups(
            self._config(RunnerSlotMambaManager), runner_owns_slots=True
        )

    def test_stock_group_needs_no_slot_pool(self):
        check_runner_slot_groups(self._config(MambaManager), runner_owns_slots=False)


class TestFlagAndGrouping:
    def test_flag_stays_out_of_compile_cache_key(self):
        # It changes scheduler accounting only; the compiled graph is the same.
        name = "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS"
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert name not in tpu_compiler._tpu_compile_env_factors()

    def test_flag_reaches_ray_workers(self):
        # The flag is read by the runner on every host; Ray copies only VLLM_*
        # and the platform's additional_env_vars to remote workers.
        assert "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS" in TpuPlatform.additional_env_vars

    def test_grouping_keeps_runner_slot_manager(self):
        # A layer that lost its manager while vLLM groups the layers would
        # silently map back to the stock MambaManager.
        vllm_config = MagicMock()
        vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
        vllm_config.attention_config.hisparse_config = None
        layers = {"attn_0": _attn_layer()}
        layers.update(
            {
                f"gdn_{i}": _mamba_layer(RunnerSlotMambaManager)
                for i in range(NUM_GDN_GROUPS)
            }
        )
        groups = get_kv_cache_groups(vllm_config, layers)
        gdn_groups = [
            g
            for g in groups
            if all(isinstance(s, MambaSpec) for s in g.kv_cache_specs.values())
        ]
        assert gdn_groups
        assert all(g.manager_cls is RunnerSlotMambaManager for g in gdn_groups)


class TestSchedulerAccounting:
    """vLLM's own KVCacheManager with prefix caching off, as the scheduler
    builds it, with stock GDN/KDA/Mamba-2/Mamba-3 layers and with
    RunnerSlotMambaManager layers."""

    def _manager(
        self,
        mamba_layer: KVCacheLayerConfig,
        num_blocks: int = 131,
        num_mamba_groups: int = NUM_GDN_GROUPS,
    ) -> KVCacheManager:
        groups = [_group("attn_0", _attn_layer())]
        groups += [_group(f"mamba_{i}", mamba_layer) for i in range(num_mamba_groups)]
        config = KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        )
        return KVCacheManager(
            kv_cache_config=config,
            max_model_len=MAX_MODEL_LEN,
            # What vLLM's resolve_kv_cache_block_sizes passes with prefix
            # caching off: both are the lcm of the group block sizes.
            scheduler_block_size=MAX_MODEL_LEN,
            hash_block_size=MAX_MODEL_LEN,
            enable_caching=False,
        )

    @staticmethod
    def _request(i: int) -> Request:
        return Request(
            request_id=f"r{i}",
            prompt_token_ids=list(range(TOKENS)),
            sampling_params=MagicMock(),
            pooling_params=None,
        )

    def _fill(self, manager: KVCacheManager, n: int) -> list[Request]:
        admitted = []
        for i in range(n):
            req = self._request(i)
            if manager.allocate_slots(req, TOKENS) is None:
                break
            admitted.append(req)
        return admitted

    @MAMBA_GROUP_LAYOUTS
    def test_stock_spec_charges_mamba_blocks(self, mamba_type, num_groups):
        # 130 usable blocks; each request takes 10 attention blocks plus one
        # per mamba group: 130 // 13 = 10 with 3 GDN groups, 130 // 17 = 7
        # with 7 KDA groups.
        manager = self._manager(
            _mamba_layer(mamba_type=mamba_type), num_mamba_groups=num_groups
        )
        assert not any(
            isinstance(m, RunnerSlotMambaManager)
            for m in manager.coordinator.single_type_managers
        )
        admitted = self._fill(manager, 14)
        assert len(admitted) == 130 // (10 + num_groups)
        for req in admitted:
            attn_ids, *mamba_ids = manager.get_block_ids(req.request_id)
            assert len(attn_ids) == 10
            assert [len(ids) for ids in mamba_ids] == [1] * num_groups

    @MAMBA_GROUP_LAYOUTS
    def test_runner_slot_layer_charges_attention_only(
        self, flag_default, mamba_type, num_groups
    ):
        # The layer as the gate hands it to vLLM on the compact layout.
        layer = maybe_runner_slot_mamba_spec(
            _mamba_layer(mamba_type=mamba_type),
            _vllm_config(),
            runner_owns_slots=True,
        )
        assert isinstance(layer, KVCacheLayerConfig)
        assert layer.manager_cls is RunnerSlotMambaManager
        manager = self._manager(layer, num_mamba_groups=num_groups)
        assert type(manager.coordinator) is KVCacheCoordinatorNoPrefixCache
        managers = manager.coordinator.single_type_managers
        assert all(type(m) is RunnerSlotMambaManager for m in managers[1:])

        admitted = self._fill(manager, 14)
        assert len(admitted) == 13
        assert manager.block_pool.get_num_free_blocks() == 0
        for req in admitted:
            attn_ids, *mamba_ids = manager.get_block_ids(req.request_id)
            assert len(attn_ids) == 10
            assert mamba_ids == [[]] * num_groups

    @MAMBA_GROUP_LAYOUTS
    def test_capacity_estimates_count_attention_only(self, mamba_type, num_groups):
        """vLLM's startup memory check and its "Maximum concurrency" estimate
        size a request from max_memory_usage_bytes, and the worker sizes the
        block-table row from max_num_blocks_per_req."""
        vllm_config = _vllm_config()
        vllm_config.model_config.max_model_len = MAX_MODEL_LEN
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        # A request at max_model_len holds 1024 / 16 = 64 attention blocks.
        attn_blocks = MAX_MODEL_LEN // BLOCK
        stock = _mamba_layer(mamba_type=mamba_type)
        slot = _mamba_layer(RunnerSlotMambaManager, mamba_type=mamba_type)

        def concurrency(layer: KVCacheLayerConfig) -> float:
            groups = [_group("attn_0", _attn_layer())]
            groups += [_group(f"mamba_{i}", layer) for i in range(num_groups)]
            config = KVCacheConfig(
                num_blocks=1300, kv_cache_tensors=[], kv_cache_groups=groups
            )
            return get_max_concurrency_for_kv_cache_config(vllm_config, config)

        assert concurrency(stock) == pytest.approx(1300 / (attn_blocks + num_groups))
        assert concurrency(slot) == pytest.approx(1300 / attn_blocks)
        assert slot.max_memory_usage_bytes(vllm_config) == 0
        # One block-table column, as the stock layer has with caching off.
        for layer in (slot, stock):
            group = _group("mamba_0", layer)
            assert group.max_num_blocks_per_req(vllm_config, MAX_MODEL_LEN) == 1

    def test_usage_is_attention_usage(self):
        manager = self._manager(_mamba_layer(RunnerSlotMambaManager))
        assert len(self._fill(manager, 1)) == 1
        assert manager.usage == pytest.approx(10 / 130)

    def test_decode_steps_free_and_refill(self):
        manager = self._manager(_mamba_layer(RunnerSlotMambaManager))
        req = self._fill(manager, 1)[0]
        req.num_computed_tokens = TOKENS
        # Decode to 192 tokens: the attention row grows to 12 blocks, and
        # remove_skipped_blocks runs on GDN groups that hold nothing.
        for _ in range(32):
            assert manager.allocate_slots(req, 1) is not None
            req.num_computed_tokens += 1
        attn_ids, *gdn_ids = manager.get_block_ids(req.request_id)
        assert len(attn_ids) == 12
        assert gdn_ids == [[]] * NUM_GDN_GROUPS

        # Freeing returns everything, as preemption does before a request
        # is re-admitted from scratch.
        manager.free(req)
        assert manager.block_pool.get_num_free_blocks() == 130
        assert len(self._fill(manager, 14)) == 13

    def test_attention_free_mamba2_runner_slot_lifecycle(self):
        """Attention-free Mamba-2/Mamba-3 with only a RunnerSlotMambaManager
        group admits, decodes, and frees cleanly with compact num_blocks =
        max_reqs + 1."""
        layer = _mamba_layer(RunnerSlotMambaManager, mamba_type=MAMBA2)
        config = KVCacheConfig(
            num_blocks=5,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroup.from_layers({"layers.0": layer, "layers.1": layer})
            ],
        )
        manager = KVCacheManager(
            kv_cache_config=config,
            max_model_len=MAX_MODEL_LEN,
            scheduler_block_size=MAX_MODEL_LEN,
            hash_block_size=MAX_MODEL_LEN,
            enable_caching=False,
        )
        req = self._request(0)
        blocks = manager.allocate_slots(req, TOKENS)
        assert blocks is not None
        assert manager.get_block_ids(req.request_id) == ([],)
        assert manager.usage == 0.0
        # Decode step allocates zero scheduler blocks.
        req.num_computed_tokens = TOKENS
        decode_blocks = manager.allocate_slots(req, 1)
        assert decode_blocks is not None
        assert manager.get_block_ids(req.request_id) == ([],)
        assert manager.block_pool.get_num_free_blocks() == 4
        manager.free(req)
        assert manager.block_pool.get_num_free_blocks() == 4

    @pytest.mark.parametrize("num_groups", [1, 2], ids=["single_group", "two_groups"])
    def test_attention_free_capacity_estimates_do_not_divide_by_zero(self, num_groups):
        """Attention-free models have only RunnerSlotMambaManager groups;
        keeping the stock per-request block count avoids ZeroDivisionError in
        vLLM's get_max_concurrency_for_kv_cache_config and reflects the compact
        pool."""
        vllm_config = _vllm_config(is_attention_free=True)
        vllm_config.model_config.max_model_len = MAX_MODEL_LEN
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        stock = _mamba_layer(mamba_type=MAMBA2)
        slot = _mamba_layer(RunnerSlotMambaManager, mamba_type=MAMBA2)
        num_blocks = num_groups * 4 + 1
        groups = [_group(f"mamba_{i}", slot) for i in range(num_groups)]
        config = KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        )
        assert slot.max_memory_usage_bytes(vllm_config) == (
            stock.max_memory_usage_bytes(vllm_config)
        )
        assert slot.max_memory_usage_bytes(vllm_config) == slot.spec.page_size_bytes
        assert get_max_concurrency_for_kv_cache_config(
            vllm_config, config
        ) == pytest.approx(num_blocks / num_groups)
        assert groups[0].max_num_blocks_per_req(vllm_config, MAX_MODEL_LEN) == 1
