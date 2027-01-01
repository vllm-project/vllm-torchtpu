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
opt-out, the slot-pool check, vLLM's registry and layer grouping, admission /
decode / free through vLLM's own KVCacheManager, and vLLM's capacity
estimates. No model weights or TPU execution."""

import dataclasses
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.platforms
from vllm.v1 import kv_cache_spec_registry
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups, max_memory_usage_bytes
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import runner_slot_mamba
from vllm_torchtpu.core.hybrid_retention import (
    HybridRetentionMambaManager,
    HybridRetentionMambaSpec,
)
from vllm_torchtpu.core.runner_slot_mamba import (
    RunnerSlotMambaManager,
    RunnerSlotMambaSpec,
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


def _attn_spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
    )


def _mamba_spec(
    spec_cls=MambaSpec,
    mamba_cache_mode: str = "none",
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
) -> MambaSpec:
    return spec_cls(
        shapes=((3, 64), (8, 64, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=MAX_MODEL_LEN,
        page_size_padded=ATTN_PAGE_BYTES,
        mamba_type=mamba_type,
        mamba_cache_mode=mamba_cache_mode,
    )


def _vllm_config(
    mamba_cache_mode: str = "none",
    speculative: bool = False,
    kv_connector: bool = False,
    is_attention_free: bool = False,
) -> MagicMock:
    vllm_config = MagicMock()
    vllm_config.cache_config.mamba_cache_mode = mamba_cache_mode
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


@pytest.fixture
def runner_slot_registered():
    """Registers RunnerSlotMambaSpec whatever the current platform is.

    vLLM's built-in specs are loaded first: a registration into the empty
    registry would keep them from ever loading. Registering twice is a no-op.
    """
    KVCacheSpecRegistry.get_manager_class(_attn_spec())
    runner_slot_mamba.register_runner_slot_mamba_spec()


@pytest.mark.parametrize("mamba_type", [GDN, KDA, MAMBA2], ids=["gdn", "kda", "mamba2"])
class TestGate:
    def test_opt_out_keeps_spec(self, opt_out, mamba_type):
        spec = _mamba_spec(mamba_type=mamba_type)
        out = maybe_runner_slot_mamba_spec(spec, _vllm_config(), runner_owns_slots=True)
        assert out is spec

    @pytest.mark.parametrize("env_value", [None, "1"], ids=["unset", "explicit"])
    def test_swaps_spec_by_default(self, monkeypatch, env_value, mamba_type):
        if env_value is None:
            monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        else:
            monkeypatch.setenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", env_value)
        spec = _mamba_spec(mamba_type=mamba_type)
        out = maybe_runner_slot_mamba_spec(spec, _vllm_config(), runner_owns_slots=True)
        assert type(out) is RunnerSlotMambaSpec
        assert isinstance(out, MambaSpec)
        for f in dataclasses.fields(spec):
            assert getattr(out, f.name) == getattr(spec, f.name), f.name
        assert out.page_size_bytes == spec.page_size_bytes

    @pytest.mark.parametrize(
        "config_kwargs, owns_slots, reason",
        [
            ({}, False, "does not own the mamba slots"),
            ({"speculative": True}, True, "speculative decoding"),
            ({"mamba_cache_mode": "align"}, True, "mamba cache mode"),
            ({"kv_connector": True}, True, "KV connector"),
        ],
        ids=["unified_pool", "mtp", "prefix_caching", "kv_connector"],
    )
    def test_ineligible_keeps_stock_spec(
        self, flag_default, config_kwargs, owns_slots, reason, mamba_type
    ):
        spec = _mamba_spec(
            mamba_cache_mode=config_kwargs.get("mamba_cache_mode", "none"),
            mamba_type=mamba_type,
        )
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                spec, _vllm_config(**config_kwargs), runner_owns_slots=owns_slots
            )
        assert out is spec
        log.assert_called_once()
        assert reason in log.call_args.args[1]

    def test_mamba_subclass_keeps_its_spec(self, flag_default, mamba_type):
        @dataclasses.dataclass(frozen=True)
        class OtherMambaSpec(MambaSpec):
            extra: int = 0

        spec = _mamba_spec(OtherMambaSpec, mamba_type=mamba_type)
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                spec, _vllm_config(), runner_owns_slots=True
            )
        assert out is spec
        assert "OtherMambaSpec" in log.call_args.args[1]


class TestGateOtherLayers:
    def test_other_mamba_keeps_stock_spec(self, flag_default):
        spec = _mamba_spec(mamba_type=MambaAttentionBackendEnum.MAMBA1)
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                spec, _vllm_config(), runner_owns_slots=True
            )
        assert out is spec
        assert "GDN, KDA, and Mamba-2/Mamba-3 layers only" in log.call_args.args[1]

    def test_attention_spec_untouched(self, flag_default):
        spec = _attn_spec()
        with patch.object(runner_slot_mamba.logger, "debug_once") as log:
            out = maybe_runner_slot_mamba_spec(
                spec, _vllm_config(), runner_owns_slots=True
            )
        assert out is spec
        log.assert_not_called()


class TestSlotGroupCheck:
    """check_runner_slot_groups: a group with empty block-table rows needs the
    runner's slot pool, or every request would read and write block 0."""

    @staticmethod
    def _config(spec_cls) -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["attn_0"], _attn_spec()),
                KVCacheGroupSpec(["gdn_0"], _mamba_spec(spec_cls)),
            ],
        )

    def test_runner_slot_group_without_slot_pool_raises(self):
        with pytest.raises(RuntimeError, match=r"groups \[1\] take no scheduler"):
            check_runner_slot_groups(
                self._config(RunnerSlotMambaSpec), runner_owns_slots=False
            )

    def test_runner_slot_group_with_slot_pool_passes(self):
        check_runner_slot_groups(
            self._config(RunnerSlotMambaSpec), runner_owns_slots=True
        )

    def test_stock_group_needs_no_slot_pool(self):
        check_runner_slot_groups(self._config(MambaSpec), runner_owns_slots=False)


class TestRegistration:
    def test_first_lookup_runs_platform_hook(self, monkeypatch):
        """A process's first manager lookup, as EngineCore makes it, loads
        vLLM's built-in specs and then calls the platform hook. The test never
        calls the hook itself."""
        monkeypatch.setattr(kv_cache_spec_registry, "_REGISTRY_KVCACHESPEC_LIST", {})
        monkeypatch.setattr(kv_cache_spec_registry, "_REGISTRY_ROLE_MANAGERS", {})
        monkeypatch.setattr(vllm.platforms, "_current_platform", TpuPlatform)
        hook = MagicMock(wraps=TpuPlatform.register_custom_kv_cache_specs)
        monkeypatch.setattr(TpuPlatform, "register_custom_kv_cache_specs", hook)

        spec = _mamba_spec(RunnerSlotMambaSpec)
        assert KVCacheSpecRegistry.get_manager_class(spec) is RunnerSlotMambaManager
        hook.assert_called_once()
        assert KVCacheSpecRegistry.get_uniform_type_base_spec(spec) is MambaSpec
        assert KVCacheSpecRegistry.get_manager_class(_mamba_spec()) is MambaManager
        # The same hook registers the hybrid-state retention's spec.
        retention_spec = _mamba_spec(HybridRetentionMambaSpec, "align")
        assert (
            KVCacheSpecRegistry.get_manager_class(retention_spec)
            is HybridRetentionMambaManager
        )
        assert (
            KVCacheSpecRegistry.get_uniform_type_base_spec(retention_spec) is MambaSpec
        )
        hook.assert_called_once()

    def test_platform_hook_is_idempotent(self):
        # The hook may run again (another process, another config).
        KVCacheSpecRegistry.get_manager_class(_attn_spec())
        TpuPlatform.register_custom_kv_cache_specs(MagicMock())
        TpuPlatform.register_custom_kv_cache_specs(MagicMock())
        spec = _mamba_spec(RunnerSlotMambaSpec)
        assert KVCacheSpecRegistry.get_manager_class(spec) is RunnerSlotMambaManager

    def test_flag_stays_out_of_compile_cache_key(self):
        # It changes scheduler accounting only; the compiled graph is the same.
        name = "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS"
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert name not in tpu_compiler._tpu_compile_env_factors()

    def test_flag_reaches_ray_workers(self):
        # The flag is read by the runner on every host; Ray copies only VLLM_*
        # and the platform's additional_env_vars to remote workers.
        assert "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS" in TpuPlatform.additional_env_vars

    def test_grouping_keeps_spec_class(self):
        # A spec that lost its subclass while vLLM groups the layers would
        # silently map back to the stock MambaManager.
        vllm_config = MagicMock()
        vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
        specs = {"attn_0": _attn_spec()}
        specs.update(
            {
                f"gdn_{i}": _mamba_spec(RunnerSlotMambaSpec)
                for i in range(NUM_GDN_GROUPS)
            }
        )
        groups = get_kv_cache_groups(vllm_config, specs)
        gdn_groups = [g for g in groups if isinstance(g.kv_cache_spec, MambaSpec)]
        assert gdn_groups
        assert all(type(g.kv_cache_spec) is RunnerSlotMambaSpec for g in gdn_groups)


@pytest.mark.usefixtures("runner_slot_registered")
class TestSchedulerAccounting:
    """vLLM's own KVCacheManager with prefix caching off, as the scheduler
    builds it, with stock GDN/KDA/Mamba-2/Mamba-3 specs and with
    RunnerSlotMambaSpec."""

    def _manager(
        self,
        mamba_spec: MambaSpec,
        num_blocks: int = 131,
        num_mamba_groups: int = NUM_GDN_GROUPS,
    ) -> KVCacheManager:
        groups = [KVCacheGroupSpec(["attn_0"], _attn_spec())]
        groups += [
            KVCacheGroupSpec([f"mamba_{i}"], mamba_spec)
            for i in range(num_mamba_groups)
        ]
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
            _mamba_spec(mamba_type=mamba_type), num_mamba_groups=num_groups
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
    def test_runner_slot_spec_charges_attention_only(
        self, flag_default, mamba_type, num_groups
    ):
        # The spec as the gate hands it to vLLM on the compact layout.
        spec = maybe_runner_slot_mamba_spec(
            _mamba_spec(mamba_type=mamba_type),
            _vllm_config(),
            runner_owns_slots=True,
        )
        assert type(spec) is RunnerSlotMambaSpec
        manager = self._manager(spec, num_mamba_groups=num_groups)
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
        stock = _mamba_spec(mamba_type=mamba_type)
        slot = _mamba_spec(RunnerSlotMambaSpec, mamba_type=mamba_type)

        def concurrency(spec: MambaSpec) -> float:
            groups = [KVCacheGroupSpec(["attn_0"], _attn_spec())]
            groups += [
                KVCacheGroupSpec([f"mamba_{i}"], spec) for i in range(num_groups)
            ]
            config = KVCacheConfig(
                num_blocks=1300, kv_cache_tensors=[], kv_cache_groups=groups
            )
            return get_max_concurrency_for_kv_cache_config(vllm_config, config)

        assert concurrency(stock) == pytest.approx(1300 / (attn_blocks + num_groups))
        assert concurrency(slot) == pytest.approx(1300 / attn_blocks)
        assert slot.max_memory_usage_bytes(vllm_config) == 0
        assert max_memory_usage_bytes(
            vllm_config, [_attn_spec()] + [slot] * num_groups
        ) == _attn_spec().max_memory_usage_bytes(vllm_config)
        # One block-table column, as the stock spec has with caching off.
        assert slot.max_num_blocks_per_req(vllm_config, MAX_MODEL_LEN) == 1
        assert stock.max_num_blocks_per_req(vllm_config, MAX_MODEL_LEN) == 1

    def test_usage_is_attention_usage(self):
        manager = self._manager(_mamba_spec(RunnerSlotMambaSpec))
        assert len(self._fill(manager, 1)) == 1
        assert manager.usage == pytest.approx(10 / 130)

    def test_decode_steps_free_and_refill(self):
        manager = self._manager(_mamba_spec(RunnerSlotMambaSpec))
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
        """Attention-free Mamba-2/Mamba-3 with only a RunnerSlotMambaSpec group
        admits, decodes, and frees cleanly with compact num_blocks = max_reqs + 1."""
        mamba_spec = _mamba_spec(RunnerSlotMambaSpec, mamba_type=MAMBA2)
        config = KVCacheConfig(
            num_blocks=5,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["layers.0", "layers.1"], mamba_spec)],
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
        """Attention-free models have only RunnerSlotMambaSpec groups; keeping
        stock max_memory_usage_bytes avoids ZeroDivisionError in vLLM's
        get_max_concurrency_for_kv_cache_config and reflects the compact pool."""
        vllm_config = _vllm_config(is_attention_free=True)
        vllm_config.model_config.max_model_len = MAX_MODEL_LEN
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        stock = _mamba_spec(mamba_type=MAMBA2)
        slot = _mamba_spec(RunnerSlotMambaSpec, mamba_type=MAMBA2)
        num_blocks = num_groups * 4 + 1
        groups = [KVCacheGroupSpec([f"mamba_{i}"], slot) for i in range(num_groups)]
        config = KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        )
        assert slot.max_memory_usage_bytes(vllm_config) == (
            stock.max_memory_usage_bytes(vllm_config)
        )
        assert slot.max_memory_usage_bytes(vllm_config) == slot.page_size_bytes
        assert (
            max_memory_usage_bytes(vllm_config, [slot] * num_groups)
            == num_groups * slot.page_size_bytes
        )
        assert get_max_concurrency_for_kv_cache_config(
            vllm_config, config
        ) == pytest.approx(num_blocks / num_groups)
        assert slot.max_num_blocks_per_req(vllm_config, MAX_MODEL_LEN) == 1
