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
import functools
import inspect
import re
import sys
import textwrap
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.envs as vllm_envs
from jax.sharding import PartitionSpec
from model_features_test_utils import turn_on
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout, flat_manager_ids
from vllm_torchtpu.layers.adapter.custom_ops import gdn_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
    gdn_attention_core_tpu_pcp_prefill,
)
from vllm_torchtpu.layers.adapter.linear_common import PrequantLinearMethod
from vllm_torchtpu.models.qwen3_5 import GDN_KERNEL_COPY
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture
def cpu_vllm_config_context():
    # These adapter tests use CPU tensors and mocked kernels. They must not
    # require registration of torch's TPU device type just to resolve layout.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


def _mesh():
    return SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})


def _vllm_config(
    *,
    pcp_size: int = 1,
    tp_size: int = 1,
    interleave_size: int = 16,
    block_size: int = 16,
    mamba_page_size_padded: int | None = None,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            tensor_parallel_size=tp_size,
            cp_kv_cache_interleave_size=interleave_size,
            data_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            mamba_block_size=4096,
            mamba_page_size_padded=mamba_page_size_padded,
            mamba_cache_mode=None,
            use_kda_recoverssm=False,
            use_replayssm=False,
        ),
        speculative_config=None,
        num_speculative_tokens=0,
    )


def _gdn_layer():
    """A GDN layer built without __init__, for the tests that run forward.

    Each test sets the projections and head sizes that `_project_inputs`
    reads. The attribute `split_ba` reads, `disable_tp_for_ba_proj`, comes
    from the class default (False), so `split_ba` returns the two chunk views
    of `ba`.
    """
    return VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)


def _qwen35_397b_gdn_attn(prefix: str, *, bias: bool = False, tp_size: int = 1):
    attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
    attn.prefix = prefix
    attn.num_k_heads = 64
    attn.gqa_interleaved_layout = False
    attn.num_v_heads = 64
    attn.tp_size = tp_size
    attn.head_k_dim = 128
    attn.head_v_dim = 128
    attn.conv_kernel_size = 4
    attn.num_spec = 0
    attn.conv1d = SimpleNamespace(
        bias=torch.randn(64) if bias else None,
    )
    attn.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        architecture="Qwen3_5MoeForCausalLM",
    )
    attn.cache_config = SimpleNamespace(
        mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        use_replayssm=False,
    )
    return attn


# A GDN kernel wrapper module whose kernel takes options of its own (shared
# features `gdn_kernel_options` and `gdn_pooled_kernel_options`) and runs
# two-slot checkpoints for the heads `fits` admits; `fit_calls` records the
# heads it is asked about.
_OPTIONS_MODULE = "_gdn_kernel_options_test_wrapper"


def _options_module(monkeypatch, *, fits=True):
    module = types.ModuleType(_OPTIONS_MODULE)
    module.FUSED_CONV1D_GDN_OPTIONS = ("on", "pooled_only")
    module.fit_calls = []

    def two_slot_ckpts_fit(n_kq, n_v, d_k, d_v):
        module.fit_calls.append((n_kq, n_v, d_k, d_v))
        return fits

    module.two_slot_ckpts_fit = two_slot_ckpts_fit
    monkeypatch.setitem(sys.modules, _OPTIONS_MODULE, module)
    return module


def _qwen38_gdn_attn(prefix: str, *, tp_size: int = 1):
    attn = _qwen35_397b_gdn_attn(prefix, tp_size=tp_size)
    attn.num_k_heads = 4
    attn.num_v_heads = 32
    return attn


class TestVllmGatedDeltaNetAttention:
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
        "run_jax_gdn_attention_pcp_tp_prefill"
    )
    def test_pcp_core_updates_only_widened_conv_state_prefix(self, mock_run):
        kernel_size = 4
        conv_state = jnp.arange(2 * kernel_size * 3, dtype=jnp.float32).reshape(
            2, kernel_size, 3
        )
        recurrent_state = jnp.zeros((2, 1, 1, 1), dtype=jnp.float32)
        new_prefix = jnp.full((2, kernel_size - 1, 3), 77, dtype=jnp.float32)
        new_recurrent = jnp.ones_like(recurrent_state)
        output = jnp.zeros((5, 1, 1), dtype=jnp.float32)
        mock_run.return_value = (new_prefix, new_recurrent), output

        new_conv, returned_recurrent, returned_output = (
            gdn_attention_core_tpu_pcp_prefill(
                *(jnp.zeros((1,), dtype=jnp.float32) for _ in range(3)),
                conv_state,
                recurrent_state,
                *(jnp.zeros((1,), dtype=jnp.float32) for _ in range(8)),
                mesh=MagicMock(),
                n_kq=1,
                n_v=1,
                d_k=1,
                d_v=1,
                kernel_size=kernel_size,
                pcp_size=2,
                interleave_size=1,
            )
        )

        kernel_conv_state = mock_run.call_args.args[3]
        assert kernel_conv_state.shape == (2, kernel_size - 1, 3)
        np.testing.assert_array_equal(
            np.asarray(kernel_conv_state), np.asarray(conv_state[:, :-1, :])
        )
        np.testing.assert_array_equal(np.asarray(new_conv[:, :-1, :]), 77)
        np.testing.assert_array_equal(
            np.asarray(new_conv[:, -1:, :]), np.asarray(conv_state[:, -1:, :])
        )
        np.testing.assert_array_equal(
            np.asarray(returned_recurrent), np.asarray(new_recurrent)
        )
        np.testing.assert_array_equal(np.asarray(returned_output), np.asarray(output))

    @pytest.mark.parametrize("interleaved", [False, True])
    @pytest.mark.parametrize(
        ("ssm_cache_dtype", "expected_dtype"),
        [
            ("float32", jnp.float32),
            ("bfloat16", jnp.bfloat16),
        ],
    )
    @pytest.mark.parametrize("projection_dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
        return_value=8,
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
    )
    def test_pooled_pcp_impl_uses_donation_and_copy_writeback(
        self,
        mock_get_pcp_mesh,
        _mock_get_pcp_world_size,
        ssm_cache_dtype,
        expected_dtype,
        projection_dtype,
        interleaved,
        cpu_vllm_config_context,
    ):
        attn = _qwen35_397b_gdn_attn("copy_test_layer")
        attn.gqa_interleaved_layout = interleaved
        attn.cache_config.mamba_ssm_cache_dtype = ssm_cache_dtype
        mock_get_pcp_mesh.return_value = SimpleNamespace(shape={"pcp": 8, "tp": 1})
        pool = torch.zeros((4, 8), dtype=torch.float32)
        pool_alias = pool.view_as(pool)
        original_storage = pool.untyped_storage().data_ptr()

        def fake_op(*_args, **_kwargs):
            output = torch.ones((2, 64, 128), dtype=torch.float32)
            return torch.full_like(pool, 7), output, output + 1

        fake_jax_op = MagicMock(side_effect=fake_op)
        with (
            set_vllm_model_wrapper_context(
                mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_pcp_jax_op,
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "run_jax_gdn_attention_pooled_pcp_prefill_projection",
            ) as mock_run,
        ):
            mock_run.return_value = (MagicMock(), MagicMock(), MagicMock())
            pooled_pcp_impl = attn._build_pooled_pcp_gdn_op()
            mock_pcp_jax_op.call_args.args[1](*([MagicMock()] * 14))

        weight_scale = (
            torch.ones(192) if projection_dtype == torch.float8_e4m3fn else None
        )
        output, z = pooled_pcp_impl(
            torch.zeros((2, 64)),
            torch.zeros((192, 64), dtype=projection_dtype),
            weight_scale,
            torch.zeros((2, 64)),
            torch.zeros((2, 64)),
            pool,
            torch.zeros((64, 1, 4)),
            None,
            torch.zeros(64),
            torch.zeros(64),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )

        assert mock_pcp_jax_op.call_args.kwargs["donate_argnums"] == (4,)
        assert mock_run.call_args.kwargs["recurrent_state_dtype"] == jnp.dtype(
            expected_dtype
        )
        op_args = fake_jax_op.call_args.args
        assert op_args[4] is pool
        assert op_args[13] is weight_scale
        # No prefill checkpoint operands were given.
        assert op_args[14:] == (None, None)
        # Optional bias/scale must not shift the runtime pool donation index.
        assert [arg for arg in op_args if arg is not None][4] is pool
        fake_pool, fake_output, fake_z = fake_jax_op.register_fake.call_args.args[0](
            *op_args
        )
        assert fake_pool.shape == pool.shape
        assert fake_output.shape == fake_z.shape == output.shape
        assert "gqa_interleaved_layout" not in mock_run.call_args.kwargs
        assert pool.untyped_storage().data_ptr() == original_storage
        assert torch.all(pool_alias == 7)
        assert torch.all(output == 1)
        assert torch.all(z == 2)

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
        return_value=8,
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
    )
    def test_pooled_pcp_seq_on_lane_uses_native_pool_layout(
        self, mock_get_pcp_mesh, _mock_get_pcp_world_size, monkeypatch
    ):
        vllm_envs.disable_envs_cache()
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
        attn = _qwen35_397b_gdn_attn("seq_on_lane_test_layer")
        mock_get_pcp_mesh.return_value = SimpleNamespace(shape={"pcp": 8, "tp": 1})
        vllm_config = _vllm_config(pcp_size=8, block_size=4096)
        captured = {}

        def fake_pcp_jax_op(_name, wrapped_fn, **_kwargs):
            captured["wrapped_fn"] = wrapped_fn
            return MagicMock()

        raw_pool = jnp.zeros((8, 2, 32, 4, 256), dtype=jnp.float8_e4m3fn)

        def fake_run(*args, **kwargs):
            captured["pooled_state"] = args[5]
            captured["pool_block_tokens"] = kwargs["pool_block_tokens"]
            return args[5], MagicMock(), MagicMock()

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=vllm_config),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                side_effect=fake_pcp_jax_op,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "run_jax_gdn_attention_pooled_pcp_prefill_projection",
                side_effect=fake_run,
            ),
        ):
            attn._build_pooled_pcp_gdn_op()
            args = [MagicMock()] * 14
            args[4] = raw_pool  # Pool is the donated argument; scale is last.
            new_pool, _, _ = captured["wrapped_fn"](*args)

        assert captured["pooled_state"].shape == raw_pool.shape
        assert captured["pool_block_tokens"] == 4096
        assert new_pool.shape == raw_pool.shape

    def test_get_kv_cache_spec_localizes_gdn_state_for_pcp(self):
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.get_state_dtype = lambda: (torch.bfloat16, torch.float32)

        full_spec = attn.get_kv_cache_spec(_vllm_config(pcp_size=1))
        local_spec = attn.get_kv_cache_spec(_vllm_config(pcp_size=8))

        assert isinstance(full_spec, MambaSpec)
        assert isinstance(local_spec, MambaSpec)
        assert local_spec.shapes[0][:-1] == full_spec.shapes[0][:-1]
        assert local_spec.shapes[0][-1] == full_spec.shapes[0][-1] // 8
        assert local_spec.shapes[1][0] == full_spec.shapes[1][0] // 8
        assert local_spec.shapes[1][1:] == full_spec.shapes[1][1:]
        assert local_spec.page_size_bytes == full_spec.page_size_bytes // 8

    def test_get_kv_cache_spec_accounts_for_replicated_kq_heads(self):
        attn = _qwen38_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.get_state_dtype = lambda: (torch.bfloat16, torch.float32)

        full_spec = attn.get_kv_cache_spec(_vllm_config(pcp_size=1))
        local_spec = attn.get_kv_cache_spec(_vllm_config(pcp_size=8))

        assert isinstance(full_spec, MambaSpec)
        assert isinstance(local_spec, MambaSpec)
        assert full_spec.shapes[0][-1] == 5120
        assert local_spec.shapes[0][-1] == 768
        assert local_spec.shapes[0][:-1] == full_spec.shapes[0][:-1]
        assert full_spec.shapes[1][0] == 32
        assert local_spec.shapes[1] == (4, 128, 128)
        assert local_spec.page_size_bytes == (3 * 768 * 2 + 4 * 128 * 128 * 4)

    def test_get_kv_cache_spec_drops_full_unpadded_padding_after_localizing(self):
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.get_state_dtype = lambda: (torch.bfloat16, torch.float32)
        full_spec = attn.get_kv_cache_spec(_vllm_config(pcp_size=1))
        assert isinstance(full_spec, MambaSpec)

        local_spec = attn.get_kv_cache_spec(
            _vllm_config(pcp_size=8, mamba_page_size_padded=full_spec.page_size_bytes)
        )

        assert isinstance(local_spec, MambaSpec)
        assert local_spec.page_size_padded is None
        assert local_spec.page_size_bytes == full_spec.page_size_bytes // 8

    def test_get_kv_cache_spec_rejects_dim_first_state_for_pcp(self):
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.get_state_dtype = lambda: (torch.bfloat16, torch.float32)

        with (
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "is_conv_state_dim_first",
                return_value=True,
            ),
            pytest.raises(NotImplementedError, match="VLLM_SSM_CONV_STATE_LAYOUT=SD"),
        ):
            attn.get_kv_cache_spec(_vllm_config(pcp_size=8))

    def test_init_builds_only_regular_gdn_op_without_pcp(self):
        regular_op = MagicMock()
        pooled_op = MagicMock()

        with (
            patch.object(VllmGatedDeltaNetAttention, "_create_conv1d"),
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "QwenGatedDeltaNetAttention.__init__",
                return_value=None,
            ),
            patch.object(
                VllmGatedDeltaNetAttention, "_build_gdn_op", return_value=regular_op
            ) as mock_build,
            patch.object(
                VllmGatedDeltaNetAttention,
                "_build_pooled_gdn_op",
                return_value=pooled_op,
            ) as mock_build_pooled,
        ):
            attn = VllmGatedDeltaNetAttention()

        mock_build.assert_called_once_with()
        mock_build_pooled.assert_called_once_with(block_major=False)
        assert attn.gdn_op is regular_op
        assert attn.gdn_pooled_op is pooled_op
        assert not attn._pcp_streaming_configured
        assert attn.gdn_pcp_op is None
        assert attn.gdn_pooled_pcp_op is None

    def test_init_builds_pcp_gdn_op_when_pcp_enabled(self):
        regular_op = MagicMock()
        pooled_op = MagicMock()
        pcp_op = MagicMock()
        pooled_pcp_op = MagicMock()

        with (
            patch.object(VllmGatedDeltaNetAttention, "_create_conv1d"),
            set_vllm_model_wrapper_context(
                mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "QwenGatedDeltaNetAttention.__init__",
                return_value=None,
            ),
            patch.object(
                VllmGatedDeltaNetAttention,
                "_build_gdn_op",
                side_effect=[regular_op, pcp_op],
            ) as mock_build,
            patch.object(
                VllmGatedDeltaNetAttention,
                "_build_pooled_gdn_op",
                return_value=pooled_op,
            ) as mock_build_pooled,
            patch.object(
                VllmGatedDeltaNetAttention,
                "_build_pooled_pcp_gdn_op",
                return_value=pooled_pcp_op,
            ) as mock_build_pooled_pcp,
        ):
            attn = VllmGatedDeltaNetAttention()

        assert mock_build.call_args_list == [call(), call(pcp_streaming=True)]
        mock_build_pooled.assert_called_once_with(block_major=False)
        mock_build_pooled_pcp.assert_called_once_with(block_major=False)
        assert attn.gdn_op is regular_op
        assert attn.gdn_pooled_op is pooled_op
        assert attn._pcp_streaming_configured
        assert attn.gdn_pcp_op is pcp_op
        assert attn.gdn_pooled_pcp_op is pooled_pcp_op

    @pytest.mark.parametrize(
        ("ssm_cache_dtype", "expected_dtype"),
        [
            ("float32", jnp.float32),
            ("bfloat16", jnp.bfloat16),
        ],
    )
    def test_pooled_op_reads_block_size_at_call_time(
        self, ssm_cache_dtype, expected_dtype, cpu_vllm_config_context
    ):
        """The pooled op must not freeze cache_config.block_size at build.

        Hybrid models construct GDN layers during load_model(), but the
        executor only calls update_block_size_for_backend() afterwards, so
        the value visible at build time is the pre-adjustment one. Binding
        it then makes the kernel run at the input block size while the pool
        was built at the derived one, tripping
        `pool_block_tokens % recurrent_state.shape[1]` inside the kernel.
        Only reproduces when --block-size is not passed explicitly, which
        is why every earlier unified-pool run missed it.
        """
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.cache_config.mamba_ssm_cache_dtype = ssm_cache_dtype
        # Pre-adjustment value, i.e. what a GDN layer sees during load.
        vllm_config = _vllm_config(block_size=16)
        captured = {}

        def fake_jax_op(_name, wrapped_fn, **_kwargs):
            captured["wrapped_fn"] = wrapped_fn
            return MagicMock()

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=vllm_config),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                side_effect=fake_jax_op,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "gdn_attention_pooled_core_tpu",
            ) as mock_core,
        ):
            attn._build_pooled_gdn_op()

            # The executor finalizes the manager block size only after
            # load_model() has already built every GDN layer.
            vllm_config.cache_config.block_size = 256
            captured["wrapped_fn"](*([MagicMock()] * 12))

        assert mock_core.call_args.kwargs["pool_block_tokens"] == 256
        assert mock_core.call_args.kwargs["recurrent_state_dtype"] == jnp.dtype(
            expected_dtype
        )

    def test_pooled_impl_forwards_every_operand_the_forward_passes(
        self, cpu_vllm_config_context
    ):
        """`gdn_impl` must accept exactly what `forward` calls it with.

        The pooled operand list is threaded through four layers (forward ->
        gdn_impl -> jax_op/wrapped_fn -> the pooled runner), and an arity
        mismatch between them is invisible until torch.compile traces
        `gdn_impl` on device — a very expensive way to learn about a missing
        parameter. Calling it with the full positional list here catches it
        on CPU instead.
        """
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        pool = torch.zeros((4, 8), dtype=torch.float32)
        captured = {}

        def fake_op(*args, **kwargs):
            captured["args"] = args
            return torch.zeros_like(pool), torch.zeros((2, 64, 128))

        fake_jax_op = MagicMock(side_effect=fake_op)
        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ),
        ):
            gdn_impl = attn._build_pooled_gdn_op()

        # Mirrors the operand order at the forward's call site, ending with
        # slot_read_offsets, the per-checkpoint block indices and the prefill
        # checkpoint offsets and block ids.
        operands = (
            torch.zeros((2, 64)),  # mixed_qkv
            torch.zeros((2, 64)),  # b
            torch.zeros((2, 64)),  # a
            pool,  # recurrent_state
            torch.zeros((64, 1, 4)),  # conv_weight
            None,  # conv_bias
            torch.zeros(64),  # A_log
            torch.zeros(64),  # dt_bias
            torch.zeros(2, dtype=torch.int32),  # state_indices
            torch.zeros(3, dtype=torch.int32),  # query_start_loc
            torch.zeros(3, dtype=torch.int32),  # request_distribution
            torch.zeros(2, dtype=torch.int32),  # seq_lens
            torch.zeros(2, dtype=torch.int32),  # slot_read_offsets
            torch.zeros((2, 5), dtype=torch.int32),  # ckpt_indices
            torch.zeros(2, dtype=torch.int32),  # prefill_ckpt_offsets
            torch.full((2,), -1, dtype=torch.int32),  # prefill_ckpt_indices
        )
        gdn_impl(*operands)

        # Nothing silently dropped on the way to the kernel, and mismatched
        # operand counts fail on CPU rather than slipping through `*args`.
        assert len(captured["args"]) == len(operands)
        assert captured["args"][-1] is operands[-1]
        with pytest.raises(TypeError):
            gdn_impl(*operands, torch.zeros(1))
        with pytest.raises(TypeError):
            gdn_impl(*operands[:11])

    def test_pooled_op_is_shared_by_layers_with_one_kernel_config(
        self, cpu_vllm_config_context, monkeypatch
    ):
        """Every op exports its kernel on its own, so layers must share one.

        One op per layer re-exported the identical kernel for each GDN layer
        at every compile bucket, which dominated cold-start FX interpretation.
        A layer built while the process serves another GDN kernel module
        (`model_features.SharedFeatures.gdn_kernel_module`) gets its own op.
        """
        attn0 = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn1 = _qwen35_397b_gdn_attn("language_model.model.layers.1.linear_attn")
        spec_attn = _qwen35_397b_gdn_attn("language_model.model.layers.2.linear_attn")
        spec_attn.num_spec = 3
        copy_attn = _qwen35_397b_gdn_attn("language_model.model.layers.4.linear_attn")

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                side_effect=lambda *args, **kwargs: MagicMock(),
            ) as mock_jax_op,
        ):
            for attn in (attn0, attn1, spec_attn):
                attn._build_pooled_gdn_op()
            turn_on(monkeypatch, gdn_kernel_module=GDN_KERNEL_COPY)
            copy_attn._build_pooled_gdn_op()

        names = [c.args[0] for c in mock_jax_op.call_args_list]
        assert len(names) == 3
        assert len(set(names)) == 3
        assert all(re.fullmatch(r"pallas::gdn_attention_pooled_\d+", n) for n in names)

    def test_build_gdn_op_keeps_regular_jax_op_per_layer(self):
        attn0 = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn1 = _qwen35_397b_gdn_attn("language_model.model.layers.30.linear_attn")
        fake_jax_op = MagicMock()

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_jax_op,
        ):
            attn0._build_gdn_op()
            attn1._build_gdn_op()

        assert mock_jax_op.call_count == 2
        assert mock_jax_op.call_args_list[0].args[0] == (
            "pallas::gdn_attention_language_model_model_layers_0_linear_attn"
        )
        assert mock_jax_op.call_args_list[1].args[0] == (
            "pallas::gdn_attention_language_model_model_layers_30_linear_attn"
        )
        assert fake_jax_op.register_fake.call_count == 2

    def test_ops_bake_in_the_kernel_options(self, cpu_vllm_config_context, monkeypatch):
        """Each op passes its own options from the shared features to the
        kernel; the options are part of the pooled op's key."""
        _options_module(monkeypatch)
        turn_on(
            monkeypatch,
            gdn_kernel_module=_OPTIONS_MODULE,
            gdn_kernel_options=(("on", True),),
            gdn_pooled_kernel_options=(("pooled_only", True),),
        )
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.num_spec = 3
        built = {}

        def fake_jax_op(name, wrapped_fn, **_kwargs):
            built[name] = wrapped_fn
            return MagicMock()

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                side_effect=fake_jax_op,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "gdn_attention_pooled_core_tpu",
            ) as mock_core,
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "get_shared_mamba_jax_op",
                wraps=gdn_attention_op.get_shared_mamba_jax_op,
            ) as shared_op,
        ):
            attn._build_gdn_op()
            attn._build_pooled_gdn_op()
            (pooled_fn,) = [
                fn
                for name, fn in built.items()
                if name.startswith("pallas::gdn_attention_pooled_")
            ]
            pooled_fn(*([MagicMock()] * 12))

        (dense_fn,) = [
            fn
            for name, fn in built.items()
            if not name.startswith("pallas::gdn_attention_pooled_")
        ]
        assert dense_fn.keywords["kernel_options"] == (("on", True),)
        pooled_options = (("on", True), ("pooled_only", True))
        assert mock_core.call_args.kwargs["kernel_options"] == pooled_options
        assert shared_op.call_args.args[1][-2:] == (_OPTIONS_MODULE, pooled_options)

    @pytest.mark.parametrize(
        ("two_slot", "num_spec", "passed"),
        [(True, 3, True), (True, 2, True), (True, 1, False), (False, 3, False)],
    )
    def test_pooled_op_passes_two_slot_ckpts(
        self, two_slot, num_spec, passed, cpu_vllm_config_context, monkeypatch
    ):
        """The pooled op passes `two_slot_ckpts=True` whenever the layer keeps
        two state blocks per request, on top of the features' options; the
        dense op never does."""
        _options_module(monkeypatch)
        turn_on(
            monkeypatch,
            gdn_kernel_module=_OPTIONS_MODULE,
            gdn_two_slot_ckpts=two_slot,
            gdn_pooled_kernel_options=(("pooled_only", True),),
        )
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.num_spec = num_spec
        built = {}

        def fake_jax_op(name, wrapped_fn, **_kwargs):
            built[name] = wrapped_fn
            return MagicMock()

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                side_effect=fake_jax_op,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "gdn_attention_pooled_core_tpu",
            ) as mock_core,
        ):
            attn._build_gdn_op()
            attn._build_pooled_gdn_op()
            (pooled_fn,) = [
                fn
                for name, fn in built.items()
                if name.startswith("pallas::gdn_attention_pooled_")
            ]
            pooled_fn(*([MagicMock()] * 12))

        (dense_fn,) = [
            fn
            for name, fn in built.items()
            if not name.startswith("pallas::gdn_attention_pooled_")
        ]
        assert dense_fn.keywords["kernel_options"] == ()
        expected = (("pooled_only", True),)
        if passed:
            expected = (("pooled_only", True), ("two_slot_ckpts", True))
        assert mock_core.call_args.kwargs["kernel_options"] == expected

    @pytest.mark.parametrize(
        "features",
        [
            dict(gdn_kernel_options=(("two_slot_ckpts", True),)),
            dict(gdn_pooled_kernel_options=(("two_slot_ckpts", False),)),
        ],
    )
    def test_kernel_options_cannot_set_two_slot_ckpts(self, features, monkeypatch):
        _options_module(monkeypatch)
        turn_on(monkeypatch, gdn_kernel_module=_OPTIONS_MODULE, **features)
        with pytest.raises(ValueError, match="cannot set two_slot_ckpts"):
            gdn_attention_op.gdn_kernel_options(pooled=True)

    @pytest.mark.parametrize(
        ("two_slot", "num_spec", "blocks"),
        [(True, 3, 1), (True, 2, 1), (True, 1, 1), (False, 3, 3)],
    )
    def test_two_slot_ckpts_declare_one_speculative_block(
        self, two_slot, num_spec, blocks, monkeypatch
    ):
        """Two state blocks per request, from two drafts up: the speculative
        block holds the window's last state."""
        _options_module(monkeypatch)
        turn_on(
            monkeypatch,
            gdn_kernel_module=_OPTIONS_MODULE,
            gdn_two_slot_ckpts=two_slot,
        )
        attn = _qwen38_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.num_spec = num_spec
        attn.get_state_dtype = lambda: (torch.float32, torch.float32)
        vllm_config = _vllm_config()
        vllm_config.num_speculative_tokens = num_spec

        spec = attn.get_kv_cache_spec(vllm_config)

        assert isinstance(spec, MambaSpec)
        assert spec.num_speculative_blocks == blocks

    @pytest.mark.parametrize(
        ("kernel_module", "fits", "match"),
        [
            # kernels/gdn/v3 runs no two-slot checkpoints.
            (None, True, "kernels.gdn.v3.wrapper does not"),
            # A kernel module that runs them, but not for these heads.
            (_OPTIONS_MODULE, False, "2 key and 16 value heads"),
        ],
    )
    def test_two_slot_ckpts_need_a_kernel_that_runs_them(
        self, kernel_module, fits, match, monkeypatch
    ):
        """The kernel module is asked about each rank's heads: at TP=2, half
        of the 4 key and 32 value heads, then the key and value head sizes."""
        module = _options_module(monkeypatch, fits=fits)
        features = dict(gdn_two_slot_ckpts=True)
        if kernel_module is not None:
            features["gdn_kernel_module"] = kernel_module
        turn_on(monkeypatch, **features)
        attn = _qwen38_gdn_attn("language_model.model.layers.0.linear_attn", tp_size=2)
        attn.head_v_dim = 64
        attn.num_spec = 3
        attn.get_state_dtype = lambda: (torch.float32, torch.float32)
        vllm_config = _vllm_config(tp_size=2)
        vllm_config.num_speculative_tokens = 3

        with pytest.raises(ValueError, match=match):
            attn.get_kv_cache_spec(vllm_config)
        expected = [] if kernel_module is None else [(2, 16, 128, 64)]
        assert module.fit_calls == expected

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
        return_value=8,
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
    )
    def test_build_gdn_op_keeps_pcp_jax_op_per_layer(
        self, mock_get_pcp_mesh, _mock_get_pcp_world_size
    ):
        attn0 = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn1 = _qwen35_397b_gdn_attn("language_model.model.layers.30.linear_attn")
        fake_jax_op = MagicMock()
        pcp_mesh = SimpleNamespace(shape={"pcp": 8, "tp": 1})
        mock_get_pcp_mesh.return_value = pcp_mesh

        with (
            set_vllm_model_wrapper_context(
                mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_pcp_jax_op,
        ):
            attn0._build_gdn_op(pcp_streaming=True)
            attn1._build_gdn_op(pcp_streaming=True)

        assert mock_pcp_jax_op.call_count == 2
        assert mock_pcp_jax_op.call_args_list[0].args[0] == (
            "pallas::gdn_attention_pcp_language_model_model_layers_0_linear_attn"
        )
        assert mock_pcp_jax_op.call_args_list[1].args[0] == (
            "pallas::gdn_attention_pcp_language_model_model_layers_30_linear_attn"
        )
        assert mock_pcp_jax_op.call_args_list[0].kwargs["mesh"] is pcp_mesh
        assert mock_pcp_jax_op.call_args_list[1].kwargs["mesh"] is pcp_mesh
        assert mock_pcp_jax_op.call_args_list[0].kwargs["input_partition_specs"][
            3
        ] == PartitionSpec(None, None, ("tp", "pcp"))
        assert mock_pcp_jax_op.call_args_list[0].kwargs["input_partition_specs"][
            4
        ] == PartitionSpec(None, ("tp", "pcp"), None, None)
        assert mock_pcp_jax_op.call_args_list[0].kwargs["output_partition_specs"][
            :2
        ] == (
            PartitionSpec(None, None, ("tp", "pcp")),
            PartitionSpec(None, ("tp", "pcp"), None, None),
        )
        mock_get_pcp_mesh.assert_has_calls(
            [
                call(axis_name="pcp", tp_axis_name="tp"),
                call(axis_name="pcp", tp_axis_name="tp"),
            ]
        )
        assert fake_jax_op.register_fake.call_count == 2

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
        return_value=8,
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
    )
    def test_pcp_compact_and_unified_ops_construct_with_mtp_k1(
        self, mock_get_pcp_mesh, _mock_get_pcp_world_size, cpu_vllm_config_context
    ):
        attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
        attn.num_spec = 1
        mock_get_pcp_mesh.return_value = SimpleNamespace(shape={"pcp": 8, "tp": 1})
        fake_jax_op = MagicMock()

        with (
            set_vllm_model_wrapper_context(
                mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ),
        ):
            compact_op = attn._build_gdn_op(pcp_streaming=True)
            unified_op = attn._build_pooled_pcp_gdn_op()

        assert callable(compact_op)
        assert callable(unified_op)

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
        return_value=8,
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
    )
    def test_pcp_ops_construct_with_replicated_kq_heads(
        self, mock_get_pcp_mesh, _mock_get_pcp_world_size, cpu_vllm_config_context
    ):
        attn = _qwen38_gdn_attn("language_model.model.layers.0.linear_attn")
        mock_get_pcp_mesh.return_value = SimpleNamespace(shape={"pcp": 8, "tp": 1})
        fake_jax_op = MagicMock()

        with (
            set_vllm_model_wrapper_context(
                mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_pcp_jax_op,
        ):
            compact_op = attn._build_gdn_op(pcp_streaming=True)
            unified_op = attn._build_pooled_pcp_gdn_op()

        assert callable(compact_op)
        assert callable(unified_op)
        assert mock_pcp_jax_op.call_count == 2
        compact_wrapped_fn = mock_pcp_jax_op.call_args_list[0].args[1]
        assert compact_wrapped_fn.keywords["n_kq"] == 4
        assert compact_wrapped_fn.keywords["n_v"] == 32
        assert compact_wrapped_fn.keywords["pcp_size"] == 8

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
        return_value=4,
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
    )
    def test_pcp4_tp2_ops_preserve_replicated_kq_geometry(
        self, mock_get_pcp_mesh, _mock_get_pcp_world_size, cpu_vllm_config_context
    ):
        attn = _qwen38_gdn_attn("language_model.model.layers.0.linear_attn", tp_size=2)
        pcp_mesh = SimpleNamespace(shape={"pcp": 4, "tp": 2})
        mock_get_pcp_mesh.return_value = pcp_mesh
        fake_jax_op = MagicMock()

        with (
            set_vllm_model_wrapper_context(
                mesh=_mesh(), vllm_config=_vllm_config(pcp_size=4, tp_size=2)
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
                "pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_pcp_jax_op,
        ):
            compact_op = attn._build_gdn_op(pcp_streaming=True)
            unified_op = attn._build_pooled_pcp_gdn_op()

        assert callable(compact_op)
        assert callable(unified_op)
        assert mock_pcp_jax_op.call_count == 2
        compact_wrapped_fn = mock_pcp_jax_op.call_args_list[0].args[1]
        assert compact_wrapped_fn.keywords["n_kq"] == 2
        assert compact_wrapped_fn.keywords["n_v"] == 16
        assert compact_wrapped_fn.keywords["pcp_size"] == 4
        pooled_specs = mock_pcp_jax_op.call_args_list[1].kwargs
        assert pooled_specs["mesh"] is pcp_mesh
        assert pooled_specs["input_partition_specs"] == (
            PartitionSpec("pcp", None),
            PartitionSpec("tp"),
            PartitionSpec("pcp", "tp"),
            PartitionSpec("pcp", "tp"),
            PartitionSpec(("tp", "pcp")),
            PartitionSpec("tp"),
            None,
            PartitionSpec("tp"),
            PartitionSpec("tp"),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec("tp"),
            PartitionSpec(),
            PartitionSpec(),
        )
        assert pooled_specs["output_partition_specs"] == (
            PartitionSpec(("tp", "pcp")),
            PartitionSpec("pcp", "tp", None),
            PartitionSpec("pcp", "tp", None),
        )

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_cuda_lora(self, mock_get_forward_context):
        attn = _gdn_layer()
        attn.num_spec = 0
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"

        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()

        attn.in_proj_qkv = MagicMock()
        attn.in_proj_z = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)

        attn.in_proj_qkv.return_value = (torch.randn(num_tokens, 96), None)
        attn.in_proj_z.return_value = (torch.randn(num_tokens, 64), None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)

        norm_out = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = norm_out
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)
        attn.gdn_op.return_value = torch.randn(num_tokens, 4, 16)

        mock_fc = MagicMock()
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.use_pcp_streaming = False
        mock_attn_metadata.seq_lens = torch.ones(2)
        mock_attn_metadata.block_tables = torch.tensor([5, 6, 7, 8])
        # None exercises the legacy block_tables[:, 0] fallback used by
        # narrow unit tests; runtime Mamba metadata usually provides explicit
        # block-table-derived state indices.
        mock_attn_metadata.mamba_state_indices = None
        mock_attn_metadata.query_start_loc = torch.zeros(2)
        mock_attn_metadata.request_distribution = torch.zeros(3)
        # Non-spec path: the runner leaves these unset (None) unless
        # speculative decoding is active.
        mock_attn_metadata.mamba_request_distribution = None
        mock_attn_metadata.mamba_slot_read_offsets = None
        mock_attn_metadata.mamba_prefill_ckpt_offsets = None
        mock_fc.attn_metadata = {"test_layer": mock_attn_metadata}
        mock_get_forward_context.return_value = mock_fc

        output = attn.forward(hidden_states)

        attn.in_proj_qkv.assert_called_once_with(hidden_states)
        attn.in_proj_z.assert_called_once_with(hidden_states)
        attn.in_proj_ba.assert_called_once_with(hidden_states)

        assert attn.gdn_op.call_count == 1
        core_args = attn.gdn_op.call_args[0]

        assert core_args[0].shape == (num_tokens, 96)  # mixed_qkv
        assert core_args[1].shape == (num_tokens, 16)  # b
        assert core_args[2].shape == (num_tokens, 16)  # a
        assert core_args[3] is attn.kv_cache[0]
        assert core_args[4] is attn.kv_cache[1]
        assert core_args[5] is attn.conv1d.weight
        assert core_args[6] is attn.conv1d.bias
        assert core_args[7] is attn.A_log
        assert core_args[8] is attn.dt_bias
        assert torch.all(core_args[9] == torch.tensor([5, 7], dtype=torch.int32))
        assert core_args[10] is mock_attn_metadata.query_start_loc
        assert core_args[11] is mock_attn_metadata.request_distribution

        attn.norm.assert_called_once()
        # Verify z was correctly reshaped: [num_tokens, -1, head_v_dim]
        assert attn.norm.call_args[0][1].shape == (num_tokens, 4, 16)

        attn.out_proj.assert_called_once()
        # Verify reshaped output from norm went to out_proj
        assert attn.out_proj.call_args[0][0].shape == (num_tokens, 64)

        assert torch.all(output == 5)

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_uses_canonical_projection_for_interleaved_checkpoint(
        self, mock_get_forward_context
    ):
        attn = _gdn_layer()
        attn.num_spec = 0
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.num_k_heads = 4
        attn.head_k_dim = 8
        attn.value_dim = 64
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = True

        # Minimal additions for TorchTPU
        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()

        # Mocks for non-LoRA GQA path
        attn.in_proj_qkvz = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)

        mixed_qkv = torch.randn(num_tokens, 128)
        z = torch.randn(num_tokens, 4, 16)
        b = torch.randn(num_tokens, 4)
        a = torch.randn(num_tokens, 4)
        attn.in_proj_qkvz.return_value = (
            torch.cat((mixed_qkv, z.flatten(1)), dim=-1),
            None,
        )
        attn.in_proj_ba.return_value = (torch.cat((b, a), dim=-1), None)

        norm_out = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = norm_out
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)
        attn.gdn_op.return_value = torch.randn(num_tokens, 4, 16)

        mock_fc = MagicMock()
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.use_pcp_streaming = False
        mock_attn_metadata.seq_lens = torch.ones(2)
        mock_attn_metadata.block_tables = torch.tensor([5, 6, 7, 8])
        # None exercises the legacy block_tables[:, 0] fallback used by
        # narrow unit tests; runtime Mamba metadata usually provides explicit
        # block-table-derived state indices.
        mock_attn_metadata.mamba_state_indices = None
        mock_attn_metadata.query_start_loc = torch.zeros(2)
        mock_attn_metadata.request_distribution = torch.zeros(3)
        # Non-spec path: the runner leaves these unset (None) unless
        # speculative decoding is active.
        mock_attn_metadata.mamba_request_distribution = None
        mock_attn_metadata.mamba_slot_read_offsets = None
        mock_attn_metadata.mamba_prefill_ckpt_offsets = None
        mock_fc.attn_metadata = {"test_layer": mock_attn_metadata}
        mock_get_forward_context.return_value = mock_fc

        output = attn.forward(hidden_states)

        attn.in_proj_qkvz.assert_called_once_with(hidden_states)
        attn.in_proj_ba.assert_called_once_with(hidden_states)

        assert attn.gdn_op.call_count == 1
        core_args = attn.gdn_op.call_args[0]

        torch.testing.assert_close(core_args[0], mixed_qkv)
        torch.testing.assert_close(core_args[1], b)
        torch.testing.assert_close(core_args[2], a)
        assert core_args[3] is attn.kv_cache[0]
        assert core_args[4] is attn.kv_cache[1]
        assert core_args[5] is attn.conv1d.weight
        assert core_args[6] is attn.conv1d.bias
        assert core_args[7] is attn.A_log
        assert core_args[8] is attn.dt_bias
        assert torch.all(core_args[9] == torch.tensor([5, 7], dtype=torch.int32))
        assert core_args[10] is mock_attn_metadata.query_start_loc
        assert core_args[11] is mock_attn_metadata.request_distribution

        attn.norm.assert_called_once()
        # Verify unpacked z is natively used
        assert attn.norm.call_args[0][1].shape == (num_tokens, 4, 16)

        attn.out_proj.assert_called_once()
        assert attn.out_proj.call_args[0][0].shape == (num_tokens, 64)

        assert torch.all(output == 5)

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_uses_compact_mamba_state_indices(self, mock_get_forward_context):
        """Compact mamba: when attn_metadata.mamba_state_indices is set, the op
        passes it through verbatim and ignores block_tables[:, 0]."""
        attn = _gdn_layer()
        attn.num_spec = 0
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = True

        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()

        attn.in_proj_qkv = MagicMock()
        attn.in_proj_z = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)

        attn.in_proj_qkv.return_value = (torch.randn(num_tokens, 96), None)
        attn.in_proj_z.return_value = (torch.randn(num_tokens, 64), None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)
        attn.norm.return_value = torch.randn(num_tokens, 4, 16)
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)
        attn.gdn_op.return_value = torch.randn(num_tokens, 4, 16)

        mock_fc = MagicMock()
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.use_pcp_streaming = False
        mock_attn_metadata.seq_lens = torch.ones(2)
        # block_tables would yield [5, 7] via the fallback; the compact slot
        # ids [3, 1] must win instead.
        mock_attn_metadata.block_tables = torch.tensor([5, 6, 7, 8])
        mock_attn_metadata.mamba_state_indices = torch.tensor([3, 1], dtype=torch.int32)
        mock_attn_metadata.query_start_loc = torch.zeros(2)
        mock_attn_metadata.request_distribution = torch.zeros(3)
        # Non-spec path: the runner leaves these unset (None) unless
        # speculative decoding is active.
        mock_attn_metadata.mamba_request_distribution = None
        mock_attn_metadata.mamba_slot_read_offsets = None
        mock_attn_metadata.mamba_prefill_ckpt_offsets = None
        mock_fc.attn_metadata = {"test_layer": mock_attn_metadata}
        mock_get_forward_context.return_value = mock_fc

        attn.forward(hidden_states)

        assert attn.gdn_op.call_count == 1
        core_args = attn.gdn_op.call_args[0]
        assert torch.all(core_args[9] == torch.tensor([3, 1], dtype=torch.int32))

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_rank",
        return_value=1,
    )
    def test_forward_uses_native_gdn_pcp_op_for_pcp_prefill(
        self, _mock_rank, mock_get_forward_context
    ):
        attn = _gdn_layer()
        attn.num_spec = 1
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = True

        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()
        attn.gdn_pcp_op = MagicMock()

        attn.in_proj_qkv = MagicMock()
        attn.in_proj_z = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)
        output = torch.zeros(5, 64)

        mixed_local = torch.full((num_tokens, 96), -1.0)
        b_local = torch.full((num_tokens, 16), -2.0)
        a_local = torch.full((num_tokens, 16), -3.0)
        attn.in_proj_qkv.return_value = (mixed_local, None)
        attn.in_proj_z.return_value = (torch.randn(num_tokens, 64), None)
        attn.in_proj_ba.return_value = (torch.cat((b_local, a_local), dim=-1), None)
        attn.norm.side_effect = lambda core, _z: core
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)
        native_output = torch.stack(
            [
                torch.full((64,), 10.0),
                torch.full((64,), 11.0),
                torch.full((64,), 12.0),
                torch.full((64,), 13.0),
            ]
        )
        attn.gdn_pcp_op.return_value = native_output

        mock_fc = MagicMock()
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.seq_lens = torch.tensor([4], dtype=torch.int32)
        mock_attn_metadata.block_tables = torch.tensor([5, 6, 7, 8])
        mock_attn_metadata.mamba_state_indices = torch.tensor([3, 1], dtype=torch.int32)
        mock_attn_metadata.use_pcp_streaming = True
        mock_attn_metadata.query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
        mock_attn_metadata.request_distribution = torch.zeros(3)
        # PCP prefill does not consume non-PCP verify rollback offsets.
        mock_attn_metadata.mamba_request_distribution = None
        mock_attn_metadata.mamba_slot_read_offsets = None
        mock_attn_metadata.mamba_prefill_ckpt_offsets = None
        mock_fc.attn_metadata = {"test_layer": mock_attn_metadata}
        mock_get_forward_context.return_value = mock_fc

        with set_vllm_model_wrapper_context(
            mesh=_mesh(), vllm_config=_vllm_config(pcp_size=2, interleave_size=1)
        ):
            output = attn.forward(hidden_states)

        attn.gdn_op.assert_not_called()
        attn.gdn_pcp_op.assert_called_once()
        core_args = attn.gdn_pcp_op.call_args[0]
        assert core_args[0] is mixed_local
        assert torch.equal(core_args[1], b_local)
        assert torch.equal(core_args[2], a_local)
        assert core_args[1].is_contiguous() and core_args[2].is_contiguous()
        assert core_args[3] is attn.kv_cache[0]
        assert core_args[4] is attn.kv_cache[1]
        assert core_args[9] is mock_attn_metadata.mamba_state_indices
        assert core_args[10] is mock_attn_metadata.query_start_loc
        assert core_args[11] is mock_attn_metadata.request_distribution
        assert core_args[12] is mock_attn_metadata.seq_lens
        assert len(core_args) == 13
        expected_local = torch.stack(
            [torch.full((4, 16), 12.0), torch.full((4, 16), 13.0)]
        )
        assert torch.equal(attn.norm.call_args[0][0], expected_local)
        assert torch.all(output == 5)

    @pytest.mark.parametrize("shape", [(), (1,), (192,), (6, 2), (1, 2, 1, 192)])
    def test_pcp_projection_accepts_fp8_scale_layouts(self, shape):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.gqa_interleaved_layout = False
        weight = torch.ones((192, 256), dtype=torch.float8_e4m3fn)
        scale = torch.ones(shape, dtype=torch.float32)
        attn.in_proj_qkvz = SimpleNamespace(
            weight=weight, weight_scale=scale, bias=None
        )
        result = attn._require_pcp_projection_parameters()
        assert result[0] is weight and result[1] is scale

    @pytest.mark.parametrize(
        "dtype,scale_size,bias,error",
        [
            (torch.bfloat16, 192, False, "must not have a scale"),
            (torch.float8_e4m3fn, None, False, "FP32 scale"),
            (torch.float8_e4m3fn, 3, False, "scale must"),
            (torch.float32, None, False, "BF16 or"),
            (torch.bfloat16, None, True, "bias-free"),
        ],
    )
    def test_pcp_projection_rejects_invalid_parameters(
        self, dtype, scale_size, bias, error
    ):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.gqa_interleaved_layout = False
        attn.in_proj_qkvz = SimpleNamespace(
            weight=torch.ones((192, 64), dtype=dtype),
            weight_scale=None if scale_size is None else torch.ones(scale_size),
            bias=torch.zeros(192) if bias else None,
        )
        with pytest.raises(RuntimeError, match=error):
            attn._require_pcp_projection_parameters()

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_non_pcp_spec_verify_still_requires_slot_offsets(
        self, mock_get_forward_context
    ):
        attn = _gdn_layer()
        attn.num_spec = 1
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = True
        attn.conv1d = SimpleNamespace(weight=torch.randn(1), bias=torch.randn(1))
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()
        attn.gdn_pcp_op = MagicMock()
        attn.in_proj_qkv = MagicMock(return_value=(torch.randn(2, 96), None))
        attn.in_proj_z = MagicMock(return_value=(torch.randn(2, 64), None))
        attn.in_proj_ba = MagicMock(return_value=(torch.randn(2, 32), None))

        metadata = SimpleNamespace(
            seq_lens=torch.ones(2),
            block_tables=torch.tensor([5, 6, 7, 8]),
            mamba_state_indices=torch.tensor([3, 1], dtype=torch.int32),
            use_pcp_streaming=False,
            query_start_loc=torch.zeros(2),
            request_distribution=torch.zeros(3),
            mamba_request_distribution=None,
            mamba_slot_read_offsets=None,
            mamba_prefill_ckpt_offsets=None,
        )
        mock_get_forward_context.return_value = SimpleNamespace(
            attn_metadata={"test_layer": metadata}
        )

        with pytest.raises(AssertionError, match="requires mamba_slot_read_offsets"):
            attn.forward(torch.randn(2, 64))

        attn.gdn_op.assert_not_called()
        attn.gdn_pcp_op.assert_not_called()

    @pytest.mark.parametrize("projection_dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @pytest.mark.parametrize("projection_bias", [False, True])
    @pytest.mark.parametrize("interleaved", [False, True])
    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_uses_fused_projection_for_pooled_pcp_prefill(
        self, mock_get_forward_context, projection_dtype, interleaved, projection_bias
    ):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.num_spec = 1
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.num_k_heads = 2
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = interleaved
        attn._pcp_streaming_configured = True

        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1),)
        attn.gdn_op = MagicMock()
        attn.gdn_pooled_op = MagicMock()
        attn.gdn_pooled_pcp_op = MagicMock()

        qkvz_weight = torch.ones((192, 64), dtype=projection_dtype)
        qkvz_weight_scale = (
            torch.ones(192, dtype=torch.float32)
            if projection_dtype == torch.float8_e4m3fn
            else None
        )
        attn.in_proj_qkvz = SimpleNamespace(
            weight=qkvz_weight,
            weight_scale=qkvz_weight_scale,
            bias=torch.zeros(192) if projection_bias else None,
        )
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)
        b_local = torch.arange(num_tokens * 4).reshape(num_tokens, 4).float()
        a_local = b_local + 100
        # Both checkpoint formats have already been normalized by loading.
        ba = torch.cat((b_local, a_local), dim=-1)
        attn.in_proj_ba.return_value = (ba.reshape(num_tokens, -1), None)

        fused_output = torch.arange(
            num_tokens * 4 * 16,
            dtype=torch.float32,
        ).reshape(num_tokens, 4, 16)
        fused_z = fused_output + 1000
        attn.gdn_pooled_pcp_op.return_value = fused_output, fused_z
        attn.norm.side_effect = lambda core, _z: core
        attn.out_proj.return_value = (torch.full((num_tokens, 64), 5.0), None)

        metadata = MagicMock()
        metadata.seq_lens = torch.tensor([4], dtype=torch.int32)
        metadata.mamba_state_indices = torch.tensor([3, 1], dtype=torch.int32)
        metadata.use_pcp_streaming = True
        metadata.query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
        metadata.request_distribution = torch.zeros(3, dtype=torch.int32)
        metadata.mamba_prefill_ckpt_offsets = None
        metadata.mamba_prefill_ckpt_indices = None
        mock_get_forward_context.return_value = SimpleNamespace(
            attn_metadata={"test_layer": metadata}
        )

        with set_vllm_model_wrapper_context(
            mesh=_mesh(), vllm_config=_vllm_config(pcp_size=2, interleave_size=1)
        ):
            if projection_bias:
                with pytest.raises(RuntimeError, match="bias-free"):
                    attn.forward(hidden_states)
                attn.in_proj_ba.assert_not_called()
                attn.gdn_op.assert_not_called()
                attn.gdn_pooled_op.assert_not_called()
                attn.gdn_pooled_pcp_op.assert_not_called()
                return
            output = attn.forward(hidden_states)

        attn.gdn_op.assert_not_called()
        attn.gdn_pooled_op.assert_not_called()
        attn.gdn_pooled_pcp_op.assert_called_once()
        core_args = attn.gdn_pooled_pcp_op.call_args.args
        assert core_args[0] is hidden_states
        assert core_args[1] is qkvz_weight
        assert core_args[2] is qkvz_weight_scale
        assert torch.equal(core_args[3], b_local)
        assert torch.equal(core_args[4], a_local)
        # The PCP prefill ops keep contiguous halves; a chunk of ba is not.
        assert core_args[3].is_contiguous() and core_args[4].is_contiguous()
        assert core_args[5] is attn.kv_cache[0]
        assert core_args[10] is metadata.mamba_state_indices
        assert core_args[11] is metadata.query_start_loc
        assert core_args[12] is metadata.request_distribution
        assert core_args[13] is metadata.seq_lens
        assert core_args[14:] == (None, None)
        assert len(core_args) == 16
        assert torch.equal(attn.norm.call_args.args[0], fused_output)
        assert attn.norm.call_args.args[1] is fused_z
        assert torch.all(output == 5)

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_pcp_prefill_requires_initialized_pcp_op(
        self, mock_get_forward_context
    ):
        attn = _gdn_layer()
        attn.num_spec = 0
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = True

        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()
        attn.gdn_pcp_op = None

        attn.in_proj_qkv = MagicMock()
        attn.in_proj_z = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)

        attn.in_proj_qkv.return_value = (torch.randn(num_tokens, 96), None)
        attn.in_proj_z.return_value = (torch.randn(num_tokens, 64), None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)
        attn.gdn_op.return_value = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = torch.randn(num_tokens, 4, 16)
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)

        mock_fc = MagicMock()
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.seq_lens = torch.ones(2)
        mock_attn_metadata.block_tables = torch.tensor([5, 6, 7, 8])
        mock_attn_metadata.mamba_state_indices = torch.tensor([3, 1], dtype=torch.int32)
        mock_attn_metadata.use_pcp_streaming = True
        mock_attn_metadata.query_start_loc = torch.zeros(2)
        mock_attn_metadata.request_distribution = torch.zeros(3)
        # Non-spec path: the runner leaves these unset (None) unless
        # speculative decoding is active.
        mock_attn_metadata.mamba_request_distribution = None
        mock_attn_metadata.mamba_slot_read_offsets = None
        mock_attn_metadata.mamba_prefill_ckpt_offsets = None
        mock_fc.attn_metadata = {"test_layer": mock_attn_metadata}
        mock_get_forward_context.return_value = mock_fc

        with (
            set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
            pytest.raises(RuntimeError, match="GDN PCP prefill op was not initialized"),
        ):
            attn.forward(hidden_states)

        attn.gdn_op.assert_not_called()

    @patch(
        "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_forward_cuda_non_lora_no_gqa(self, mock_get_forward_context):
        attn = _gdn_layer()
        attn.num_spec = 0
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = False
        attn.key_dim = 32
        attn.num_k_heads = 2
        attn.head_k_dim = 16
        attn.value_dim = 64

        attn.conv1d = MagicMock()
        attn.conv1d.weight = torch.randn(1)
        attn.conv1d.bias = torch.randn(1)
        attn.A_log = torch.randn(1)
        attn.dt_bias = torch.randn(1)
        attn.kv_cache = (torch.ones(1), torch.ones(1))
        attn.gdn_op = MagicMock()

        attn.in_proj_qkvz = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)
        output = torch.zeros(5, 64)

        qkv_size = (attn.key_dim * 2 + attn.value_dim) // attn.tp_size  # 128
        z_size = attn.value_dim // attn.tp_size  # 64
        mixed_qkvz = torch.randn(num_tokens, qkv_size + z_size)

        attn.in_proj_qkvz.return_value = (mixed_qkvz, None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)

        norm_out = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = norm_out
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)
        attn.gdn_op.return_value = torch.randn(num_tokens, 4, 16)

        mock_fc = MagicMock()
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.use_pcp_streaming = False
        mock_attn_metadata.seq_lens = torch.ones(2)
        mock_attn_metadata.block_tables = torch.tensor([5, 6, 7, 8])
        # None exercises the legacy block_tables[:, 0] fallback used by
        # narrow unit tests; runtime Mamba metadata usually provides explicit
        # block-table-derived state indices.
        mock_attn_metadata.mamba_state_indices = None
        mock_attn_metadata.query_start_loc = torch.zeros(2)
        mock_attn_metadata.request_distribution = torch.zeros(3)
        # Non-spec path: the runner leaves these unset (None) unless
        # speculative decoding is active.
        mock_attn_metadata.mamba_request_distribution = None
        mock_attn_metadata.mamba_slot_read_offsets = None
        mock_attn_metadata.mamba_prefill_ckpt_offsets = None
        mock_fc.attn_metadata = {"test_layer": mock_attn_metadata}
        mock_get_forward_context.return_value = mock_fc

        output = attn.forward(hidden_states)

        attn.in_proj_qkvz.assert_called_once_with(hidden_states)
        attn.in_proj_ba.assert_called_once_with(hidden_states)

        assert attn.gdn_op.call_count == 1
        core_args = attn.gdn_op.call_args[0]

        # mixed_qkv should be separated accurately
        assert core_args[0].shape == (num_tokens, 128)
        assert core_args[1].shape == (num_tokens, 16)
        assert core_args[2].shape == (num_tokens, 16)
        assert core_args[3] is attn.kv_cache[0]
        assert core_args[4] is attn.kv_cache[1]
        assert core_args[5] is attn.conv1d.weight
        assert core_args[6] is attn.conv1d.bias
        assert core_args[7] is attn.A_log
        assert core_args[8] is attn.dt_bias
        assert torch.all(core_args[9] == torch.tensor([5, 7], dtype=torch.int32))
        assert core_args[10] is mock_attn_metadata.query_start_loc
        assert core_args[11] is mock_attn_metadata.request_distribution

        attn.norm.assert_called_once()
        # Verify z was split and reshaped correctly
        assert attn.norm.call_args[0][1].shape == (num_tokens, 4, 16)

        attn.out_proj.assert_called_once()
        assert attn.out_proj.call_args[0][0].shape == (num_tokens, 64)

        assert torch.all(output == 5)


class TestConvWeightReHome:
    """process_weights_after_loading backs the 3-D conv weight, a view over
    the 2-D ColumnParallelLinear buffer, with a buffer of its own shape."""

    def test_weight_is_copied_into_its_own_buffer(self):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        base = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        weight = torch.nn.Parameter(base.unsqueeze(1), requires_grad=False)
        attn.conv1d = SimpleNamespace(weight=weight)
        aliased_ptr = weight.data_ptr()
        VllmGatedDeltaNetAttention.process_weights_after_loading(attn)
        w = attn.conv1d.weight
        assert w is weight
        assert tuple(w.shape) == (6, 1, 4)
        assert w.dtype == torch.float32
        assert w.data_ptr() != aliased_ptr
        assert torch.equal(w.data.squeeze(1), base)


@pytest.mark.parametrize("pcp_size,expected", [(1, False), (8, True)])
def test_pcp_streaming_follows_the_declared_pcp_width(pcp_size, expected):
    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=pcp_size)
    ):
        assert VllmGatedDeltaNetAttention._pcp_streaming_enabled() is expected


def test_pcp_streaming_is_off_without_a_vllm_config():
    with set_vllm_model_wrapper_context(mesh=_mesh()):
        assert VllmGatedDeltaNetAttention._pcp_streaming_enabled() is False


# --- block-major unified pool ---------------------------------------------------

_BM_LAYOUT = BlockMajorPoolLayout(
    num_blocks=4, num_pools=3, split=4, pool_index_by_layer={}
)
# Pool index 1 maps -1 to -2, so the -1 checkpoint ids below depend on the
# re-mask after the remap.
_BM_POOL_INDEX = 1


@pytest.mark.parametrize("block_major", [True, False])
def test_fused_pooled_pcp_forward_remaps_state_ids_for_the_block_major_pool(
    block_major,
):
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    attn.conv1d = SimpleNamespace(weight=torch.zeros(64, 1, 4), bias=None)
    attn.A_log = torch.zeros(64)
    attn.dt_bias = torch.zeros(64)
    attn.in_proj_ba = lambda hidden: (torch.zeros(hidden.shape[0], 4), None)
    attn._require_pcp_projection_parameters = lambda: (torch.zeros(1, 1), None)
    attn._apply_output_projection = lambda out, _z, _num_tokens: out
    captured = {}

    def fake_pooled_pcp_op(
        hidden, _w, _s, _b, _a, _pool, _cw, _cb, _a_log, _dt, state_indices, *rest
    ):
        captured["state_indices"] = state_indices
        captured["prefill_ckpt"] = rest[3:]
        out = torch.zeros(hidden.shape[0], 64, 128)
        return out, out

    attn.gdn_pooled_pcp_op = fake_pooled_pcp_op
    if block_major:
        attn._bm_kernel = True
        attn.set_block_major_pool(_BM_POOL_INDEX, _BM_LAYOUT)
    state_indices = torch.tensor([0, 1, 3], dtype=torch.int32)
    ckpt_offsets = torch.tensor([0, 3072, 0], dtype=torch.int32)
    ckpt_ids = torch.tensor([-1, 2, -1], dtype=torch.int32)
    metadata = SimpleNamespace(
        mamba_state_indices=state_indices,
        query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        request_distribution=torch.tensor([3, 0, 0], dtype=torch.int32),
        seq_lens=torch.ones(3, dtype=torch.int32),
        mamba_prefill_ckpt_offsets=ckpt_offsets,
        mamba_prefill_ckpt_indices=ckpt_ids,
        use_pcp_streaming=True,
    )

    attn._forward_fused_pooled_pcp(torch.zeros(3, 8), torch.zeros(4, 12, 2), metadata)

    passed = captured["state_indices"]
    passed_offsets, passed_ids = captured["prefill_ckpt"]
    assert passed_offsets is ckpt_offsets
    if block_major:
        expected = flat_manager_ids(state_indices, _BM_POOL_INDEX, 3)
        assert passed.tolist() == expected.tolist() == [1, 4, 10]
        # Checkpoint ids take the same remap; "none" stays -1.
        assert passed_ids.tolist() == [-1, 7, -1]
    else:
        assert passed is state_indices
        assert passed_ids is ckpt_ids


@pytest.mark.parametrize(
    "block_major, suffix, kernel_pool_shape",
    [(True, "_bm", (4 * 12, 2, 3)), (False, "", (4, 12, 2, 3))],
)
def test_pooled_op_block_major_folds_the_pool_and_restores_its_shape(
    block_major, suffix, kernel_pool_shape
):
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    captured = {}

    def fake_jax_op(name, wrapped_fn, **_kwargs):
        captured["name"] = name
        captured["wrapped_fn"] = wrapped_fn
        return MagicMock()

    def fake_core(mixed_qkv, _b, _a, pool, *_args, **_kwargs):
        captured["kernel_pool_shape"] = tuple(pool.shape)
        return pool, mixed_qkv

    pool = torch.zeros(4, 12, 2, 3)
    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            side_effect=fake_jax_op,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "gdn_attention_pooled_core_tpu",
            side_effect=fake_core,
        ),
    ):
        attn._build_pooled_gdn_op(block_major=block_major)
        new_pool, _ = captured["wrapped_fn"](
            *([MagicMock()] * 3), pool, *([MagicMock()] * 8)
        )

    assert re.fullmatch(rf"pallas::gdn_attention_pooled{suffix}_\d+", captured["name"])
    assert captured["kernel_pool_shape"] == kernel_pool_shape
    assert tuple(new_pool.shape) == tuple(pool.shape)


# --- internal prefill checkpoints ---------------------------------------------


def _ckpt_vllm_config(
    *,
    pcp_size: int = 8,
    mamba_cache_mode: str | None = "align",
    dcp_size: int = 1,
    architecture: str = "Qwen3_5MoeForCausalLM",
    prefix_match_unit: int | None = None,
):
    config = _vllm_config(pcp_size=pcp_size)
    config.cache_config.mamba_cache_mode = mamba_cache_mode
    config.cache_config.prefix_match_unit = prefix_match_unit
    config.cache_config.mamba_block_size = 384
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.model_config = SimpleNamespace(architecture=architecture)
    return config


def _spec_attn():
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    attn.get_state_dtype = lambda: (torch.bfloat16, torch.float32)
    return attn


@pytest.fixture
def ckpt_env(monkeypatch):
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    return monkeypatch


@pytest.mark.parametrize("pcp_size", [1, 8])
def test_spec_declares_one_prefill_checkpoint_block_in_align_mode(ckpt_env, pcp_size):
    spec = _spec_attn().get_kv_cache_spec(_ckpt_vllm_config(pcp_size=pcp_size))
    plain = _spec_attn().get_kv_cache_spec(
        _ckpt_vllm_config(pcp_size=pcp_size, mamba_cache_mode="none")
    )

    assert isinstance(spec, MambaSpec)
    assert spec.num_prefill_checkpoint_blocks == 1
    assert spec.prefill_checkpoint_alignment == 1
    # Only the two checkpoint fields change; the PCP-local state shapes stay.
    assert spec.shapes == plain.shapes
    assert spec.page_size_bytes == plain.page_size_bytes


@pytest.mark.parametrize(
    "env, config_kwargs",
    [
        ({}, {"mamba_cache_mode": "none"}),
        ({}, {"mamba_cache_mode": "all"}),
        ({}, {"dcp_size": 2}),
        ({"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "0"}, {}),
        ({}, {"architecture": "LlamaForCausalLM"}),
        # A hash block finer than the 3072-token logical Mamba block.
        ({}, {"prefix_match_unit": 1024}),
    ],
)
def test_spec_declares_no_prefill_checkpoint_block_when_gated_off(
    ckpt_env, env, config_kwargs
):
    for name, value in env.items():
        ckpt_env.setenv(name, value)
    spec = _spec_attn().get_kv_cache_spec(_ckpt_vllm_config(**config_kwargs))

    assert isinstance(spec, MambaSpec)
    assert spec.num_prefill_checkpoint_blocks == 0
    assert spec.prefill_checkpoint_alignment is None


def _pooled_forward_attn(kv_cache):
    attn = _gdn_layer()
    attn.num_spec = 0
    attn.head_v_dim = 16
    attn.num_v_heads = 4
    attn.tp_size = 1
    attn.prefix = "test_layer"
    attn._pcp_streaming_configured = False
    attn.conv1d = SimpleNamespace(weight=torch.randn(1), bias=None)
    attn.A_log = torch.randn(1)
    attn.dt_bias = torch.randn(1)
    attn.kv_cache = kv_cache
    attn.gdn_op = MagicMock(return_value=torch.zeros(2, 4, 16))
    attn.gdn_pooled_op = MagicMock(return_value=torch.zeros(2, 4, 16))
    attn.in_proj_qkv = MagicMock(return_value=(torch.randn(2, 96), None))
    attn.in_proj_z = MagicMock(return_value=(torch.randn(2, 64), None))
    attn.in_proj_ba = MagicMock(return_value=(torch.randn(2, 32), None))
    attn._apply_output_projection = lambda out, _z, _num_tokens: out
    return attn


def _pooled_metadata(offsets, ids):
    return SimpleNamespace(
        seq_lens=torch.tensor([8191, 1], dtype=torch.int32),
        block_tables=torch.zeros(8, dtype=torch.int32),
        mamba_state_indices=torch.tensor([3, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32),
        mamba_request_distribution=None,
        mamba_slot_read_offsets=None,
        mamba_ckpt_indices=None,
        mamba_prefill_ckpt_offsets=offsets,
        mamba_prefill_ckpt_indices=ids,
        use_pcp_streaming=False,
    )


@pytest.mark.parametrize("block_major", [False, True])
@patch("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context")
def test_pooled_forward_passes_prefill_checkpoint_operands(
    mock_get_forward_context, block_major
):
    attn = _pooled_forward_attn((torch.zeros(4, 12, 2),))
    if block_major:
        attn._bm_kernel = True
        attn.set_block_major_pool(_BM_POOL_INDEX, _BM_LAYOUT)
    offsets = torch.tensor([3072, 0], dtype=torch.int32)
    ids = torch.tensor([2, -1], dtype=torch.int32)
    metadata = _pooled_metadata(offsets, ids)
    mock_get_forward_context.return_value = SimpleNamespace(
        attn_metadata={"test_layer": metadata}
    )

    attn.forward(torch.randn(2, 64))

    attn.gdn_op.assert_not_called()
    args = attn.gdn_pooled_op.call_args.args
    assert len(args) == 16
    assert args[14] is offsets
    if block_major:
        # The same remap as the state ids (block * 3 + 1); -1 stays -1.
        assert args[8].tolist() == [10, 4]
        assert args[15].tolist() == [7, -1]
    else:
        assert args[15] is ids


@patch("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context")
def test_pooled_forward_without_checkpoints_passes_none(mock_get_forward_context):
    attn = _pooled_forward_attn((torch.zeros(4, 12, 2),))
    mock_get_forward_context.return_value = SimpleNamespace(
        attn_metadata={"test_layer": _pooled_metadata(None, None)}
    )

    attn.forward(torch.randn(2, 64))

    args = attn.gdn_pooled_op.call_args.args
    assert args[14:] == (None, None)


@patch("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context")
def test_split_pool_forward_rejects_prefill_checkpoints(mock_get_forward_context):
    attn = _pooled_forward_attn((torch.zeros(4, 3, 8), torch.zeros(4, 2, 2, 2)))
    metadata = _pooled_metadata(
        torch.tensor([3072, 0], dtype=torch.int32),
        torch.tensor([2, -1], dtype=torch.int32),
    )
    mock_get_forward_context.return_value = SimpleNamespace(
        attn_metadata={"test_layer": metadata}
    )

    with pytest.raises(AssertionError, match="unified KV pool"):
        attn.forward(torch.randn(2, 64))
    attn.gdn_op.assert_not_called()


@pytest.mark.parametrize("projection", ["in_proj_qkv", "in_proj_qkvz"])
@pytest.mark.parametrize("pool", ["split", "unified"])
@patch("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context")
def test_forward_hands_the_gdn_op_chunk_views_of_b_and_a(
    mock_get_forward_context, pool, projection
):
    """Both input projections hand the dense op (split pool) and the pooled
    op (unified pool) the b and a halves of in_proj_ba's output as chunk
    views: no copy of either half."""
    attn = _gdn_layer()
    attn.num_spec = 0
    attn.prefix = "test_layer"
    attn._pcp_streaming_configured = False
    attn.num_k_heads, attn.num_v_heads, attn.tp_size = 2, 4, 1
    attn.head_k_dim = attn.head_v_dim = 16
    attn.value_dim = 64
    attn.conv1d = SimpleNamespace(weight=torch.randn(1), bias=None)
    attn.A_log = torch.randn(1)
    attn.dt_bias = torch.randn(1)
    if pool == "split":
        attn.kv_cache = (torch.zeros(4, 3, 8), torch.zeros(4, 2, 2, 2))
    else:
        attn.kv_cache = (torch.zeros(4, 12, 2),)
    attn.gdn_op = MagicMock(return_value=torch.zeros(2, 4, 16))
    attn.gdn_pooled_op = MagicMock(return_value=torch.zeros(2, 4, 16))
    attn._apply_output_projection = lambda out, _z, _num_tokens: out
    # q and k (2 kq heads of 16), v (4 value heads of 16), then z.
    if projection == "in_proj_qkv":
        attn.in_proj_qkv = MagicMock(return_value=(torch.randn(2, 128), None))
        attn.in_proj_z = MagicMock(return_value=(torch.randn(2, 64), None))
    else:
        attn.in_proj_qkvz = MagicMock(return_value=(torch.randn(2, 192), None))
    ba = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    attn.in_proj_ba = MagicMock(return_value=(ba, None))
    mock_get_forward_context.return_value = SimpleNamespace(
        attn_metadata={"test_layer": _pooled_metadata(None, None)}
    )

    attn.forward(torch.randn(2, 64))

    getattr(attn, projection).assert_called_once()
    op, other_op = (
        (attn.gdn_op, attn.gdn_pooled_op)
        if pool == "split"
        else (attn.gdn_pooled_op, attn.gdn_op)
    )
    other_op.assert_not_called()
    b, a = op.call_args.args[1:3]
    assert torch.equal(b, ba[:, :4]) and torch.equal(a, ba[:, 4:])
    # Each half starts inside ba's own memory and is not contiguous, which a
    # copy of the half would be.
    for half, offset in ((b, 0), (a, 4)):
        assert half.data_ptr() == ba.data_ptr() + offset * ba.element_size()
        assert not half.is_contiguous()


@pytest.mark.parametrize("projection", ["in_proj_qkv", "in_proj_qkvz"])
def test_input_projection_runs_on_a_layer_built_without_init(projection):
    """`_project_inputs` calls `split_ba`, which reads
    `disable_tp_for_ba_proj`. A layer built without __init__, as the test
    doubles are, never sets it and gets the class default (False), so the
    projection splits b and a into the two chunk views of `ba` instead of
    raising AttributeError."""
    attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
    attn.num_k_heads, attn.num_v_heads, attn.tp_size = 1, 4, 1
    attn.head_k_dim = attn.head_v_dim = 16
    attn.value_dim = 64
    # q and k (1 kq head of 16), v (4 value heads of 16), then z.
    if projection == "in_proj_qkv":
        attn.in_proj_qkv = MagicMock(return_value=(torch.randn(3, 96), None))
        attn.in_proj_z = MagicMock(return_value=(torch.randn(3, 64), None))
    else:
        attn.in_proj_qkvz = MagicMock(return_value=(torch.randn(3, 160), None))
    ba = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    attn.in_proj_ba = MagicMock(return_value=(ba, None))

    assert "disable_tp_for_ba_proj" not in vars(attn)
    mixed_qkv, z, b, a = attn._project_inputs(torch.randn(3, 32))

    assert mixed_qkv.shape == (3, 96) and z.shape == (3, 4, 16)
    assert torch.equal(b, ba[:, :4]) and torch.equal(a, ba[:, 4:])
    for half, offset in ((b, 0), (a, 4)):
        assert half.data_ptr() == ba.data_ptr() + offset * ba.element_size()


def test_pooled_op_threads_prefill_checkpoint_operands_to_the_core(
    cpu_vllm_config_context,
):
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    captured = {}

    def fake_jax_op(name, wrapped_fn, **_kwargs):
        captured["wrapped_fn"] = wrapped_fn
        return MagicMock()

    def fake_core(mixed_qkv, _b, _a, pool, *args, **_kwargs):
        captured["core_args"] = args
        return pool, mixed_qkv

    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            side_effect=fake_jax_op,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "gdn_attention_pooled_core_tpu",
            side_effect=fake_core,
        ),
    ):
        attn._build_pooled_gdn_op()
        offsets, ids = MagicMock(), MagicMock()
        captured["wrapped_fn"](
            *([MagicMock()] * 3),
            torch.zeros(4, 12, 2, 3),
            *([MagicMock()] * 10),
            offsets,
            ids,
        )

    # conv_weight .. ckpt_indices, then the two checkpoint operands.
    assert captured["core_args"][-2] is offsets
    assert captured["core_args"][-1] is ids


def _set_qkvz_kernel_layout(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("TPU_GDN_QKVZ_KERNEL_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("TPU_GDN_QKVZ_KERNEL_LAYOUT", flag)


@pytest.mark.parametrize(
    "flag, pcp_enabled, keeps_layout",
    [
        (None, False, True),
        (None, True, True),
        ("1", False, False),
        ("1", True, True),
    ],
)
def test_qkvz_layout_follows_the_flag_except_under_pcp(
    make_gdn_attention, monkeypatch, flag, pcp_enabled, keeps_layout
):
    """in_proj_qkvz keeps vLLM's [n_out, n_in] layout by default. With
    TPU_GDN_QKVZ_KERNEL_LAYOUT it flips to (k, n) like every other linear,
    except under PCP, whose pooled op reads the weight raw."""
    from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR

    _set_qkvz_kernel_layout(monkeypatch, flag)
    monkeypatch.setattr(
        VllmGatedDeltaNetAttention,
        "_pcp_streaming_enabled",
        staticmethod(lambda: pcp_enabled),
    )
    warning_once = MagicMock()
    monkeypatch.setattr(gdn_attention_op.logger, "warning_once", warning_once)

    attention, _ = make_gdn_attention(1, 0, "fp8_block")

    assert attention._pcp_streaming_configured is pcp_enabled
    keeps = getattr(attention.in_proj_qkvz, KEEP_VLLM_LAYOUT_ATTR, False)
    assert keeps is keeps_layout
    warned = any(
        "TPU_GDN_QKVZ_KERNEL_LAYOUT" in c.args[0] for c in warning_once.call_args_list
    )
    assert warned is (flag is not None and pcp_enabled)


def test_flipped_qkvz_projection_matches_the_kept_one(make_gdn_attention, monkeypatch):
    """TPU_GDN_QKVZ_KERNEL_LAYOUT changes only how in_proj_qkvz is stored: the
    loaded projection gives the same output in either layout."""
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

    generator = torch.Generator().manual_seed(20261103)
    weight = x = None
    results = {}
    for flag in (None, "1"):
        _set_qkvz_kernel_layout(monkeypatch, flag)
        attention, _ = make_gdn_attention(1, 0)
        projection = attention.in_proj_qkvz
        # Production BF16 models get this method from VllmUnquantizedConfig;
        # the fixture's bf16 layer has vLLM's stock one, which never flips.
        projection.quant_method = VllmUnquantizedLinearMethod()
        if weight is None:
            # Multiples of 1/16 keep every product and sum exact.
            n_out, n_in = projection.weight.shape
            weight = (torch.randint(-8, 9, (n_out, n_in), generator=generator) / 16).to(
                torch.bfloat16
            )
            x = (torch.randint(-8, 9, (3, n_in), generator=generator) / 16).to(
                torch.bfloat16
            )
        projection.weight.data.copy_(weight)
        projection.quant_method.process_weights_after_loading(projection)
        output, _ = projection(x)
        results[flag] = (tuple(projection.weight.shape), output)

    assert results[None][0] == tuple(weight.shape)
    assert results["1"][0] == tuple(weight.T.shape)
    expected = (x.float() @ weight.float().T).to(torch.bfloat16)
    for _, output in results.values():
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_flipped_qkvz_fp8_block_weight_is_the_kept_one_transposed(
    make_gdn_attention, monkeypatch
):
    """On the per-block FP8 path the flag targets, post-load requantization
    stores the same weight and scales, with the weight in (k, n)."""
    generator = torch.Generator().manual_seed(20261103)
    weight = None
    loaded = {}
    for flag in (None, "1"):
        _set_qkvz_kernel_layout(monkeypatch, flag)
        attention, _ = make_gdn_attention(1, 0, "fp8_block")
        projection = attention.in_proj_qkvz
        if weight is None:
            weight = (
                torch.randint(
                    -16, 17, tuple(projection.weight.shape), generator=generator
                )
                / 16
            ).to(torch.float8_e4m3fn)
        projection.weight.data.copy_(weight)
        projection.weight_scale_inv.data.fill_(1.0)
        projection.quant_method.process_weights_after_loading(projection)
        loaded[flag] = (projection.weight.float(), projection.weight_scale.float())

    kept_weight, kept_scale = loaded[None]
    flipped_weight, flipped_scale = loaded["1"]
    assert kept_weight.shape == weight.shape
    torch.testing.assert_close(flipped_weight, kept_weight.T, rtol=0, atol=0)
    torch.testing.assert_close(flipped_scale, kept_scale, rtol=0, atol=0)


def test_get_shared_mamba_jax_op_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cache keys, fake-op shapes, writeback, and arity checks."""
    from vllm_torchtpu.layers.adapter.custom_ops import mamba_op_utils

    with pytest.raises(TypeError):
        # `donate_argnums` is required keyword-only (no Mamba-only default).
        mamba_op_utils.get_shared_mamba_jax_op(  # type: ignore[call-arg]
            "test_op", (1,), lambda x, s: (s, x), 4
        )

    calls: list[tuple[str, tuple[int, ...]]] = []
    fakes: list = []

    class _FakeOp:
        def __init__(self, donate_argnums: tuple[int, ...]) -> None:
            self._donate_argnums = donate_argnums

        def __call__(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            x = args[0]
            updated = tuple(args[idx] + 1.0 for idx in self._donate_argnums)
            return (*updated, x * 2.0)

        def register_fake(self, fake_fn) -> None:
            fakes.append(fake_fn)

    def _fake_pallas_jax_op(name: str, fn, donate_argnums: tuple[int, ...] = ()):
        del fn
        calls.append((name, donate_argnums))
        return _FakeOp(donate_argnums)

    monkeypatch.setattr(mamba_op_utils.pallas, "jax_op", _fake_pallas_jax_op)

    # 1. Single donated operand, tuple out_shape_tail, cache reuse on exact key.
    op1 = mamba_op_utils.get_shared_mamba_jax_op(
        "test_pooled", (8,), lambda x, p: (p, x), (2, 4), donate_argnums=(1,)
    )
    op2 = mamba_op_utils.get_shared_mamba_jax_op(
        "test_pooled", (8,), lambda x, p: (p, x), (2, 4), donate_argnums=(1,)
    )
    assert len(calls) == 1 and calls[0][1] == (1,)
    x_t = torch.ones((3, 2, 4))
    pool_t = torch.zeros((2, 4))
    out_t = op1(x_t, pool_t)
    assert torch.equal(out_t, torch.full((3, 2, 4), 2.0))
    assert torch.equal(pool_t, torch.ones((2, 4)))
    fake_pool, fake_out_tuple = fakes[0](x_t, pool_t)
    assert fake_pool.shape == pool_t.shape and fake_pool.dtype == pool_t.dtype
    assert fake_out_tuple.shape == (3, 2, 4) and fake_out_tuple.dtype == x_t.dtype

    # Arity mismatch caught via unified positional bounds check.
    with pytest.raises(TypeError, match="expected 2 positional operands, got 1"):
        op2(x_t)
    with pytest.raises(TypeError, match="expected 2 positional operands, got 3"):
        op2(x_t, pool_t, pool_t)

    # Required keyword-only parameter is rejected before caching/registration.
    def _bad_kwonly(x, p, *, flag):
        del flag
        return p, x

    cached_before = dict(mamba_op_utils._shared_mamba_ops)
    with pytest.raises(TypeError, match="required keyword-only parameter 'flag'"):
        mamba_op_utils.get_shared_mamba_jax_op(
            "test_bad_kwonly", (99,), _bad_kwonly, (2, 4), donate_argnums=(1,)
        )
    assert len(calls) == 1
    assert mamba_op_utils._shared_mamba_ops == cached_before

    # functools.partial-bound keyword-only parameters and optional/varargs work.
    op_partial = mamba_op_utils.get_shared_mamba_jax_op(
        "test_partial",
        (1,),
        functools.partial(_bad_kwonly, flag=True),
        (2, 4),
        donate_argnums=(1,),
    )
    assert torch.equal(op_partial(x_t, pool_t), torch.full((3, 2, 4), 2.0))

    op_varargs = mamba_op_utils.get_shared_mamba_jax_op(
        "test_varargs",
        (1,),
        lambda x, p, *rest: (p, x),
        (2, 4),
        donate_argnums=(1,),
    )
    with pytest.raises(
        TypeError, match="expected at least 2 positional operands, got 1"
    ):
        op_varargs(x_t)
    assert torch.equal(op_varargs(x_t, pool_t, x_t), torch.full((3, 2, 4), 2.0))

    op_optional = mamba_op_utils.get_shared_mamba_jax_op(
        "test_optional",
        (1,),
        lambda x, p, opt=None: (p, x),
        (2, 4),
        donate_argnums=(1,),
    )
    with pytest.raises(TypeError, match="expected 2..3 positional operands, got 1"):
        op_optional(x_t)
    with pytest.raises(TypeError, match="expected 2..3 positional operands, got 4"):
        op_optional(x_t, pool_t, x_t, x_t)
    assert torch.equal(op_optional(x_t, pool_t), torch.full((3, 2, 4), 2.0))

    calls_before_tail = len(calls)

    # 2. Different out_shape_tail (int tail) with same (op_prefix, key) creates a
    # distinct cached op and registers an int-tail fake.
    op_int_tail = mamba_op_utils.get_shared_mamba_jax_op(
        "test_pooled", (8,), lambda x, p: (p, x), 16, donate_argnums=(1,)
    )
    assert len(calls) == calls_before_tail + 1
    fake_pool2, fake_out_int = fakes[-1](x_t, pool_t)
    assert fake_pool2.shape == pool_t.shape
    assert fake_out_int.shape == (3, 16) and fake_out_int.dtype == x_t.dtype
    _ = op_int_tail

    # 3. Different donate_argnums (two donated states) creates a distinct cached
    # op and writes back both donated operands in order.
    op_two_states = mamba_op_utils.get_shared_mamba_jax_op(
        "test_pooled",
        (8,),
        lambda x, c, s: (c, s, x),
        (2, 4),
        donate_argnums=(1, 2),
    )
    assert len(calls) == calls_before_tail + 2 and calls[-1][1] == (1, 2)
    conv_t = torch.full((4, 3, 8), 2.0)
    ssm_t = torch.full((4, 2, 4, 4), 5.0)
    out_two = op_two_states(x_t, conv_t, ssm_t)
    assert torch.equal(out_two, torch.full((3, 2, 4), 2.0))
    assert torch.equal(conv_t, torch.full((4, 3, 8), 3.0))
    assert torch.equal(ssm_t, torch.full((4, 2, 4, 4), 6.0))
    fake_c, fake_s, fake_out_two = fakes[-1](x_t, conv_t, ssm_t)
    assert fake_c.shape == conv_t.shape and fake_s.shape == ssm_t.shape
    assert fake_out_two.shape == (3, 2, 4)


def test_extract_mamba_step_metadata_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all state-index and distribution combinations in step metadata."""
    from vllm_torchtpu.layers.adapter.custom_ops import mamba_op_utils

    qsl_t = torch.tensor([0, 3, 5], dtype=torch.int32)
    dist_t = torch.tensor([0, 2, 2], dtype=torch.int32)
    mamba_dist_t = torch.tensor([1, 1, 2], dtype=torch.int32)
    seq_t = torch.tensor([3, 2], dtype=torch.int32)
    bt_1d = torch.tensor([7, 9, 4, 5], dtype=torch.int32)
    state_idx_i64 = torch.tensor([11, 13], dtype=torch.int64)

    # 1. Uniform fallback (mamba_state_indices=None) + spec distribution.
    meta_uniform_spec = SimpleNamespace(
        mamba_state_indices=None,
        block_tables=bt_1d,
        query_start_loc=qsl_t,
        request_distribution=dist_t,
        mamba_request_distribution=mamba_dist_t,
        seq_lens=seq_t,
    )
    slots, qsl, dist, slens = mamba_op_utils.extract_mamba_step_metadata(
        "layers.0", meta_uniform_spec
    )
    assert slots.dtype == torch.int32
    assert torch.equal(slots, torch.tensor([7, 4], dtype=torch.int32))
    assert torch.equal(qsl, qsl_t)
    assert torch.equal(dist, mamba_dist_t)
    assert torch.equal(slens, seq_t)

    # 2. Compact/unified (mamba_state_indices set) + default distribution.
    meta_compact_nospec = SimpleNamespace(
        mamba_state_indices=state_idx_i64,
        block_tables=None,
        query_start_loc=qsl_t,
        request_distribution=dist_t,
        mamba_request_distribution=None,
        seq_lens=seq_t,
    )
    slots2, _, dist2, _ = mamba_op_utils.extract_mamba_step_metadata(
        "layers.0", meta_compact_nospec
    )
    assert slots2.dtype == torch.int32
    assert torch.equal(slots2, torch.tensor([11, 13], dtype=torch.int32))
    assert torch.equal(dist2, dist_t)

    # 3. Compact/unified (mamba_state_indices set) + spec distribution.
    meta_compact_spec = SimpleNamespace(
        mamba_state_indices=state_idx_i64,
        block_tables=bt_1d,
        query_start_loc=qsl_t,
        request_distribution=dist_t,
        mamba_request_distribution=mamba_dist_t,
        seq_lens=seq_t,
    )
    slots3, _, dist3, _ = mamba_op_utils.extract_mamba_step_metadata(
        "layers.0", meta_compact_spec
    )
    assert torch.equal(slots3, torch.tensor([11, 13], dtype=torch.int32))
    assert torch.equal(dist3, mamba_dist_t)

    # 4. Uniform fallback + default distribution, resolved via forward context.
    meta_uniform_nospec = SimpleNamespace(
        mamba_state_indices=None,
        block_tables=bt_1d,
        query_start_loc=qsl_t,
        request_distribution=dist_t,
        mamba_request_distribution=None,
        seq_lens=seq_t,
    )
    monkeypatch.setattr(
        mamba_op_utils,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layers.0": meta_uniform_nospec}),
    )
    slots_fc, _, dist_fc, _ = mamba_op_utils.extract_mamba_step_metadata("layers.0")
    assert torch.equal(slots_fc, torch.tensor([7, 4], dtype=torch.int32))
    assert torch.equal(dist_fc, dist_t)


def _projection_attention(fused_gated_norm, separate_z):
    """A GDN layer stand-in with 4 value heads of 16 and mocked projections."""
    attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
    # One key head of 16 and 4 value heads of 16: a local conv dim of 96.
    attn.num_k_heads = 1
    attn.num_v_heads = 4
    attn.head_k_dim = 16
    attn.head_v_dim = 16
    attn.value_dim = 64
    attn.tp_size = 1
    attn.norm = MagicMock()
    attn.out_proj = MagicMock()
    attn._fused_gdn_gated_rms_norm = fused_gated_norm
    generator = torch.Generator().manual_seed(3)
    if separate_z:
        attn.in_proj_qkv = MagicMock(return_value=(torch.randn(3, 96), None))
        attn.in_proj_z = MagicMock(
            return_value=(torch.randn(3, 64, generator=generator), None)
        )
    else:
        attn.in_proj_qkvz = MagicMock(
            return_value=(torch.randn(3, 96 + 64, generator=generator), None)
        )
    attn.in_proj_ba = MagicMock(return_value=(torch.randn(3, 8), None))
    return attn


@pytest.mark.parametrize("separate_z", [True, False], ids=["in_proj_z", "qkvz"])
def test_input_projection_keeps_z_2d_for_the_fused_gated_norm(separate_z):
    """With the inherited _fused_gdn_gated_rms_norm set, z stays
    [tokens, local value dim], as upstream keeps it for that hook; without
    it, z is split into heads as main does. The values are the same."""
    hidden_states = torch.randn(3, 32)
    _, z_heads, _, _ = _projection_attention(None, separate_z)._project_inputs(
        hidden_states
    )
    _, z_rows, _, _ = _projection_attention(MagicMock(), separate_z)._project_inputs(
        hidden_states
    )

    assert z_heads.shape == (3, 4, 16)
    assert z_rows.shape == (3, 64)
    torch.testing.assert_close(z_rows.reshape(3, 4, 16), z_heads, rtol=0, atol=0)


def _upstream_gated_norm_keywords() -> set[str]:
    """The keywords upstream's forward_cuda passes to _fused_gdn_gated_rms_norm
    in the installed vLLM."""
    source = textwrap.dedent(inspect.getsource(QwenGatedDeltaNetAttention.forward_cuda))
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_fused_gdn_gated_rms_norm"
    ]
    assert len(calls) == 1
    (hook_call,) = calls
    assert not hook_call.args
    return {keyword.arg for keyword in hook_call.keywords if keyword.arg}


@pytest.mark.parametrize("z_shape", [(3, 64), (3, 4, 16)], ids=["z_rows", "z_heads"])
def test_output_projection_calls_the_fused_gated_norm_then_out_proj(z_shape):
    """With _fused_gdn_gated_rms_norm set, the output projection calls it with
    upstream's keywords: the core attention output as x and out, and z, both
    [tokens, local value dim] whether z comes as rows (input projection) or
    heads (pooled PCP op); the norm's weight, eps and gating; out_proj; the
    local head count and size. out_proj runs on what the hook returns, and
    its output is the layer's; RMSNormGated does not run."""
    hook_result = torch.randn(3, 64)
    hook = MagicMock(return_value=hook_result)
    attn = _projection_attention(hook, separate_z=True)
    attn.norm.weight = torch.randn(16)
    attn.norm.eps = 1e-6
    attn.norm.norm_before_gate = True
    attn.norm.activation = "silu"
    attn.out_proj.return_value = (torch.randn(3, 32), None)
    core_attn_out = torch.randn(3, 64)
    z = torch.randn(z_shape)

    output = attn._apply_output_projection(core_attn_out, z, 3)

    hook.assert_called_once()
    assert not hook.call_args.args
    kwargs = hook.call_args.kwargs
    assert set(kwargs) == _upstream_gated_norm_keywords()
    assert kwargs["x"].shape == (3, 64)
    torch.testing.assert_close(kwargs["x"], core_attn_out, rtol=0, atol=0)
    assert kwargs["out"] is kwargs["x"]
    assert kwargs["z"].shape == (3, 64)
    torch.testing.assert_close(kwargs["z"], z.reshape(3, 64), rtol=0, atol=0)
    assert kwargs["weight"] is attn.norm.weight
    assert kwargs["out_proj"] is attn.out_proj
    assert kwargs["eps"] == 1e-6
    assert kwargs["num_v_heads"] == 4
    assert kwargs["head_v_dim"] == 16
    assert kwargs["norm_before_gate"] is True
    assert kwargs["activation"] == "silu"
    attn.out_proj.assert_called_once_with(hook_result)
    assert output is attn.out_proj.return_value[0]
    attn.norm.assert_not_called()


def test_output_projection_runs_the_norm_and_out_proj_without_the_hook():
    """Unset (the default), the output projection is main's: RMSNormGated on
    the heads, then out_proj on the flattened rows."""
    attn = _projection_attention(None, separate_z=True)
    attn.norm.return_value = torch.randn(3, 4, 16)
    attn.out_proj.return_value = (torch.randn(3, 32), None)
    core_attn_out = torch.randn(3, 64)
    z = torch.randn(3, 4, 16)

    output = attn._apply_output_projection(core_attn_out, z, 3)

    assert output is attn.out_proj.return_value[0]
    norm_in, norm_z = attn.norm.call_args.args
    torch.testing.assert_close(norm_in, core_attn_out.view(3, 4, 16), rtol=0, atol=0)
    assert norm_z is z
    (projected,) = attn.out_proj.call_args.args
    torch.testing.assert_close(
        projected, attn.norm.return_value.reshape(3, 64), rtol=0, atol=0
    )


def _reference_gated_norm(layer, z_seen):
    """A reference implementation of the fused gated norm hook for ``layer``,
    with upstream's keyword-only arguments: RMSNormGated on the heads of x and
    z, returned as out_proj's [tokens, local value dim] input. Records the
    rank of each z it gets."""

    def fused_gdn_gated_rms_norm(
        *,
        x,
        z,
        weight,
        out,
        out_proj,
        eps,
        num_v_heads,
        head_v_dim,
        norm_before_gate,
        activation,
    ):
        z_seen.append(z.ndim)
        norm = layer.norm
        assert weight is norm.weight and out_proj is layer.out_proj
        assert (eps, norm_before_gate, activation) == (
            norm.eps,
            norm.norm_before_gate,
            norm.activation,
        )
        assert out is x
        heads = (x.shape[0], num_v_heads, head_v_dim)
        return norm(x.view(heads), z.reshape(heads)).reshape(x.shape)

    return fused_gdn_gated_rms_norm


def _filled_gdn_attention(make_gdn_attention):
    """A real GDN layer (32 value heads of 128, BF16) with seeded weights."""
    attention, _ = make_gdn_attention(1, 0)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in attention.parameters():
            if parameter.dtype.is_floating_point:
                values = 0.05 * torch.randn(parameter.shape, generator=generator)
                parameter.copy_(values.to(parameter.dtype))
        weight = attention.norm.weight
        values = 1 + 0.1 * torch.randn(weight.shape, generator=generator)
        weight.copy_(values.to(weight.dtype))
    return attention


def _bf16(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(torch.bfloat16)


def test_a_reference_gated_norm_matches_the_unhooked_layer_with_2d_z(
    make_gdn_attention, monkeypatch
):
    """Through the layer's forward (input projection, the core attention op
    stubbed with a fixed output, output projection): a reference hook that
    computes RMSNormGated gets z as 2D rows, the layer's out_proj runs on its
    result, and the output is the unhooked layer's exactly."""
    attention = _filled_gdn_attention(make_gdn_attention)
    rows = 5
    core = _bf16((rows, 32, 128), seed=1)
    attention.kv_cache = (torch.zeros(1), torch.zeros(1))
    attention.gdn_op = lambda *args: core
    metadata = SimpleNamespace(mamba_prefill_ckpt_offsets=None, use_pcp_streaming=False)
    monkeypatch.setattr(
        gdn_attention_op,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={attention.prefix: metadata}),
    )
    monkeypatch.setattr(
        gdn_attention_op,
        "extract_mamba_step_metadata",
        lambda prefix, meta: (None, None, None, None),
    )
    hidden_states = _bf16((rows, 128), seed=2)

    unhooked = attention.forward(hidden_states)
    z_seen = []
    attention._fused_gdn_gated_rms_norm = _reference_gated_norm(attention, z_seen)
    hooked = attention.forward(hidden_states)

    assert z_seen == [2]
    assert unhooked.shape == (rows, 128)
    torch.testing.assert_close(hooked, unhooked, rtol=0, atol=0)


def test_a_reference_gated_norm_matches_the_unhooked_layer_with_pooled_pcp_z(
    make_gdn_attention, monkeypatch
):
    """Through the pooled PCP forward (the pooled op stubbed with fixed core
    attention output and 3D z): the layer flattens z, so a reference hook that
    computes RMSNormGated gets it as 2D rows too, and the output is the
    unhooked layer's exactly."""
    attention = _filled_gdn_attention(make_gdn_attention)
    rows = 5
    core, z = _bf16((rows, 32, 128), seed=3), _bf16((rows, 32, 128), seed=4)
    attention.gdn_pooled_pcp_op = lambda hidden_states, *args: (core, z)
    attention._require_pcp_projection_parameters = lambda: (torch.zeros(1, 1), None)
    metadata = SimpleNamespace(
        use_pcp_streaming=True,
        mamba_state_indices=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([rows], dtype=torch.int32),
        mamba_prefill_ckpt_offsets=None,
        mamba_prefill_ckpt_indices=None,
    )
    hidden_states = _bf16((rows, 128), seed=5)
    pool = torch.zeros(4, 12, 2)

    unhooked = attention._forward_fused_pooled_pcp(hidden_states, pool, metadata)
    z_seen = []
    attention._fused_gdn_gated_rms_norm = _reference_gated_norm(attention, z_seen)
    hooked = attention._forward_fused_pooled_pcp(hidden_states, pool, metadata)

    assert z_seen == [2]
    assert unhooked.shape == (rows, 128)
    torch.testing.assert_close(hooked, unhooked, rtol=0, atol=0)


class _Proj:
    """An input projection stand-in (a layer built without __init__ takes no
    modules): records its forward inputs and returns a fixed output."""

    def __init__(self, out, quant_method, bias=None, skip_bias_add=False):
        self.out = out
        self.quant_method = quant_method
        self.bias = bias
        self.skip_bias_add = skip_bias_add
        self.forward_inputs = []

    def __call__(self, x):
        self.forward_inputs.append(x)
        return self.out, None


class _PrequantMethod(PrequantLinearMethod):
    """A linear method that takes pre-quantized rows; records each call."""

    def __init__(self, out):
        self.out = out
        self.calls = []

    def apply_prequant(self, layer, x_q, x_s, bias=None):
        self.calls.append((layer, x_q, x_s, bias))
        return self.out


def _prequant_rows(num_tokens, hidden, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, hidden, generator=g)
    scale = x.abs().amax(dim=1, keepdim=True) / 448.0
    return (x / scale).to(torch.float8_e4m3fn), scale.to(torch.float32)


def _bare_gdn_attn():
    """The forward's projection stage on a layer built without __init__: 4
    value heads and 2 key heads of 16, one TP rank, mocked core op, norm and
    out_proj (the harness of the forward tests above)."""
    attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
    attn.num_spec = 0
    attn.head_v_dim = 16
    attn.num_v_heads = 4
    attn.tp_size = 1
    attn.prefix = "test_layer"
    attn.gqa_interleaved_layout = False
    attn.key_dim = 32
    attn.num_k_heads = 2
    attn.head_k_dim = 16
    attn.value_dim = 64
    attn.conv1d = MagicMock()
    attn.conv1d.weight = torch.randn(1)
    attn.conv1d.bias = torch.randn(1)
    attn.A_log = torch.randn(1)
    attn.dt_bias = torch.randn(1)
    attn.kv_cache = (torch.ones(1), torch.ones(1))
    attn.gdn_op = MagicMock(return_value=torch.randn(2, 4, 16))
    attn.norm = MagicMock(return_value=torch.randn(2, 4, 16))
    attn.out_proj = MagicMock(return_value=(torch.ones(2, 64), None))
    metadata = MagicMock()
    metadata.seq_lens = torch.ones(2)
    metadata.block_tables = torch.tensor([5, 6, 7, 8])
    metadata.mamba_state_indices = None
    metadata.query_start_loc = torch.zeros(2)
    metadata.request_distribution = torch.zeros(3)
    metadata.mamba_request_distribution = None
    metadata.mamba_slot_read_offsets = None
    metadata.mamba_prefill_ckpt_offsets = None
    metadata.use_pcp_streaming = False
    forward_context = MagicMock()
    forward_context.attn_metadata = {"test_layer": metadata}
    return attn, forward_context


@pytest.mark.parametrize("split_qkv_z", [False, True], ids=["qkvz", "qkv_z"])
@patch("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context")
def test_forward_hands_prequant_rows_to_the_methods_that_take_them(
    mock_get_forward_context, split_qkv_z
):
    """With `prequant`, each input projection whose method is a
    PrequantLinearMethod applies it to the FP8 rows and scales (with the
    layer's bias unless the layer skips adding it); the layer's own forward
    does not run, and the core op sees the method outputs."""
    attn, forward_context = _bare_gdn_attn()
    mock_get_forward_context.return_value = forward_context
    mixed_qkv = torch.randn(2, 128)
    z = torch.randn(2, 64)
    ba = torch.randn(2, 8)
    bias = torch.randn(1)
    if split_qkv_z:
        projs = {
            "in_proj_qkv": _Proj(None, _PrequantMethod(mixed_qkv), bias=bias),
            "in_proj_z": _Proj(None, _PrequantMethod(z)),
        }
    else:
        projs = {
            "in_proj_qkvz": _Proj(
                None, _PrequantMethod(torch.cat((mixed_qkv, z), -1)), bias=bias
            )
        }
    projs["in_proj_ba"] = _Proj(
        None, _PrequantMethod(ba), bias=torch.randn(1), skip_bias_add=True
    )
    for name, proj in projs.items():
        setattr(attn, name, proj)
    x_q, x_s = _prequant_rows(2, 64)

    attn.forward(x_q, prequant=(x_q, x_s))

    # The fused q|k|v projection adds its bias; in_proj_z has none and
    # in_proj_ba skips adding its own.
    expected_bias = {"in_proj_qkv": bias, "in_proj_qkvz": bias}
    for name, proj in projs.items():
        assert proj.forward_inputs == []
        ((layer, got_q, got_s, got_bias),) = proj.quant_method.calls
        assert layer is proj and got_q is x_q and got_s is x_s
        assert got_bias is expected_bias.get(name)
    core_args = attn.gdn_op.call_args[0]
    torch.testing.assert_close(core_args[0], mixed_qkv)
    torch.testing.assert_close(core_args[1], ba[:, :4])
    torch.testing.assert_close(core_args[2], ba[:, 4:])
    torch.testing.assert_close(attn.norm.call_args[0][1], z.reshape(2, 4, 16))


@patch("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_forward_context")
def test_forward_runs_other_methods_on_the_dequantized_prequant_rows(
    mock_get_forward_context,
):
    """A projection whose method is not a PrequantLinearMethod runs its own
    forward on the dequantized rows. An `apply_prequant` attribute alone does
    not make a method take pre-quantized rows."""
    attn, forward_context = _bare_gdn_attn()
    mock_get_forward_context.return_value = forward_context
    stand_in = SimpleNamespace(apply_prequant=MagicMock())
    attn.in_proj_qkvz = _Proj(torch.randn(2, 192), stand_in)
    attn.in_proj_ba = _Proj(None, _PrequantMethod(torch.randn(2, 8)))
    x_q, x_s = _prequant_rows(2, 64, seed=1)

    attn.forward(x_q, prequant=(x_q, x_s))

    stand_in.apply_prequant.assert_not_called()
    (rows,) = attn.in_proj_qkvz.forward_inputs
    assert rows.dtype == torch.bfloat16
    torch.testing.assert_close(
        rows, (x_q.to(torch.float32) * x_s).to(torch.bfloat16), rtol=0, atol=0
    )
    assert len(attn.in_proj_ba.quant_method.calls) == 1


@pytest.mark.parametrize("tp_size", [1, 2, 8])
def test_the_397b_fp8_input_projection_takes_prequantized_rows(
    make_gdn_attention, tp_size
):
    """The Qwen3.5-397B FP8 checkpoint's GDN layer (16 key and 64 value heads
    of 128, hidden 4096, 128 x 128 block scales, in_proj_b and in_proj_a left
    bf16) requantizes in_proj_qkvz per channel at load, so the model patch's
    FP8 row gather and fused input norm admit it at every decode and prefill
    TP size; the bf16 in_proj_ba is not admitted."""
    from vllm_torchtpu.models.vllm import qwen3_next_patch

    attention, _ = make_gdn_attention(
        tp_size,
        0,
        "fp8_block",
        num_key_heads=16,
        num_value_heads=64,
        hidden_size=4096,
    )
    for proj in (attention.in_proj_qkvz, attention.in_proj_ba):
        proj.quant_method.process_weights_after_loading(proj)
    qkvz = attention.in_proj_qkvz
    assert qkvz.weight.dtype == torch.float8_e4m3fn
    assert qwen3_next_patch._takes_prequant_rows(qkvz)
    assert attention.in_proj_ba.weight.dtype == torch.bfloat16
    assert not qwen3_next_patch._takes_prequant_rows(attention.in_proj_ba)


def test_the_pooled_pcp_forward_refuses_pre_quantized_rows():
    """The pooled PCP forward reads hidden_states, which would hold the FP8 rows
    without their scales, so it refuses pre-quantized rows instead of dropping
    them."""
    layer = SimpleNamespace(
        kv_cache=[torch.zeros(4)], _has_active_pooled_pcp_state=lambda _kv: True
    )
    rows = torch.zeros(2, 8, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="takes no pre-quantized rows"):
        VllmGatedDeltaNetAttention.forward(
            layer, rows, prequant=(rows, torch.ones(2, 1))
        )
