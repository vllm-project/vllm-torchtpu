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

import functools
import re
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.envs as vllm_envs
from jax.sharding import PartitionSpec
from model_features_test_utils import turn_on
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout, flat_manager_ids
from vllm_torchtpu.layers.adapter.custom_ops import gdn_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
    gdn_attention_core_tpu_pcp_prefill,
)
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


def test_norm_quant_switch_is_off_by_default(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_GDN_NORM_QUANT_FUSED", raising=False)
    assert envs.environment_variables["TPU_GDN_NORM_QUANT_FUSED"]() == "0"
    monkeypatch.setenv("TPU_GDN_NORM_QUANT_FUSED", "layout")
    assert envs.environment_variables["TPU_GDN_NORM_QUANT_FUSED"]() == "layout"
    monkeypatch.setenv("TPU_GDN_NORM_QUANT_FUSED", "transposed")
    with pytest.raises(ValueError, match="TPU_GDN_NORM_QUANT_FUSED"):
        envs.environment_variables["TPU_GDN_NORM_QUANT_FUSED"]()


@pytest.mark.parametrize(
    ("switch", "token_major"), [(None, False), ("0", False), ("layout", True)]
)
@patch(
    "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
    return_value=8,
)
@patch(
    "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
)
def test_pooled_pcp_op_output_layout_follows_the_norm_quant_switch(
    mock_get_pcp_mesh,
    _mock_get_pcp_world_size,
    switch,
    token_major,
    cpu_vllm_config_context,
    monkeypatch,
):
    if switch is None:
        monkeypatch.delenv("TPU_GDN_NORM_QUANT_FUSED", raising=False)
    else:
        monkeypatch.setenv("TPU_GDN_NORM_QUANT_FUSED", switch)
    attn = _qwen35_397b_gdn_attn("layout_test_layer")
    attn.norm = _qwen38_gated_norm()
    mock_get_pcp_mesh.return_value = SimpleNamespace(shape={"pcp": 8, "tp": 1})
    fake_jax_op = MagicMock()
    with (
        set_vllm_model_wrapper_context(
            mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
        ),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            return_value=fake_jax_op,
        ) as mock_pcp_jax_op,
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "run_jax_gdn_attention_pooled_pcp_prefill_projection",
        ) as mock_run,
    ):
        mock_run.return_value = (MagicMock(), MagicMock(), MagicMock())
        attn._build_pooled_pcp_gdn_op()
        ops = {c.args[0]: c for c in mock_pcp_jax_op.call_args_list}
        gdn_op = ops.pop("pallas::gdn_attention_pooled_pcp_fused_layout_test_layer")
        gdn_op.args[1](*([MagicMock()] * 14))

    assert attn._pcp_token_major_output is token_major
    assert mock_run.call_args.kwargs["token_major_output"] is token_major
    # The token-major output comes with its norm op.
    assert list(ops) == (
        ["pallas::gdn_token_major_gated_norm_layout_test_layer"] if token_major else []
    )
    _, output_spec, z_spec = gdn_op.kwargs["output_partition_specs"]
    expected_spec = (
        PartitionSpec("pcp", "tp") if token_major else PartitionSpec("pcp", "tp", None)
    )
    assert output_spec == z_spec == expected_spec
    hidden_states = torch.zeros((16, 64))
    pool = torch.zeros((4, 8))
    gdn_fake = fake_jax_op.register_fake.call_args_list[-1].args[0]
    _, fake_output, fake_z = gdn_fake(hidden_states, None, None, None, pool)
    expected_shape = (16, 64 * 128) if token_major else (16, 64, 128)
    assert fake_output.shape == fake_z.shape == expected_shape


def _qwen38_gated_norm(head_v_dim: int = 128):
    """The RMSNormGated settings of Qwen3.8's GDN layers (per head, gate after
    the norm, SiLU), as a stand-in a layer built without __init__ can hold."""
    return SimpleNamespace(
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        activation="silu",
        weight=(1 + 0.1 * torch.randn(head_v_dim)).to(torch.bfloat16),
    )


def _to_jax(t: torch.Tensor) -> jnp.ndarray:
    return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)


def _to_torch(a: jnp.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(a.astype(jnp.float32))).to(torch.bfloat16)


def _per_head_gated_norm_jax(x3, z3, weight, eps):
    """Today's path in JAX: the [tokens, heads, head_dim] view with the ops XLA
    compiles torch_tpu's RMSNormGated.forward_native into (x * x for pow 2,
    the sum times 1 / head_dim for the mean, z / (1 + exp(-z)) for SiLU)."""
    x32 = x3.astype(jnp.float32)
    variance = jnp.sum(x32 * x32, axis=-1, keepdims=True) * (1.0 / x3.shape[-1])
    out = (x32 * jax.lax.rsqrt(variance + eps)) * weight.astype(jnp.float32)
    z32 = z3.astype(jnp.float32)
    out = out * (z32 / (1.0 + jnp.exp(-z32)))
    return out.astype(x3.dtype).reshape(x3.shape[0], -1)


def test_token_major_gated_norm_matches_the_per_head_views():
    """gated_rms_norm_token_major computes today's per-head gated norm.

    Against the same ops on the [tokens, heads, head_dim] views (both on XLA
    CPU) the result is bit-identical: max absolute and relative difference 0,
    since each head's variance sums the same contiguous head_dim run. Against
    torch's RMSNormGated (ATen CPU exp and divide) it is within one BF16 ulp.
    """
    from vllm_torchtpu.layers.core.gdn_attention import gated_rms_norm_token_major

    torch.manual_seed(0)
    num_tokens, heads, head_dim = 40, 16, 128
    norm = _qwen38_gated_norm(head_dim)
    x = (4 * torch.randn(num_tokens, heads, head_dim)).to(torch.bfloat16)
    z = (4 * torch.randn(num_tokens, heads, head_dim)).to(torch.bfloat16)

    got = gated_rms_norm_token_major(
        _to_jax(x).reshape(num_tokens, -1),
        _to_jax(z).reshape(num_tokens, -1),
        _to_jax(norm.weight),
        head_dim=head_dim,
        eps=norm.eps,
    )
    per_head = _per_head_gated_norm_jax(
        _to_jax(x), _to_jax(z), _to_jax(norm.weight), norm.eps
    )
    assert got.shape == (num_tokens, heads * head_dim)
    assert got.dtype == jnp.bfloat16
    got32 = np.asarray(got.astype(jnp.float32))
    per_head32 = np.asarray(per_head.astype(jnp.float32))
    abs_diff = np.abs(got32 - per_head32)
    rel_diff = abs_diff / np.maximum(np.abs(per_head32), 1e-30)
    assert abs_diff.max() == 0.0 and rel_diff.max() == 0.0
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(per_head).view(np.uint16)
    )
    # Each head landed in its own 128-column group.
    assert per_head32.std(axis=1).min() > 0

    from vllm.model_executor.layers.layernorm import RMSNormGated

    torch_norm = RMSNormGated.forward_static(
        x, z, norm.weight, norm.eps, x.dtype, norm_before_gate=True, activation="silu"
    ).reshape(num_tokens, -1)
    torch.testing.assert_close(_to_torch(got), torch_norm, rtol=2**-7, atol=0)


def _token_major_norm_layer(num_v_heads: int, head_v_dim: int, hidden: int):
    """A layer whose token-major norm op is the JAX function and whose
    out_proj records its input."""
    from vllm_torchtpu.layers.core.gdn_attention import gated_rms_norm_token_major

    attn = _gdn_layer()
    attn.num_v_heads = num_v_heads
    attn.tp_size = 1
    attn.head_v_dim = head_v_dim
    attn.norm = _qwen38_gated_norm(head_v_dim)
    attn.gdn_token_major_norm_op = lambda x, z, weight: _to_torch(
        gated_rms_norm_token_major(
            _to_jax(x), _to_jax(z), _to_jax(weight), head_dim=head_v_dim, eps=1e-6
        )
    )
    out_weight = torch.randn(num_v_heads * head_v_dim, hidden)
    seen = []

    def out_proj(x):
        seen.append(x)
        return x.float() @ out_weight, None

    attn.out_proj = out_proj
    return attn, seen


def test_token_major_output_projection_feeds_out_proj_the_normed_rows():
    torch.manual_seed(0)
    num_tokens, heads, head_dim = 24, 4, 128
    attn, seen = _token_major_norm_layer(heads, head_dim, hidden=8)
    x = torch.randn(num_tokens, heads * head_dim).to(torch.bfloat16)
    z = torch.randn(num_tokens, heads * head_dim).to(torch.bfloat16)

    output = attn._apply_token_major_output_projection(x, z)

    (normed,) = seen
    expected = attn.gdn_token_major_norm_op(x, z, attn.norm.weight)
    assert torch.equal(normed, expected)
    assert output.shape == (num_tokens, 8)


@pytest.mark.parametrize(
    "change",
    [
        {"group_size": 64},
        {"norm_before_gate": False},
        {"activation": "sigmoid"},
        # One weight per channel of all heads instead of one per head channel.
        {"weight": torch.ones(2 * 128, dtype=torch.bfloat16)},
    ],
)
def test_token_major_norm_op_refuses_other_gated_norms(change):
    attn = _qwen35_397b_gdn_attn("layout_test_layer")
    attn.norm = _qwen38_gated_norm()
    vars(attn.norm).update(change)
    with pytest.raises(NotImplementedError, match="TPU_GDN_NORM_QUANT_FUSED=layout"):
        attn._build_token_major_norm_op(MagicMock())


@pytest.mark.parametrize(
    ("num_tokens", "width", "error"),
    [
        (32, 2 * 128, None),
        # 24 tokens are whole 8-token tiles, but each of the 2 PCP shards
        # holds 12.
        (24, 2 * 128, "multiple of 8 tokens"),
        (32, 2 * 128 + 64, "head_dim=128 channels"),
    ],
)
def test_token_major_gated_norm_needs_whole_tiles_per_pcp_shard(
    num_tokens, width, error
):
    from vllm_torchtpu.layers.core.gdn_attention import (
        run_jax_gated_rms_norm_token_major,
    )

    mesh = jax.sharding.AbstractMesh(
        (2, 1), ("pcp", "tp"), (jax.sharding.AxisType.Auto,) * 2
    )
    x = jax.ShapeDtypeStruct((num_tokens, width), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((128,), jnp.bfloat16)
    norm = functools.partial(
        run_jax_gated_rms_norm_token_major, head_dim=128, eps=1e-6, mesh=mesh
    )
    with jax.sharding.use_abstract_mesh(mesh):
        if error is None:
            assert jax.eval_shape(norm, x, x, weight).shape == (num_tokens, width)
            return
        with pytest.raises(ValueError, match=error):
            jax.eval_shape(norm, x, x, weight)


def test_token_major_out_proj_output_matches_todays_path(cpu_vllm_config_context):
    """Both GDN output projections agree after the FP8 out_proj: relative L2
    of the outputs <= 1e-3.

    Today's path runs vLLM's RMSNormGated module on the [tokens, heads,
    head_dim] views; the token-major one runs run_jax_gated_rms_norm_token_major
    on [tokens, heads * head_dim]. Both feed the same out_proj, the per-channel
    FP8 dense path the served jax_op runs (`_quantized_matmul_jax`: per-token
    FP8 quantize of the normed rows, FP8 matmul, both scales), where a norm
    difference can move a token's scale or an FP8 rounding. ATen's CPU exp and
    divide differ from XLA's in the last bit for a few elements; the layout
    itself changes no value (see the per-head test above).
    """
    from vllm.model_executor.layers.layernorm import RMSNormGated

    from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
    from vllm_torchtpu.layers.core.gdn_attention import (
        run_jax_gated_rms_norm_token_major,
    )
    from vllm_torchtpu.layers.core.quantization import quantize_tensor

    torch.manual_seed(0)
    num_tokens, heads, head_dim, hidden = 256, 16, 128, 512
    attn = _gdn_layer()
    # Module state for the real norm submodule; the layer skips __init__.
    torch.nn.Module.__init__(attn)
    attn.num_v_heads = heads
    attn.tp_size = 1
    attn.head_v_dim = head_dim
    attn.norm = RMSNormGated(
        head_dim,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        activation="silu",
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        attn.norm.weight.copy_(1 + 0.1 * torch.randn(head_dim))
    attn.norm.weight.requires_grad_(False)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("pcp", "tp"))
    norm = functools.partial(
        run_jax_gated_rms_norm_token_major,
        head_dim=head_dim,
        eps=attn.norm.eps,
        mesh=mesh,
    )
    attn.gdn_token_major_norm_op = lambda x, z, weight: _to_torch(
        norm(_to_jax(x), _to_jax(z), _to_jax(weight))
    )
    # Online per-channel FP8 weight in the runtime (k, n) layout.
    w_q, w_scale = quantize_tensor(
        0.02 * torch.randn(hidden, heads * head_dim), torch.float8_e4m3fn
    )
    w_q = jnp.asarray(w_q.float().numpy().T).astype(jnp.float8_e4m3fn)
    w_scale = jnp.asarray(w_scale.reshape(hidden).numpy())
    attn.out_proj = lambda x: (
        _to_torch(_quantized_matmul_jax(_to_jax(x), w_q, w_scale)),
        None,
    )
    x = torch.randn(num_tokens, heads, head_dim).to(torch.bfloat16)
    z = (2 * torch.randn(num_tokens, heads, head_dim)).to(torch.bfloat16)

    today = attn._apply_output_projection(x, z, num_tokens).float()
    token_major = attn._apply_token_major_output_projection(
        x.reshape(num_tokens, -1), z.reshape(num_tokens, -1)
    ).float()

    assert token_major.shape == today.shape == (num_tokens, hidden)
    assert today.norm() > 0
    rel_l2 = ((token_major - today).norm() / today.norm()).item()
    assert rel_l2 <= 1e-3, f"relative L2 {rel_l2:.3e}"


@pytest.mark.parametrize("token_major", [False, True])
def test_fused_pooled_pcp_forward_picks_the_output_projection_for_the_layout(
    token_major,
):
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    attn.conv1d = SimpleNamespace(weight=torch.zeros(64, 1, 4), bias=None)
    attn.A_log = torch.zeros(64)
    attn.dt_bias = torch.zeros(64)
    attn.in_proj_ba = lambda hidden: (torch.zeros(hidden.shape[0], 4), None)
    attn._require_pcp_projection_parameters = lambda: (torch.zeros(1, 1), None)
    attn._pcp_token_major_output = token_major
    calls = []
    attn._apply_output_projection = lambda out, _z, n: calls.append(("heads", n))
    attn._apply_token_major_output_projection = lambda out, _z: calls.append(
        ("token_major", out.shape[0])
    )

    def fake_pooled_pcp_op(hidden, *_args):
        shape = (
            (hidden.shape[0], 64 * 128) if token_major else (hidden.shape[0], 64, 128)
        )
        out = torch.zeros(shape)
        return out, out

    attn.gdn_pooled_pcp_op = fake_pooled_pcp_op
    metadata = SimpleNamespace(
        mamba_state_indices=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        request_distribution=torch.tensor([1, 0, 0], dtype=torch.int32),
        seq_lens=torch.full((1,), 8, dtype=torch.int32),
        mamba_prefill_ckpt_offsets=None,
        mamba_prefill_ckpt_indices=None,
        use_pcp_streaming=True,
    )

    attn._forward_fused_pooled_pcp(torch.zeros(8, 8), torch.zeros(4, 12, 2), metadata)

    assert calls == [("token_major" if token_major else "heads", 8)]


def test_norm_quant_switch_admits_the_fused_kernel(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setenv("TPU_GDN_NORM_QUANT_FUSED", "kernel")
    assert envs.environment_variables["TPU_GDN_NORM_QUANT_FUSED"]() == "kernel"


class _PrequantizedOutProjMethod:
    """Stands in for VllmFp8LinearMethodTPU's pre-quantized FP8 entry points."""

    def __init__(self, reason: str | None = None):
        self.reason = reason
        self.validated = []
        self.applied = []

    def validate_prequantized_config(self, layer):
        self.validated.append(layer)
        if self.reason is not None:
            raise NotImplementedError(self.reason)

    def apply_prequantized(self, layer, x_q, x_scale):
        self.applied.append((layer, x_q, x_scale))
        return torch.zeros(x_q.shape[0], 8)


def _build_kernel_mode_op(attn, mock_get_pcp_mesh, fake_jax_op):
    mock_get_pcp_mesh.return_value = SimpleNamespace(shape={"pcp": 8, "tp": 1})
    with (
        set_vllm_model_wrapper_context(
            mesh=_mesh(), vllm_config=_vllm_config(pcp_size=8)
        ),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            return_value=fake_jax_op,
        ) as mock_pcp_jax_op,
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "run_jax_gdn_attention_pooled_pcp_prefill_projection",
        ) as mock_run,
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "fp8_linear_op.register_fp8_linear_ops"
        ) as mock_register,
    ):
        x_q = jnp.zeros((16, 64 * 128), jnp.float8_e4m3fn)
        mock_run.return_value = (jnp.zeros((4, 8)), x_q, jnp.ones((16, 1)))
        gdn_impl = attn._build_pooled_pcp_gdn_op()
        ops = {c.args[0]: c for c in mock_pcp_jax_op.call_args_list}
        gdn_op = ops.pop("pallas::gdn_attention_pooled_pcp_fused_kernel_test_layer")
        norm_weight = MagicMock()
        wrapped_result = gdn_op.args[1](*([MagicMock()] * 14), norm_weight=norm_weight)
    return gdn_impl, gdn_op, ops, mock_run, mock_register, norm_weight, wrapped_result


@patch(
    "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
    return_value=8,
)
@patch(
    "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
)
def test_pooled_pcp_op_hands_out_proj_fp8_input_with_the_kernel_switch(
    mock_get_pcp_mesh, _mock_get_pcp_world_size, cpu_vllm_config_context, monkeypatch
):
    monkeypatch.setenv("TPU_GDN_NORM_QUANT_FUSED", "kernel")
    attn = _qwen35_397b_gdn_attn("kernel_test_layer")
    attn.norm = _qwen38_gated_norm()
    method = _PrequantizedOutProjMethod()
    torch.nn.Module.__init__(attn)
    attn.out_proj = SimpleNamespace(quant_method=method)
    fake_jax_op = MagicMock()
    gdn_impl, gdn_op, ops, mock_run, mock_register, norm_weight, result = (
        _build_kernel_mode_op(attn, mock_get_pcp_mesh, fake_jax_op)
    )

    assert attn._pcp_token_major_output and attn._pcp_fused_norm_quant
    assert method.validated == [attn.out_proj]
    mock_register.assert_called_once()
    # No separate norm op: the gated norm and the quantize run inside the op.
    assert ops == {}
    kwargs = mock_run.call_args.kwargs
    assert kwargs["token_major_output"] is True
    assert kwargs["norm_weight"] is norm_weight
    assert kwargs["norm_eps"] == attn.norm.eps
    # FP8 bits leave the op as uint8, as fp8_linear_op carries them.
    _, x_q, x_scale = result
    assert x_q.dtype == jnp.uint8 and x_q.shape == (16, 64 * 128)
    assert x_scale.shape == (16, 1)
    input_specs = gdn_op.kwargs["input_partition_specs"]
    assert len(input_specs) == 17 and input_specs[-1] == PartitionSpec()
    _, q_spec, scale_spec = gdn_op.kwargs["output_partition_specs"]
    assert q_spec == PartitionSpec("pcp", "tp")
    assert scale_spec == PartitionSpec("pcp", None)
    gdn_fake = fake_jax_op.register_fake.call_args_list[-1].args[0]
    _, fake_q, fake_scale = gdn_fake(
        torch.zeros((16, 64)), None, None, None, torch.zeros((4, 8))
    )
    assert fake_q.dtype == torch.uint8 and fake_q.shape == (16, 64 * 128)
    assert fake_scale.dtype == torch.float32 and fake_scale.shape == (16, 1)

    # The impl passes the norm weight last and out_proj takes its output.
    fake_jax_op.return_value = (torch.zeros(1), fake_q, fake_scale)
    args = [torch.zeros(1)] * 14
    with pytest.raises(ValueError, match="norm weight"):
        gdn_impl(*args)
    x_q_out, scale_out = gdn_impl(*args, norm_weight=attn.norm.weight)
    assert fake_jax_op.call_args.args[-1] is attn.norm.weight
    out = attn._apply_prequantized_output_projection(x_q_out, scale_out)
    assert out.shape == (16, 8)
    assert method.applied == [(attn.out_proj, fake_q, fake_scale)]


@pytest.mark.parametrize("case", ["tp2", "no_prequantized", "refused"])
@patch(
    "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_pcp_world_size",
    return_value=8,
)
@patch(
    "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.get_or_create_pcp_mesh"
)
def test_kernel_switch_refuses_layers_it_cannot_serve(
    mock_get_pcp_mesh,
    _mock_get_pcp_world_size,
    case,
    cpu_vllm_config_context,
    monkeypatch,
):
    monkeypatch.setenv("TPU_GDN_NORM_QUANT_FUSED", "kernel")
    attn = _qwen35_397b_gdn_attn("kernel_test_layer")
    attn.norm = _qwen38_gated_norm()
    if case == "tp2":
        quant_method, match = _PrequantizedOutProjMethod(), "TP size 1"
    elif case == "no_prequantized":
        quant_method, match = SimpleNamespace(), "TPU FP8 linear method"
    else:
        quant_method = _PrequantizedOutProjMethod("requires w8a16_max_rows=0")
        match = "w8a16_max_rows"
    torch.nn.Module.__init__(attn)
    attn.out_proj = SimpleNamespace(quant_method=quant_method)
    if case == "tp2":
        attn.tp_size = 2
        with pytest.raises(NotImplementedError, match=match):
            attn._check_fused_norm_quant()
        return
    with pytest.raises(NotImplementedError, match=match):
        _build_kernel_mode_op(attn, mock_get_pcp_mesh, MagicMock())
