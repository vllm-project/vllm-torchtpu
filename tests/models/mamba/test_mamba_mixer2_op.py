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
"""Unit tests for VllmMambaMixer2 custom op, mamba_op_utils, and JAX Mamba-2 core."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from vllm.model_executor.parameter import BasevLLMParameter

from tests.models.mamba.mamba_test_utils import (
    jax_cpu_mesh,
    jit_run_jax_mamba_mixer,
    make_forward_context,
    make_mamba_attn_metadata,
    make_mamba_vllm_config,
    make_mock_mesh,
    passthrough_jax_op,
    setup_cpu_platform_for_dist,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op import (
    VllmMambaMixer2,
)
from vllm_torchtpu.models.mamba.layers.mamba_mixer3 import set_param_weight_loader
from vllm_torchtpu.models.mamba.ops.mamba_utils import (
    TPU_SSD_BLOCK_LEN,
    jax_gated_rms_norm,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


def _fake_mamba_super_init(
    self_obj,
    *,
    cache_config=None,
    num_spec: int = 0,
    use_replayssm: bool = False,
    activation: str | None = "silu",
):
    self_obj.cache_config = cache_config
    self_obj.num_spec = num_spec
    self_obj.use_replayssm = use_replayssm
    self_obj.activation = activation


def _granite_mamba_layer(
    prefix: str = "model.layers.0.mamba",
    *,
    tp_size: int = 1,
    n_groups: int = 4,
    bias: bool = True,
    activation: str | None = "silu",
):
    layer = VllmMambaMixer2.__new__(VllmMambaMixer2)
    torch.nn.Module.__init__(layer)
    layer.prefix = prefix
    layer.tp_size = tp_size
    layer.num_heads = 32
    layer.head_dim = 32
    layer.ssm_state_size = 64
    layer.conv_kernel_size = 4
    layer.n_groups = n_groups
    layer.cache_config = None
    layer.num_spec = 0
    layer.use_replayssm = False
    layer.activation = activation
    layer.intermediate_size = layer.num_heads * layer.head_dim
    layer.groups_ssm_state_size = layer.n_groups * layer.ssm_state_size
    layer.conv_dim = layer.intermediate_size + 2 * layer.groups_ssm_state_size
    layer.tped_intermediate_size = layer.intermediate_size // layer.tp_size
    layer.tped_conv_size = layer.conv_dim // layer.tp_size
    layer.tped_dt_size = layer.num_heads // layer.tp_size
    layer.kv_cache = (torch.tensor([]), torch.tensor([]))
    layer._apply_py_norm = False
    layer.decode_in_proj_op = None

    layer.conv1d = SimpleNamespace(
        weight=torch.randn(layer.tped_conv_size, 1, layer.conv_kernel_size),
        bias=torch.randn(layer.tped_conv_size) if bias else None,
    )
    layer.A = torch.nn.Parameter(-torch.ones(layer.tped_dt_size))
    layer.D = torch.nn.Parameter(torch.ones(layer.tped_dt_size))
    layer.dt_bias = torch.nn.Parameter(torch.zeros(layer.tped_dt_size))
    layer.norm = SimpleNamespace(
        weight=torch.ones(layer.tped_intermediate_size),
        variance_epsilon=1e-5,
        n_groups=n_groups,
    )
    return layer


def _identity_conv_weight(dim: int, kernel_size: int, dtype=jnp.float32) -> jax.Array:
    """Depthwise weight [dim, 1, K] with 1.0 on the current-token tap (K - 1)."""
    w = jnp.zeros((dim, 1, kernel_size), dtype=dtype)
    return w.at[:, 0, kernel_size - 1].set(1.0)


def _sequential_mamba2_reference(
    j_projected_states: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    j_conv_weight: jax.Array,
    j_conv_bias: jax.Array | None,
    j_A: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    has_silu_activation: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent per-token NumPy reference for Mamba-2 (conv1d + SSD scan)."""
    tped_intermediate_size = num_heads * head_dim
    local_groups_ssm = n_groups * d_state
    tped_conv_size = tped_intermediate_size + 2 * local_groups_ssm
    group_repeat = num_heads // n_groups

    num_tokens = j_projected_states.shape[0]
    history = conv_state.shape[1]
    num_slots = recurrent_state.shape[0]

    expected_y = np.zeros((num_tokens, tped_intermediate_size), dtype=np.float32)
    expected_conv = np.array(
        conv_state.astype(jnp.float32), dtype=np.float32, copy=True
    )
    # The cache stores each slot's state transposed, (N, H * P).
    expected_rec = (
        np.array(recurrent_state.astype(jnp.float32), dtype=np.float32, copy=True)
        .reshape(num_slots, d_state, num_heads, head_dim)
        .transpose(0, 2, 3, 1)
    )

    w_np = np.asarray(j_conv_weight.astype(jnp.float32), dtype=np.float32)
    if w_np.ndim == 3:
        w_kd = np.swapaxes(w_np[:, 0, :], 0, 1)
    else:
        w_kd = np.swapaxes(w_np, 0, 1)
    bias_np = (
        np.asarray(j_conv_bias.astype(jnp.float32), dtype=np.float32)
        if j_conv_bias is not None
        else np.zeros((tped_conv_size,), dtype=np.float32)
    )

    num_valid_seqs = int(np.asarray(distribution)[2])
    qsl = np.asarray(query_start_loc)
    slots = np.asarray(state_indices)
    s_lens = np.asarray(seq_lens)

    for s in range(num_valid_seqs):
        q_start = int(qsl[s])
        q_end = int(qsl[s + 1])
        q_len = q_end - q_start
        if q_len <= 0:
            continue
        slot = int(slots[s])
        valid_slot = 0 <= slot < num_slots
        has_init = (int(s_lens[s]) - q_len) > 0 and valid_slot
        c_win = (
            expected_conv[slot].copy()
            if has_init
            else np.zeros((history, tped_conv_size), dtype=np.float32)
        )
        h = (
            jnp.asarray(expected_rec[slot], dtype=jnp.float32)
            if has_init
            else jnp.zeros((num_heads, head_dim, d_state), dtype=jnp.float32)
        )
        for t in range(q_start, q_end):
            row = j_projected_states[t]
            xbc_in = np.asarray(
                row[
                    tped_intermediate_size : tped_intermediate_size + tped_conv_size
                ].astype(jnp.float32),
                dtype=np.float32,
            )
            taps = np.concatenate([c_win, xbc_in[None, :]], axis=0)
            conv_acc = jnp.asarray(
                np.sum(taps * w_kd, axis=0) + bias_np, dtype=jnp.float32
            )
            if has_silu_activation:
                conv_acc = jax.nn.silu(conv_acc)
            xbc = conv_acc.astype(j_projected_states.dtype)
            c_win = np.concatenate([c_win[1:], xbc_in[None, :]], axis=0)

            dt_t = jax.nn.softplus(
                row[tped_intermediate_size + tped_conv_size :].astype(jnp.float32)
                + j_dt_bias.astype(jnp.float32)
            )
            dA_t = jnp.exp(dt_t * j_A.astype(jnp.float32))
            x_t = xbc[:tped_intermediate_size].reshape(num_heads, head_dim)
            b_t = jnp.repeat(
                xbc[
                    tped_intermediate_size : tped_intermediate_size + local_groups_ssm
                ].reshape(n_groups, d_state),
                group_repeat,
                axis=0,
            )
            c_t = jnp.repeat(
                xbc[tped_intermediate_size + local_groups_ssm :].reshape(
                    n_groups, d_state
                ),
                group_repeat,
                axis=0,
            )
            x_f32 = x_t.astype(jnp.float32)
            h = (
                h * dA_t[:, None, None]
                + (x_f32 * dt_t[:, None])[:, :, None]
                * b_t.astype(jnp.float32)[:, None, :]
            )
            y_t = (
                jnp.einsum(
                    "hdn,hn->hd",
                    h,
                    c_t.astype(jnp.float32),
                    precision=jax.lax.Precision.HIGHEST,
                )
                + x_f32 * j_D.astype(jnp.float32)[:, None]
            ).reshape(-1)
            expected_y[t] = np.asarray(y_t, dtype=np.float32)
        if valid_slot:
            expected_conv[slot] = c_win
            expected_rec[slot] = np.asarray(h, dtype=np.float32)

    expected_rec = expected_rec.transpose(0, 3, 1, 2).reshape(
        num_slots, d_state, num_heads * head_dim
    )
    return expected_y, expected_conv, expected_rec


_MAMBA_INIT_KWARGS = {
    "hidden_size": 512,
    "ssm_state_size": 64,
    "conv_kernel_size": 4,
    "intermediate_size": 1024,
    "use_conv_bias": True,
    "use_bias": False,
}


class TestVllmMambaMixer2:
    def test_init_builds_mamba_op(self):
        mock_op = MagicMock()

        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj)

        with (
            set_vllm_model_wrapper_context(
                mesh=make_mock_mesh(), vllm_config=make_mamba_vllm_config()
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "is_conv_state_dim_first",
                return_value=False,
            ),
            patch.object(
                VllmMambaMixer2, "_build_mamba_op", return_value=mock_op
            ) as mock_build,
        ):
            layer = VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

        mock_build.assert_called_once_with()
        assert layer.mamba_op is mock_op

    @pytest.mark.parametrize(
        ("enable_prefix_caching", "mamba_cache_mode"),
        [
            (True, "none"),
            (False, "align"),
            (False, "all"),
        ],
    )
    def test_init_rejects_prefix_caching(
        self, enable_prefix_caching: bool, mamba_cache_mode: str
    ):
        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(
                self_obj,
                cache_config=SimpleNamespace(
                    enable_prefix_caching=enable_prefix_caching,
                    mamba_cache_mode=mamba_cache_mode,
                    use_replayssm=False,
                ),
            )

        with (
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            pytest.raises(
                NotImplementedError,
                match="Prefix caching is not yet supported for MambaMixer2",
            ),
        ):
            VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

    def test_init_rejects_speculative_decoding_and_pcp(self):
        def _super_init_spec(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj, num_spec=3)

        with (
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init_spec,
                autospec=True,
            ),
            pytest.raises(
                NotImplementedError,
                match="Speculative decoding is not yet supported for MambaMixer2",
            ),
        ):
            VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

        layer = _granite_mamba_layer()
        with (
            set_vllm_model_wrapper_context(
                mesh=make_mock_mesh(),
                vllm_config=make_mamba_vllm_config(speculative_config=object()),
            ),
            pytest.raises(
                NotImplementedError,
                match="Speculative decoding is not yet supported for MambaMixer2",
            ),
        ):
            layer._build_mamba_op()

        with (
            set_vllm_model_wrapper_context(
                mesh=make_mock_mesh(), vllm_config=make_mamba_vllm_config(pcp_size=2)
            ),
            pytest.raises(
                NotImplementedError,
                match="Prefill context parallelism",
            ),
        ):
            layer._build_mamba_op()

        with (
            set_vllm_model_wrapper_context(
                mesh=make_mock_mesh(), vllm_config=make_mamba_vllm_config(dcp_size=2)
            ),
            pytest.raises(
                NotImplementedError,
                match="Decode context parallelism",
            ),
        ):
            layer._build_mamba_op()

        with pytest.raises(AssertionError):
            layer._build_mamba_op()

    def test_init_rejects_replayssm(self):
        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj, use_replayssm=True)

        with (
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            pytest.raises(
                NotImplementedError,
                match="--use-replayssm is not supported for MambaMixer2",
            ),
        ):
            VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

    @pytest.mark.parametrize("architecture", ["Mamba2ForCausalLM", None])
    def test_init_rejects_unified_kv_pool(
        self, monkeypatch: pytest.MonkeyPatch, architecture: str | None
    ):
        monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
        fake_cfg = SimpleNamespace(
            model_config=(
                SimpleNamespace(architecture=architecture)
                if architecture is not None
                else None
            ),
            speculative_config=None,
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
        )

        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj)
            self_obj.cache_config = SimpleNamespace(
                enable_prefix_caching=False,
                mamba_cache_mode="none",
                use_replayssm=False,
            )

        with (
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_op_utils."
                "get_current_vllm_config_or_none",
                return_value=fake_cfg,
            ),
            pytest.raises(
                NotImplementedError,
                match="Unified single-tensor Mamba block pool",
            ),
        ):
            VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

    def test_init_rejects_dim_first_conv_state_layout(self):
        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj)

        with (
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "is_conv_state_dim_first",
                return_value=True,
            ),
            pytest.raises(
                NotImplementedError,
                match="VLLM_SSM_CONV_STATE_LAYOUT=DS is not supported",
            ),
        ):
            VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

    def test_init_rejects_unsupported_activation(self):
        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj, activation="gelu")

        with (
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op."
                "is_conv_state_dim_first",
                return_value=False,
            ),
            pytest.raises(
                NotImplementedError,
                match="Unsupported MambaMixer2 activation 'gelu'",
            ),
        ):
            VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

    @pytest.mark.parametrize(
        ("activation", "expected_has_silu"),
        [
            (None, False),
            ("silu", True),
            ("swish", True),
        ],
    )
    def test_build_mamba_op_wires_activation_chunk_size_and_interpret(
        self, activation: str | None, expected_has_silu: bool
    ):
        layer = _granite_mamba_layer("model.layers.0.mamba", activation=activation)
        fake_jax_op = MagicMock()

        with (
            set_vllm_model_wrapper_context(
                mesh=make_mock_mesh(), vllm_config=make_mamba_vllm_config()
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_jax_op,
        ):
            layer._build_mamba_op(interpret=True)

        wrapped_fn = mock_jax_op.call_args.args[1]
        assert wrapped_fn.keywords["has_silu_activation"] is expected_has_silu
        assert wrapped_fn.keywords["chunk_size"] == TPU_SSD_BLOCK_LEN
        assert wrapped_fn.keywords["interpret"] is True

    def test_build_mamba_op_shares_cached_jax_op_across_identical_layers(self):
        layer0 = _granite_mamba_layer("model.layers.0.mamba")
        layer1 = _granite_mamba_layer("model.layers.1.mamba")
        layer2 = _granite_mamba_layer("model.layers.2.mamba", activation=None)
        fake_jax_op = MagicMock()
        shared_mesh = make_mock_mesh()

        with (
            set_vllm_model_wrapper_context(
                mesh=shared_mesh, vllm_config=make_mamba_vllm_config()
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.pallas.jax_op",
                return_value=fake_jax_op,
            ) as mock_jax_op,
        ):
            layer0._build_mamba_op()
            layer1._build_mamba_op()
            assert mock_jax_op.call_count == 1
            assert fake_jax_op.register_fake.call_count == 1

            layer2._build_mamba_op()
            assert mock_jax_op.call_count == 2
            assert fake_jax_op.register_fake.call_count == 2

        assert mock_jax_op.call_args_list[0].args[0].startswith("pallas::mamba_mixer2_")
        assert mock_jax_op.call_args_list[0].kwargs["donate_argnums"] == (1, 2)
        assert mock_jax_op.call_args_list[0].args[1].keywords["interpret"] is False

        fake_fn = fake_jax_op.register_fake.call_args_list[0].args[0]
        proj = torch.zeros(
            (
                16,
                layer0.tped_intermediate_size
                + layer0.tped_conv_size
                + layer0.tped_dt_size,
            )
        )
        conv_state = torch.zeros(
            (8, layer0.conv_kernel_size - 1, layer0.tped_conv_size)
        )
        rec_state = torch.zeros(
            (8, layer0.tped_dt_size, layer0.head_dim, layer0.ssm_state_size)
        )
        fake_conv, fake_rec, fake_out = fake_fn(proj, conv_state, rec_state)
        assert fake_conv.shape == conv_state.shape
        assert fake_rec.shape == rec_state.shape
        assert fake_out.shape == (16, layer0.tped_intermediate_size)

    def test_forward_warmup_and_rejects_unified_single_tensor_pool(self):
        layer = _granite_mamba_layer()
        layer.kv_cache = (torch.tensor([]), torch.tensor([]))
        layer.mamba_op = MagicMock()

        total_proj_dim = (
            layer.tped_intermediate_size + layer.tped_conv_size + layer.tped_dt_size
        )
        layer.in_proj = MagicMock(
            side_effect=lambda x: (torch.ones(x.size(0), total_proj_dim), None)
        )
        layer.norm = MagicMock(side_effect=lambda x, gate: x)
        layer.out_proj = MagicMock(
            side_effect=lambda x: (torch.full((x.size(0), 512), 2.0), None)
        )

        hidden_states = torch.randn(8, 512)
        out = layer.forward(hidden_states)

        layer.mamba_op.assert_not_called()
        layer.norm.assert_not_called()
        assert out.shape == (8, 512)

        layer._apply_py_norm = True
        layer.forward(hidden_states)
        layer.norm.assert_called_once()

        layer.kv_cache = (torch.zeros((4, 16)),)
        with pytest.raises(NotImplementedError, match="Unified single-tensor"):
            layer.forward(hidden_states)

    @patch("vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context")
    def test_forward_executes_mamba_op_and_updates_caches_in_place(
        self, mock_get_forward_context
    ):
        layer = _granite_mamba_layer()
        num_tokens = 12
        max_seqs = 4
        conv_state = torch.zeros(
            (max_seqs, layer.conv_kernel_size - 1, layer.tped_conv_size)
        )
        rec_state = torch.zeros(
            (max_seqs, layer.tped_dt_size, layer.head_dim, layer.ssm_state_size)
        )
        layer.kv_cache = (conv_state, rec_state)

        new_conv = torch.ones_like(conv_state) * 3.0
        new_rec = torch.ones_like(rec_state) * 5.0
        expected_ssm_out = torch.ones((num_tokens, layer.tped_intermediate_size)) * 7.0

        fake_jax_op = MagicMock(return_value=(new_conv, new_rec, expected_ssm_out))
        with (
            set_vllm_model_wrapper_context(
                mesh=make_mock_mesh(), vllm_config=make_mamba_vllm_config()
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.pallas.jax_op",
                return_value=fake_jax_op,
            ),
        ):
            layer.mamba_op = layer._build_mamba_op(interpret=True)

            total_proj_dim = (
                layer.tped_intermediate_size + layer.tped_conv_size + layer.tped_dt_size
            )
            layer.in_proj = MagicMock(
                side_effect=lambda x: (
                    torch.ones(x.size(0), total_proj_dim),
                    None,
                )
            )
            layer.out_proj = MagicMock(side_effect=lambda x: (x[:, :512], None))

            attn_metadata = make_mamba_attn_metadata(
                mamba_state_indices=torch.tensor([0, 1], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
                request_distribution=torch.tensor([0, 2, 2], dtype=torch.int32),
                seq_lens=torch.tensor([6, 6], dtype=torch.int32),
            )
            mock_fc = make_forward_context([layer.prefix], attn_metadata)
            mock_get_forward_context.return_value = mock_fc

            out = layer.forward(torch.randn(num_tokens, 512))

        assert torch.allclose(conv_state, new_conv)
        assert torch.allclose(rec_state, new_rec)
        assert torch.allclose(out, torch.ones(num_tokens, 512) * 7.0)

    @pytest.mark.parametrize(
        ("decode_only_bucket", "weight_transfer", "lora", "py_norm", "builds"),
        [
            (32, None, None, False, True),
            (None, None, None, False, False),
            # An in-place update would leave the copy stale.
            (32, object(), None, False, False),
            (32, None, object(), False, False),  # LoRA adds to the in_proj
            (32, None, None, True, False),  # the PyTorch norm reads its output
        ],
    )
    def test_init_builds_the_decode_in_proj_op_only_where_it_may_run(
        self, decode_only_bucket, weight_transfer, lora, py_norm, builds
    ):
        def _super_init(self_obj, *args, **kwargs):
            _fake_mamba_super_init(self_obj)

        def _build(self_obj, **kwargs):
            self_obj._apply_py_norm = py_norm
            return MagicMock(name=str(kwargs))

        adapter = "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op"
        with (
            patch(
                f"{adapter}.MambaMixer2.__init__",
                side_effect=_super_init,
                autospec=True,
            ),
            patch(f"{adapter}.is_conv_state_dim_first", return_value=False),
            patch(
                f"{adapter}.compiled_decode_only_bucket",
                return_value=decode_only_bucket,
            ),
            patch(
                f"{adapter}.get_current_vllm_config_or_none",
                return_value=SimpleNamespace(
                    weight_transfer_config=weight_transfer, lora_config=lora
                ),
            ),
            patch.object(
                VllmMambaMixer2, "_build_mamba_op", autospec=True, side_effect=_build
            ) as build,
        ):
            layer = VllmMambaMixer2(**_MAMBA_INIT_KWARGS)

        assert (layer.decode_in_proj_op is not None) is builds
        assert build.call_count == 1 + builds

    @pytest.mark.parametrize("width_pad", [8, 0])
    def test_decode_in_proj_copy_only_for_a_misaligned_in_proj(self, width_pad):
        layer = _granite_mamba_layer()
        layer.decode_in_proj_op = MagicMock()
        weight = torch.randn(256, 1280 + width_pad, dtype=torch.bfloat16)
        layer.in_proj = MagicMock(
            weight=weight, bias=None, quant_method=VllmUnquantizedLinearMethod()
        )
        setattr(layer.in_proj, WEIGHT_FLIPPED_ATTR, True)
        setattr(layer.in_proj, KEEP_VLLM_LAYOUT_ATTR, False)
        layer.conv1d.weight = torch.randn(
            layer.tped_conv_size, 1, layer.conv_kernel_size
        )
        layer.process_weights_after_loading()
        # An out dim of whole lane tiles already gets the fast layout.
        assert hasattr(layer, "in_proj_decode_weight") is bool(width_pad)

    @pytest.mark.parametrize("mup", [False, True])
    @patch("vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context")
    def test_decode_in_proj_weight_and_operands(self, mock_get_forward_context, mup):
        layer = _granite_mamba_layer()
        layer.decode_in_proj_op = MagicMock()
        hidden = 256
        width = layer.tped_intermediate_size + layer.tped_conv_size + layer.tped_dt_size
        weight = torch.randn(hidden, width, dtype=torch.bfloat16)
        layer.in_proj = MagicMock(
            weight=weight,
            bias=None,
            quant_method=VllmUnquantizedLinearMethod(),
            side_effect=lambda x: (x @ weight, None),
        )
        setattr(layer.in_proj, WEIGHT_FLIPPED_ATTR, True)
        setattr(layer.in_proj, KEEP_VLLM_LAYOUT_ATTR, False)
        layer.conv1d.weight = torch.randn(
            layer.tped_conv_size, 1, layer.conv_kernel_size
        )
        layer.process_weights_after_loading()
        padded = layer.in_proj_decode_weight
        assert padded.shape == (hidden, -(-width // 128) * 128)
        assert torch.equal(padded[:, :width], weight)
        assert not padded[:, width:].any()

        conv_state = torch.zeros((4, layer.conv_kernel_size - 1, layer.tped_conv_size))
        rec_state = torch.zeros((4, layer.ssm_state_size, layer.tped_intermediate_size))
        layer.kv_cache = (conv_state, rec_state)
        num_tokens = 8
        ssm_out = torch.ones((num_tokens, layer.tped_intermediate_size))
        layer.decode_in_proj_op.return_value = ssm_out
        layer.mamba_op = MagicMock(return_value=ssm_out)
        layer.out_proj = MagicMock(side_effect=lambda x: (x * 2, None))
        mock_get_forward_context.return_value = make_forward_context(
            [layer.prefix],
            make_mamba_attn_metadata(
                mamba_state_indices=torch.tensor([0, 1], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
                request_distribution=torch.tensor([0, 2, 2], dtype=torch.int32),
                seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            ),
        )
        hidden_states = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
        mup_vector = torch.ones(width, dtype=torch.bfloat16) if mup else None

        out = layer.forward(hidden_states, mup_vector)

        assert torch.equal(out, ssm_out * 2)
        if mup:  # the decode copy would skip the scaling
            layer.decode_in_proj_op.assert_not_called()
            assert len(layer.mamba_op.call_args.args) == 13
        else:
            layer.mamba_op.assert_not_called()
            args = layer.decode_in_proj_op.call_args.args
            assert torch.equal(args[0], hidden_states @ weight)
            assert args[3] is hidden_states
            assert args[4] is padded
            assert len(args) == 15

    def test_run_jax_mamba_mixer_e2e_pipeline(self):
        devices = np.asarray(jax.devices()[:1]).reshape((1,))
        mesh = Mesh(devices, axis_names=("model",))

        num_tokens = 16
        max_seqs = 4
        num_heads = 4
        head_dim = 8
        n_groups = 2
        d_state = 8
        kernel_size = 4
        chunk_size = 8
        tped_intermediate_size = num_heads * head_dim
        tped_conv_size = tped_intermediate_size + 2 * n_groups * d_state
        tped_dt_size = num_heads

        j_projected_states = jnp.ones(
            (
                num_tokens,
                tped_intermediate_size + tped_conv_size + tped_dt_size,
            ),
            dtype=jnp.float32,
        )
        conv_state = jnp.zeros(
            (max_seqs, kernel_size - 1, tped_conv_size), dtype=jnp.float32
        )
        recurrent_state = jnp.zeros(
            (max_seqs, d_state, num_heads * head_dim), dtype=jnp.float32
        )
        j_conv_weight = jnp.ones((tped_conv_size, 1, kernel_size), dtype=jnp.float32)
        j_conv_bias = jnp.zeros((tped_conv_size,), dtype=jnp.float32)
        j_A = -jnp.ones((num_heads,), dtype=jnp.float32)
        j_D = jnp.ones((num_heads,), dtype=jnp.float32)
        j_dt_bias = jnp.zeros((num_heads,), dtype=jnp.float32)
        j_norm_weight = jnp.ones((tped_intermediate_size,), dtype=jnp.float32)
        state_indices = jnp.array([0, 1], dtype=jnp.int32)
        query_start_loc = jnp.array([0, 8, 16], dtype=jnp.int32)
        distribution = jnp.array([0, 2, 2], dtype=jnp.int32)
        seq_lens = jnp.array([8, 8], dtype=jnp.int32)

        new_conv, new_rec, y_out = jit_run_jax_mamba_mixer(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            j_conv_bias,
            j_A,
            j_D,
            j_dt_bias,
            j_norm_weight,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            mesh=mesh,
            tped_intermediate_size=tped_intermediate_size,
            tped_conv_size=tped_conv_size,
            tped_dt_size=tped_dt_size,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            rms_norm_eps=1e-5,
            apply_rms_norm=True,
            interpret=True,
        )

        assert new_conv.shape == conv_state.shape
        assert new_rec.shape == recurrent_state.shape
        assert y_out.shape == (num_tokens, tped_intermediate_size)
        assert not jnp.any(jnp.isnan(y_out))
        assert jnp.any(new_conv[0] != 0.0)
        assert jnp.any(new_conv[1] != 0.0)
        assert jnp.all(new_conv[2] == 0.0)
        assert jnp.any(new_rec[0] != 0.0)
        assert jnp.any(new_rec[1] != 0.0)
        assert jnp.all(new_rec[2] == 0.0)

    def test_post_conv1d_silu_activation_applied(self):
        devices = np.asarray(jax.devices()[:1]).reshape((1,))
        mesh = Mesh(devices, axis_names=("model",))

        num_tokens = 8
        max_seqs = 2
        num_heads = 2
        head_dim = 8
        n_groups = 1
        d_state = 8
        kernel_size = 4
        chunk_size = 8
        tped_intermediate_size = num_heads * head_dim
        tped_conv_size = tped_intermediate_size + 2 * n_groups * d_state
        tped_dt_size = num_heads

        j_projected_states = jnp.full(
            (num_tokens, tped_intermediate_size + tped_conv_size + tped_dt_size),
            -1.0,
            dtype=jnp.float32,
        )
        conv_state = jnp.zeros(
            (max_seqs, kernel_size - 1, tped_conv_size), dtype=jnp.float32
        )
        recurrent_state = jnp.zeros(
            (max_seqs, d_state, num_heads * head_dim), dtype=jnp.float32
        )
        j_conv_weight = _identity_conv_weight(tped_conv_size, kernel_size)
        j_A = -jnp.ones((num_heads,), dtype=jnp.float32)
        j_D = jnp.ones((num_heads,), dtype=jnp.float32)
        j_dt_bias = jnp.zeros((num_heads,), dtype=jnp.float32)
        state_indices = jnp.array([0], dtype=jnp.int32)
        query_start_loc = jnp.array([0, 8], dtype=jnp.int32)
        distribution = jnp.array([0, 1, 1], dtype=jnp.int32)
        seq_lens = jnp.array([8], dtype=jnp.int32)

        _, _, y_with_silu = jit_run_jax_mamba_mixer(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            None,
            j_A,
            j_D,
            j_dt_bias,
            None,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            mesh=mesh,
            tped_intermediate_size=tped_intermediate_size,
            tped_conv_size=tped_conv_size,
            tped_dt_size=tped_dt_size,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            apply_rms_norm=False,
            has_silu_activation=True,
            interpret=True,
        )
        _, _, y_without_silu = jit_run_jax_mamba_mixer(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            None,
            j_A,
            j_D,
            j_dt_bias,
            None,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            mesh=mesh,
            tped_intermediate_size=tped_intermediate_size,
            tped_conv_size=tped_conv_size,
            tped_dt_size=tped_dt_size,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            apply_rms_norm=False,
            has_silu_activation=False,
            interpret=True,
        )

        assert not jnp.allclose(y_with_silu, y_without_silu)

    @pytest.mark.parametrize("proj_dtype", [jnp.float32, jnp.bfloat16])
    @pytest.mark.parametrize(
        ("num_tokens", "max_seqs", "active_seqs", "chunk_size"),
        [
            (4, 4, 2, 8),
            (16, 8, 8, 64),
            (4, 8, 3, 64),
            (4, 4, 0, 8),
        ],
    )
    def test_multi_seq_decode_initial_states_and_padded_state_indices(
        self,
        proj_dtype,
        num_tokens: int,
        max_seqs: int,
        active_seqs: int,
        chunk_size: int,
    ):
        devices = np.asarray(jax.devices()[:1]).reshape((1,))
        mesh = Mesh(devices, axis_names=("model",))

        num_heads = 2
        head_dim = 8
        n_groups = 1
        d_state = 8
        kernel_size = 4
        num_slots = max_seqs + 2
        tped_intermediate_size = num_heads * head_dim
        tped_conv_size = tped_intermediate_size + 2 * n_groups * d_state
        tped_dt_size = num_heads

        rng = jax.random.key(7 + chunk_size + active_seqs + num_tokens)
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        j_projected_states = jax.random.normal(
            k1,
            (num_tokens, tped_intermediate_size + tped_conv_size + tped_dt_size),
            dtype=proj_dtype,
        )
        conv_state = jax.random.normal(
            k2, (num_slots, kernel_size - 1, tped_conv_size), dtype=jnp.float32
        )
        conv_orig = np.array(conv_state, copy=True)
        recurrent_state = jax.random.normal(
            k3, (num_slots, d_state, num_heads * head_dim), dtype=jnp.float32
        )
        recurrent_orig = np.array(recurrent_state, copy=True)
        j_conv_weight = jax.random.normal(
            k4, (tped_conv_size, 1, kernel_size), dtype=proj_dtype
        )
        j_A = -jnp.ones((num_heads,), dtype=jnp.float32)
        j_D = jnp.ones((num_heads,), dtype=jnp.float32)
        j_dt_bias = jnp.array([0.5, -0.3], dtype=jnp.float32)

        state_indices = jnp.array(
            [
                s + 1 if s < active_seqs else (0 if s % 2 == 0 else -1)
                for s in range(max_seqs)
            ],
            dtype=jnp.int32,
        )
        query_start_loc = jnp.array(
            [min(s, active_seqs) for s in range(max_seqs + 1)],
            dtype=jnp.int32,
        )
        distribution = jnp.array(
            [active_seqs, active_seqs, active_seqs], dtype=jnp.int32
        )
        seq_lens = jnp.array(
            [
                (1 if s == 1 else 5 + s) if s < active_seqs else 0
                for s in range(max_seqs)
            ],
            dtype=jnp.int32,
        )

        new_conv, new_rec, y_out = jit_run_jax_mamba_mixer(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            None,
            j_A,
            j_D,
            j_dt_bias,
            None,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            mesh=mesh,
            tped_intermediate_size=tped_intermediate_size,
            tped_conv_size=tped_conv_size,
            tped_dt_size=tped_dt_size,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            apply_rms_norm=False,
            has_silu_activation=True,
            interpret=True,
        )
        if active_seqs > 0:
            prefill_distribution = jnp.array([0, 0, active_seqs], dtype=jnp.int32)
            new_conv_prefill, new_rec_prefill, y_prefill = jit_run_jax_mamba_mixer(
                j_projected_states,
                conv_state,
                recurrent_state,
                j_conv_weight,
                None,
                j_A,
                j_D,
                j_dt_bias,
                None,
                state_indices,
                query_start_loc,
                prefill_distribution,
                seq_lens,
                mesh=mesh,
                tped_intermediate_size=tped_intermediate_size,
                tped_conv_size=tped_conv_size,
                tped_dt_size=tped_dt_size,
                num_heads=num_heads,
                head_dim=head_dim,
                n_groups=n_groups,
                d_state=d_state,
                kernel_size=kernel_size,
                chunk_size=chunk_size,
                apply_rms_norm=False,
                has_silu_activation=True,
                interpret=True,
            )

        assert y_out.shape == (num_tokens, tped_intermediate_size)
        assert y_out.dtype == proj_dtype

        expected_y, expected_conv, expected_rec = _sequential_mamba2_reference(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            None,
            j_A,
            j_D,
            j_dt_bias,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
        )
        tol = 2e-2 if proj_dtype == jnp.bfloat16 else 1e-4
        if active_seqs > 0:
            np.testing.assert_allclose(
                np.asarray(y_out[:active_seqs].astype(jnp.float32)),
                expected_y[:active_seqs],
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                np.asarray(y_out[:active_seqs].astype(jnp.float32)),
                np.asarray(y_prefill[:active_seqs].astype(jnp.float32)),
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                np.asarray(new_conv), np.asarray(new_conv_prefill), rtol=tol, atol=tol
            )
            np.testing.assert_allclose(
                np.asarray(new_rec), np.asarray(new_rec_prefill), rtol=tol, atol=tol
            )

        np.testing.assert_array_equal(
            np.asarray(y_out[active_seqs:].astype(jnp.float32)),
            np.zeros((num_tokens - active_seqs, tped_intermediate_size)),
        )
        active_slots = {s + 1 for s in range(active_seqs)}
        for slot in range(num_slots):
            if slot in active_slots:
                np.testing.assert_allclose(
                    np.asarray(new_conv[slot]), expected_conv[slot], rtol=tol, atol=tol
                )
                np.testing.assert_allclose(
                    np.asarray(new_rec[slot]), expected_rec[slot], rtol=tol, atol=tol
                )
            else:
                np.testing.assert_array_equal(
                    np.asarray(new_conv[slot]), conv_orig[slot]
                )
                np.testing.assert_array_equal(
                    np.asarray(new_rec[slot]), recurrent_orig[slot]
                )

    @pytest.mark.parametrize("has_silu_activation", [True, False])
    def test_ragged_mixed_batch_matches_sequential_reference(
        self, has_silu_activation: bool
    ):
        devices = np.asarray(jax.devices()[:1]).reshape((1,))
        mesh = Mesh(devices, axis_names=("model",))

        num_tokens = 24
        num_slots = 8
        num_heads = 4
        head_dim = 8
        n_groups = 2
        d_state = 8
        kernel_size = 4
        chunk_size = 8
        tped_intermediate_size = num_heads * head_dim
        tped_conv_size = tped_intermediate_size + 2 * n_groups * d_state
        tped_dt_size = num_heads

        rng = jax.random.key(987)
        k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
        j_projected_states = jax.random.normal(
            k1,
            (num_tokens, tped_intermediate_size + tped_conv_size + tped_dt_size),
            dtype=jnp.float32,
        )
        conv_state = jax.random.normal(
            k2, (num_slots, kernel_size - 1, tped_conv_size), dtype=jnp.float32
        )
        conv_orig = np.array(conv_state, copy=True)
        recurrent_state = jax.random.normal(
            k3, (num_slots, d_state, num_heads * head_dim), dtype=jnp.float32
        )
        recurrent_orig = np.array(recurrent_state, copy=True)

        j_conv_weight = jax.random.normal(
            k4, (tped_conv_size, 1, kernel_size), dtype=jnp.float32
        )
        j_conv_bias = jax.random.normal(k5, (tped_conv_size,), dtype=jnp.float32) * 0.2
        j_A = jnp.array([-0.4, -0.9, -1.2, -0.6], dtype=jnp.float32)
        j_D = jnp.array([1.5, -0.8, 0.3, 2.0], dtype=jnp.float32)
        j_dt_bias = jnp.array([0.4, -0.2, 0.7, -0.5], dtype=jnp.float32)

        # Include slot 0 as an active request while an inactive entry aliases slot 0
        # and another carries -1.
        state_indices = jnp.array([0, 1, 5, 2, 0, -1], dtype=jnp.int32)
        query_start_loc = jnp.array([0, 1, 2, 13, 18, 18, 18], dtype=jnp.int32)
        distribution = jnp.array([2, 2, 4], dtype=jnp.int32)
        seq_lens = jnp.array([9, 1, 19, 5, 0, 0], dtype=jnp.int32)

        new_conv, new_rec, y_out = jit_run_jax_mamba_mixer(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            j_conv_bias,
            j_A,
            j_D,
            j_dt_bias,
            None,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            mesh=mesh,
            tped_intermediate_size=tped_intermediate_size,
            tped_conv_size=tped_conv_size,
            tped_dt_size=tped_dt_size,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            apply_rms_norm=False,
            has_silu_activation=has_silu_activation,
            interpret=True,
        )

        expected_y, expected_conv, expected_rec = _sequential_mamba2_reference(
            j_projected_states,
            conv_state,
            recurrent_state,
            j_conv_weight,
            j_conv_bias,
            j_A,
            j_D,
            j_dt_bias,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            has_silu_activation=has_silu_activation,
        )
        np.testing.assert_allclose(
            np.asarray(y_out[:18]), expected_y[:18], rtol=1e-4, atol=1e-4
        )
        for slot in (0, 1, 5, 2):
            np.testing.assert_allclose(
                np.asarray(new_conv[slot]), expected_conv[slot], rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(
                np.asarray(new_rec[slot]), expected_rec[slot], rtol=1e-4, atol=1e-4
            )
        for untouched in (3, 4, 6, 7):
            np.testing.assert_array_equal(
                np.asarray(new_conv[untouched]), conv_orig[untouched]
            )
            np.testing.assert_array_equal(
                np.asarray(new_rec[untouched]), recurrent_orig[untouched]
            )

    def test_bfloat16_output_dtype_preservation(self):
        devices = np.asarray(jax.devices()[:1]).reshape((1,))
        mesh = Mesh(devices, axis_names=("model",))

        num_tokens = 8
        max_seqs = 2
        num_heads = 2
        head_dim = 8
        n_groups = 2
        d_state = 8
        kernel_size = 4
        chunk_size = 8
        tped_intermediate_size = num_heads * head_dim
        tped_conv_size = tped_intermediate_size + 2 * n_groups * d_state
        tped_dt_size = num_heads

        j_projected_states = jnp.ones(
            (num_tokens, tped_intermediate_size + tped_conv_size + tped_dt_size),
            dtype=jnp.bfloat16,
        )
        conv_state = jnp.zeros(
            (max_seqs, kernel_size - 1, tped_conv_size), dtype=jnp.float32
        )
        recurrent_state = jnp.zeros(
            (max_seqs, d_state, num_heads * head_dim), dtype=jnp.float32
        )
        j_conv_weight_3d = jnp.ones(
            (tped_conv_size, 1, kernel_size), dtype=jnp.bfloat16
        )
        j_A = -jnp.ones((num_heads,), dtype=jnp.float32)
        j_D = jnp.ones((num_heads,), dtype=jnp.float32)
        j_dt_bias = jnp.zeros((num_heads,), dtype=jnp.float32)
        j_norm_weight = jnp.ones((tped_intermediate_size,), dtype=jnp.bfloat16)
        state_indices = jnp.array([0], dtype=jnp.int32)
        query_start_loc = jnp.array([0, 8], dtype=jnp.int32)
        distribution = jnp.array([0, 1, 1], dtype=jnp.int32)
        seq_lens = jnp.array([8], dtype=jnp.int32)

        for apply_rms_norm in (True, False):
            _, _, y_out = jit_run_jax_mamba_mixer(
                j_projected_states,
                conv_state,
                recurrent_state,
                j_conv_weight_3d,
                None,
                j_A,
                j_D,
                j_dt_bias,
                j_norm_weight,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                mesh=mesh,
                tped_intermediate_size=tped_intermediate_size,
                tped_conv_size=tped_conv_size,
                tped_dt_size=tped_dt_size,
                num_heads=num_heads,
                head_dim=head_dim,
                n_groups=n_groups,
                d_state=d_state,
                kernel_size=kernel_size,
                chunk_size=chunk_size,
                apply_rms_norm=apply_rms_norm,
                interpret=True,
            )
            assert y_out.dtype == jnp.bfloat16

    def test_jax_gated_rms_norm_per_group_and_weight_none(self):
        x = jnp.concatenate(
            [
                jnp.ones((2, 4), dtype=jnp.float32),
                jnp.full((2, 4), 10.0, dtype=jnp.float32),
            ],
            axis=-1,
        )
        gate = jnp.ones((2, 8), dtype=jnp.float32)
        weight = jnp.ones((8,), dtype=jnp.float32)
        eps = 1e-5

        out_grouped = jax_gated_rms_norm(
            x=x,
            gate=gate,
            weight=weight,
            eps=eps,
            n_groups=2,
        )
        np.testing.assert_allclose(
            out_grouped[:, :4], out_grouped[:, 4:], rtol=1e-4, atol=1e-4
        )

        out_no_norm = jax_gated_rms_norm(
            x=x.astype(jnp.bfloat16),
            gate=gate.astype(jnp.bfloat16),
            weight=None,
            eps=eps,
            n_groups=2,
        )
        expected_no_norm = (x * jax.nn.silu(gate)).astype(jnp.bfloat16)
        assert out_no_norm.dtype == jnp.bfloat16
        np.testing.assert_allclose(
            np.asarray(out_no_norm, dtype=np.float32),
            np.asarray(expected_no_norm, dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
        )

    def test_vllm_mamba_mixer2_state_dtype_process_weights_and_loader_helper(self):
        layer = _granite_mamba_layer()
        layer.conv1d.weight = torch.nn.Parameter(
            torch.randn(layer.tped_conv_size, layer.conv_kernel_size)
        )
        with pytest.raises(ValueError, match="Expected 3-D MambaMixer2 conv1d.weight"):
            layer.process_weights_after_loading()

        layer.conv1d.weight = torch.nn.Parameter(
            torch.randn(layer.tped_conv_size, 1, layer.conv_kernel_size)
            .transpose(0, 2)
            .transpose(0, 2)
        )
        for param in (layer.D, layer.dt_bias):
            param.data = param.data.to(torch.bfloat16)
        layer.norm.weight = layer.norm.weight.to(torch.bfloat16)
        expected_d = layer.D.detach().clone()
        layer.process_weights_after_loading()
        assert layer.conv1d.weight.shape == (
            layer.tped_conv_size,
            1,
            layer.conv_kernel_size,
        )
        assert layer.conv1d.weight.is_contiguous()
        assert layer.D.dtype == layer.dt_bias.dtype == torch.float32
        assert layer.norm.weight.dtype == torch.float32
        assert torch.equal(layer.D, expected_d.to(torch.float32))

        # A norm that needs the PyTorch TP fallback keeps its weight dtype.
        layer_py_norm = _granite_mamba_layer(tp_size=2, n_groups=1)
        layer_py_norm.norm.weight = layer_py_norm.norm.weight.to(torch.bfloat16)
        layer_py_norm.process_weights_after_loading()
        assert layer_py_norm.norm.weight.dtype == torch.bfloat16
        assert layer_py_norm.D.dtype == torch.float32

        with (
            patch(
                "vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2.get_state_dtype",
                return_value=(torch.bfloat16, torch.float32),
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op.logger.info_once"
            ) as mock_info_once,
        ):
            assert layer.get_state_dtype() == (torch.float32, torch.float32)
            mock_info_once.assert_called_once()
            assert torch.bfloat16 in mock_info_once.call_args.args

        with (
            patch(
                "vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2.get_state_dtype",
                return_value=(torch.float32, torch.float32),
            ),
            patch(
                "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op.logger.info_once"
            ) as mock_info_once_fp32,
        ):
            assert layer.get_state_dtype() == (torch.float32, torch.float32)
            mock_info_once_fp32.assert_not_called()

        plain_param = torch.nn.Parameter(torch.zeros(4))

        def loader_a(p: torch.Tensor, w: torch.Tensor) -> None:
            p.data.copy_(w)

        def loader_b(p: torch.Tensor, w: torch.Tensor) -> None:
            p.data.copy_(w * 2)

        set_param_weight_loader(plain_param, loader_a)
        set_param_weight_loader(plain_param, loader_b)
        assert plain_param.weight_loader is loader_b

        with (
            patch(
                "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
        ):
            vllm_param = BasevLLMParameter(data=torch.zeros(4), weight_loader=loader_a)
        set_param_weight_loader(vllm_param, loader_b)
        assert vllm_param.weight_loader is loader_b

    def test_use_fused_jax_rms_norm_multiprocess_tp(self):
        layer_tp1 = _granite_mamba_layer(tp_size=1, n_groups=1)
        assert layer_tp1._use_fused_jax_rms_norm() is True

        layer_tp2_sharded = _granite_mamba_layer(tp_size=2, n_groups=4)
        assert layer_tp2_sharded._use_fused_jax_rms_norm() is True

        layer_tp2_replicated = _granite_mamba_layer(tp_size=2, n_groups=2)
        layer_tp2_replicated.norm.n_groups = 1
        assert layer_tp2_replicated._use_fused_jax_rms_norm() is False

        # 1 < norm.n_groups < tp_size requires cross-rank all_gather in self.norm.
        layer_tp4_g2 = _granite_mamba_layer(tp_size=4, n_groups=4)
        layer_tp4_g2.norm.n_groups = 2
        assert layer_tp4_g2._use_fused_jax_rms_norm() is False

        # Weightless norm performs elementwise gating only, so JAX fusion stays valid.
        layer_tp4_g2_weightless = _granite_mamba_layer(tp_size=4, n_groups=4)
        layer_tp4_g2_weightless.norm.n_groups = 2
        layer_tp4_g2_weightless.norm.weight = None
        assert layer_tp4_g2_weightless._use_fused_jax_rms_norm() is True

    def test_mamba2_decoder_layer_oot_dispatch_and_forward(self, request, monkeypatch):
        """Drives `VllmMambaMixer2` through real upstream `Mamba2DecoderLayer`."""
        from transformers import Mamba2Config
        from vllm.config import (
            CacheConfig,
            CompilationMode,
            DeviceConfig,
            VllmConfig,
            set_current_vllm_config,
        )
        from vllm.model_executor.model_loader.weight_utils import (
            finalize_model_weights,
        )
        from vllm.model_executor.models.mamba2 import Mamba2DecoderLayer

        setup_cpu_platform_for_dist(request, monkeypatch)

        hf_cfg = Mamba2Config(
            vocab_size=128,
            hidden_size=64,
            state_size=16,
            num_hidden_layers=1,
            head_dim=16,
            num_heads=8,
            n_groups=2,
            expand=2,
            conv_kernel=4,
            chunk_size=8,
        )
        vllm_cfg = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            cache_config=CacheConfig(enable_prefix_caching=False),
        )
        vllm_cfg.compilation_config.mode = CompilationMode.NONE
        vllm_cfg.model_config = SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            architecture="Mamba2ForCausalLM",
            dtype=torch.float32,
            head_dtype=None,
            max_model_len=128,
        )
        vllm_cfg.cache_config.mamba_cache_mode = "none"
        vllm_cfg.cache_config.mamba_block_size = 128

        mesh = jax_cpu_mesh()
        with (
            set_current_vllm_config(vllm_cfg),
            set_vllm_model_wrapper_context(mesh=mesh, vllm_config=vllm_cfg),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.pallas.jax_op",
                side_effect=passthrough_jax_op,
            ),
        ):
            decoder_layer = Mamba2DecoderLayer(
                config=hf_cfg,
                model_config=vllm_cfg.model_config,
                cache_config=vllm_cfg.cache_config,
                quant_config=None,
                prefix="backbone.layers.0",
            )
            assert isinstance(decoder_layer.mixer, VllmMambaMixer2)
            decoder_layer.mixer.mamba_op = decoder_layer.mixer._build_mamba_op(
                interpret=True
            )

        torch.manual_seed(99)
        with torch.no_grad():
            for name, p in decoder_layer.named_parameters():
                if name.endswith(".A"):
                    p.fill_(-1.0)
                elif "norm" in name:
                    p.fill_(1.0)
                elif p.ndim >= 2:
                    torch.nn.init.normal_(p, mean=0.0, std=0.05)
                else:
                    p.zero_()
        # Drive vLLM's real loader hook (`finalize_model_weights`) so upstream
        # `process_weights_after_loading()` signature drift fails on CPU.
        finalize_model_weights(decoder_layer, torch.device("cpu"))
        assert decoder_layer.mixer.conv1d.weight.is_contiguous()

        conv_shape, ssm_shape = decoder_layer.mixer.get_state_shape()
        total_len, prefill_len = 6, 4
        x_in = torch.randn(total_len, 64, dtype=torch.float32)
        positions = torch.arange(total_len, dtype=torch.long)

        # Full prefill
        conv_full = torch.zeros((2, *conv_shape), dtype=torch.float32)
        ssm_full = torch.zeros((2, *ssm_shape), dtype=torch.float32)
        decoder_layer.mixer.kv_cache = (conv_full, ssm_full)
        meta_full = make_mamba_attn_metadata(
            mamba_state_indices=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, total_len], dtype=torch.int32),
            request_distribution=torch.tensor([0, 1, 1], dtype=torch.int32),
            seq_lens=torch.tensor([total_len], dtype=torch.int32),
        )
        with patch(
            "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context",
            return_value=make_forward_context([decoder_layer.mixer.prefix], meta_full),
        ):
            out_full, res_full = decoder_layer(
                positions=positions, hidden_states=x_in.clone(), residual=None
            )

        # Prefill(0..4) + 2 decode steps
        conv_split = torch.zeros((2, *conv_shape), dtype=torch.float32)
        ssm_split = torch.zeros((2, *ssm_shape), dtype=torch.float32)
        decoder_layer.mixer.kv_cache = (conv_split, ssm_split)
        meta_pre = make_mamba_attn_metadata(
            mamba_state_indices=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, prefill_len], dtype=torch.int32),
            request_distribution=torch.tensor([0, 1, 1], dtype=torch.int32),
            seq_lens=torch.tensor([prefill_len], dtype=torch.int32),
        )
        with patch(
            "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context",
            return_value=make_forward_context([decoder_layer.mixer.prefix], meta_pre),
        ):
            out_pre, res_pre = decoder_layer(
                positions=positions[:prefill_len],
                hidden_states=x_in[:prefill_len].clone(),
                residual=None,
            )

        dec_outs = [out_pre]
        dec_ress = [res_pre]
        for step in range(prefill_len, total_len):
            meta_dec = make_mamba_attn_metadata(
                mamba_state_indices=torch.tensor([0], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                request_distribution=torch.tensor([1, 1, 1], dtype=torch.int32),
                seq_lens=torch.tensor([step + 1], dtype=torch.int32),
            )
            with patch(
                "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context",
                return_value=make_forward_context(
                    [decoder_layer.mixer.prefix], meta_dec
                ),
            ):
                o_d, r_d = decoder_layer(
                    positions=positions[step : step + 1],
                    hidden_states=x_in[step : step + 1].clone(),
                    residual=None,
                )
            dec_outs.append(o_d)
            dec_ress.append(r_d)

        torch.testing.assert_close(
            torch.cat(dec_outs, dim=0), out_full, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            torch.cat(dec_ress, dim=0), res_full, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(conv_split[0], conv_full[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(ssm_split[0], ssm_full[0], rtol=1e-4, atol=1e-4)


@pytest.mark.tpu_test
def test_vllm_mamba_mixer2_torch_compile_tpu(dist_ctx, monkeypatch):
    """Compiled TPU hardware test for `Mamba2DecoderLayer -> VllmMambaMixer2`."""
    del dist_ctx
    from transformers import Mamba2Config
    from vllm.config import (
        CacheConfig,
        CompilationMode,
        DeviceConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.models.mamba2 import Mamba2DecoderLayer

    torch.manual_seed(0)
    tpu_dev = torch.device("tpu")
    tpu_mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1,)), axis_names=("model",))
    hf_cfg = Mamba2Config(
        vocab_size=128,
        hidden_size=64,
        state_size=16,
        num_hidden_layers=1,
        head_dim=16,
        num_heads=8,
        n_groups=2,
        expand=2,
        conv_kernel=4,
        chunk_size=16,
    )
    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="tpu"),
        cache_config=CacheConfig(enable_prefix_caching=False),
    )
    vllm_cfg.compilation_config.mode = CompilationMode.NONE
    vllm_cfg.model_config = SimpleNamespace(
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        architecture="Mamba2ForCausalLM",
        dtype=torch.bfloat16,
        head_dtype=None,
        max_model_len=128,
    )
    vllm_cfg.cache_config.mamba_cache_mode = "none"
    vllm_cfg.cache_config.mamba_block_size = 128

    with (
        torch.device(tpu_dev),
        set_current_vllm_config(vllm_cfg),
        set_vllm_model_wrapper_context(mesh=tpu_mesh, vllm_config=vllm_cfg),
    ):
        layer = Mamba2DecoderLayer(
            config=hf_cfg,
            model_config=vllm_cfg.model_config,
            cache_config=vllm_cfg.cache_config,
            quant_config=None,
            prefix="backbone.layers.0",
        ).to(device=tpu_dev, dtype=torch.bfloat16)
        with torch.no_grad():
            for name, p in layer.named_parameters():
                if name.endswith(".A"):
                    p.fill_(-1.0)
                elif "norm" in name:
                    p.fill_(1.0)
                elif p.ndim >= 2:
                    torch.nn.init.normal_(p, mean=0.0, std=0.05)
                else:
                    p.zero_()
        layer.mixer.process_weights_after_loading()

    conv_shape, ssm_shape = layer.mixer.get_state_shape()
    meta = make_mamba_attn_metadata(
        mamba_state_indices=torch.tensor([0], device=tpu_dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], device=tpu_dev, dtype=torch.int32),
        request_distribution=torch.tensor([0, 1, 1], device=tpu_dev, dtype=torch.int32),
        seq_lens=torch.tensor([8], device=tpu_dev, dtype=torch.int32),
    )
    fc = make_forward_context([layer.mixer.prefix], meta)
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context",
        lambda: fc,
    )

    x = torch.randn(8, 64, device=tpu_dev, dtype=torch.bfloat16)
    pos = torch.arange(8, device=tpu_dev, dtype=torch.long)

    layer.eval()
    layer.requires_grad_(False)
    layer.mixer.kv_cache = (
        torch.zeros((2, *conv_shape), device=tpu_dev, dtype=torch.float32),
        torch.zeros((2, *ssm_shape), device=tpu_dev, dtype=torch.float32),
    )
    with torch.no_grad():
        out_eager, res_eager = layer(positions=pos, hidden_states=x, residual=None)

    layer.mixer.kv_cache = (
        torch.zeros((2, *conv_shape), device=tpu_dev, dtype=torch.float32),
        torch.zeros((2, *ssm_shape), device=tpu_dev, dtype=torch.float32),
    )
    torch._dynamo.reset()
    compiled_layer = torch.compile(layer, backend="tpu", fullgraph=True)
    with torch.no_grad():
        out_compiled, res_compiled = compiled_layer(
            positions=pos, hidden_states=x, residual=None
        )

    assert out_compiled.shape == (8, 64) and out_compiled.dtype == torch.bfloat16
    assert res_compiled.shape == (8, 64) and not torch.isnan(out_compiled).any()
    torch.testing.assert_close(out_compiled, out_eager, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(res_compiled, res_eager, rtol=1e-2, atol=1e-2)


@pytest.mark.tpu_test
def test_decode_in_proj_matches_the_in_proj_on_tpu(dist_ctx, monkeypatch):
    """A decode-only program that projects with the lane-padded in_proj copy
    matches the in_proj path at NemotronH's per-rank TP8 shapes (in_proj
    [2688, 1288]) and 32 decode rows. The two weights get different layouts,
    and the matmul may sum the contraction in another order under each: the
    projection may then differ by one bf16 ulp."""
    del dist_ctx
    from transformers import Mamba2Config
    from vllm.config import (
        CacheConfig,
        CompilationMode,
        DeviceConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2

    adapter = "vllm_torchtpu.models.mamba.adapter.mamba_mixer2_op"
    monkeypatch.setattr(f"{adapter}.compiled_decode_only_bucket", lambda: 32)
    monkeypatch.setattr(f"{adapter}.compiled_token_buckets", lambda: (16, 32, 64))
    torch.manual_seed(0)
    tpu_dev = torch.device("tpu")
    tpu_mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1,)), axis_names=("model",))
    hf_cfg = Mamba2Config(
        vocab_size=128,
        hidden_size=64,
        state_size=16,
        num_hidden_layers=1,
        head_dim=16,
        num_heads=8,
        n_groups=2,
        expand=2,
        conv_kernel=4,
        chunk_size=16,
    )
    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="tpu"),
        cache_config=CacheConfig(enable_prefix_caching=False),
    )
    vllm_cfg.compilation_config.mode = CompilationMode.NONE
    vllm_cfg.model_config = SimpleNamespace(
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        architecture="Mamba2ForCausalLM",
        dtype=torch.bfloat16,
        head_dtype=None,
        max_model_len=128,
    )
    vllm_cfg.cache_config.mamba_cache_mode = "none"
    vllm_cfg.cache_config.mamba_block_size = 128

    with (
        torch.device(tpu_dev),
        set_current_vllm_config(vllm_cfg),
        set_vllm_model_wrapper_context(mesh=tpu_mesh, vllm_config=vllm_cfg),
    ):
        # One NemotronH TP8 rank's mixer: 8 heads of 64, one group of 128.
        mixer = MambaMixer2(
            hidden_size=2688,
            ssm_state_size=128,
            conv_kernel_size=4,
            intermediate_size=512,
            use_conv_bias=True,
            use_bias=False,
            n_groups=1,
            num_heads=8,
            head_dim=64,
            model_config=vllm_cfg.model_config,
            cache_config=vllm_cfg.cache_config,
            prefix="backbone.layers.0.mixer",
        ).to(device=tpu_dev, dtype=torch.bfloat16)
        with torch.no_grad():
            for name, p in mixer.named_parameters():
                if name.endswith(".A"):
                    p.copy_(-torch.rand_like(p) - 0.5)
                elif "norm" in name:
                    p.fill_(1.0)
                else:
                    torch.nn.init.normal_(p, mean=0.0, std=0.05)
        # The [in, out] in_proj the TPU linear method serves.
        mixer.in_proj.quant_method = VllmUnquantizedLinearMethod()
        mixer.in_proj.quant_method.process_weights_after_loading(mixer.in_proj)
        mixer.process_weights_after_loading()
    assert mixer.in_proj.weight.shape == (2688, 1288)
    assert mixer.in_proj_decode_weight.shape == (2688, 1408)

    rows, slots = 32, 33
    meta = make_mamba_attn_metadata(
        mamba_state_indices=torch.arange(1, slots, device=tpu_dev, dtype=torch.int32),
        query_start_loc=torch.arange(rows + 1, device=tpu_dev, dtype=torch.int32),
        request_distribution=torch.tensor(
            [rows, rows, rows], device=tpu_dev, dtype=torch.int32
        ),
        seq_lens=torch.full((rows,), 50, device=tpu_dev, dtype=torch.int32),
    )
    fc = make_forward_context([mixer.prefix], meta)
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils.get_forward_context",
        lambda: fc,
    )
    conv_shape, ssm_shape = mixer.get_state_shape()
    # On the host: each run uploads fresh caches for the op to donate.
    conv0 = torch.randn((slots, *conv_shape))
    ssm0 = torch.randn((slots, *ssm_shape)) * 0.1
    x = torch.randn(rows, 2688, device=tpu_dev, dtype=torch.bfloat16)
    mixer.eval()
    mixer.requires_grad_(False)

    def run():
        mixer.kv_cache = (conv0.to(tpu_dev), ssm0.to(tpu_dev))
        torch._dynamo.reset()
        with torch.no_grad():
            out = torch.compile(mixer, backend="tpu", fullgraph=True)(x)
        return [t.cpu() for t in (out, *mixer.kv_cache)]

    (out, conv, ssm) = run()
    padded = mixer.in_proj_decode_weight
    del mixer.in_proj_decode_weight  # back to the in_proj output
    (ref_out, ref_conv, ref_ssm) = run()
    # The two projections alone, per column group (z | xBC | dt).
    torch._dynamo.reset()
    matmul = torch.compile(torch.matmul, backend="tpu", fullgraph=True)
    width = mixer.in_proj.weight.shape[1]
    with torch.no_grad():
        proj = matmul(x, padded)[:, :width].float().cpu()
        ref_proj = matmul(x, mixer.in_proj.weight).float().cpu()
    proj_ulps = (proj.view(torch.int32) - ref_proj.view(torch.int32)).abs() >> 16
    assert torch.isfinite(out).all()
    # Each live slot's newest conv tap is its row's xBC projection, bf16.
    xbc, ref_xbc = conv[1:, -1], ref_conv[1:, -1]
    ulps = (xbc.view(torch.int32) - ref_xbc.view(torch.int32)).abs() >> 16
    stats = {
        "xbc_differing": float((ulps > 0).float().mean()),
        "xbc_max_ulp": int(ulps.max()),
        "out_max_abs": float((out.float() - ref_out.float()).abs().max()),
        "ssm_max_abs": float((ssm - ref_ssm).abs().max()),
    }
    for name, cols in (("z", slice(0, 512)), ("xbc", slice(512, 1280))):
        stats[f"proj_{name}_max_ulp"] = int(proj_ulps[:, cols].max())
    stats["proj_dt_max_ulp"] = int(proj_ulps[:, 1280:].max())
    stats["proj_differing"] = float((proj_ulps > 0).float().mean())
    assert stats["xbc_max_ulp"] <= 1 and stats["xbc_differing"] < 0.05, stats
    # Measured on tpu7x: 2 of 41216 elements one ulp apart (z and dt columns).
    assert int(proj_ulps.max()) <= 1 and stats["proj_differing"] < 1e-3, stats
    torch.testing.assert_close(conv[:, :-1], ref_conv[:, :-1], rtol=0, atol=0)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(ssm, ref_ssm, rtol=1e-2, atol=1e-3)
