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
"""CPU unit tests for batched_rpa compact_lse configuration and gating."""

from unittest.mock import MagicMock, patch

import jax.numpy as jnp

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper


def _mock_tpu_info(vmem_capacity_bytes: int = 64 * 1024 * 1024):
    mock = MagicMock()
    mock.generation = 7
    mock.chip_version = "v7x"
    mock.num_lanes = 128
    mock.num_sublanes = 8
    mock.mxu_column_size = 128
    mock.vmem_capacity_bytes = vmem_capacity_bytes
    mock.fp8_ops_per_second = 2
    mock.bf16_ops_per_second = 1
    return mock


def test_lse_compact_shape_and_block_sizing():
    model_cfg = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=1025,
        num_page_indices=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        return_lse=True,
        compact_lse=True,
    )
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_mock_tpu_info(),
    ):
        decode_blk, prefill_blk = wrapper.calculate_block_sizes(
            model_cfg, serve_cfg, 64 * 1024 * 1024
        )
        rpa_cfg = configs.RpaConfigs(
            block=prefill_blk,
            model=model_cfg,
            serve=serve_cfg,
            vmem_limit_bytes=64 * 1024 * 1024,
            mode=configs.RpaCase.MIXED,
        )
        assert rpa_cfg.lse_compact_shape == (9, 16, 128)
        assert decode_blk.bq_sz >= 1


def test_env_compact_lse_gates_small_buckets(monkeypatch):
    seen_compact: list[bool] = []

    def fake_rpa_kernel(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen_compact.append(bool(cfgs.serve.compact_lse))
        q_hbm = args[5]
        kv_cache = args[7]
        lse_hbm = args[8]
        return q_hbm, kv_cache, lse_hbm

    monkeypatch.setattr(wrapper.kernel, "rpa_kernel", fake_rpa_kernel)
    monkeypatch.setattr(wrapper.schedule, "generate_rpa_metadata", lambda *a, **k: None)
    monkeypatch.setattr(
        "jax.experimental.pallas.tpu.get_tpu_info",
        lambda: _mock_tpu_info(),
    )
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_COMPACT_LSE", True)

    def _run(total_q_tokens: int, compact_arg: bool | None = None):
        q = jnp.zeros((total_q_tokens, 8, 128), jnp.bfloat16)
        k = jnp.zeros((total_q_tokens, 1, 128), jnp.bfloat16)
        v = jnp.zeros((total_q_tokens, 1, 128), jnp.bfloat16)
        kv_cache = jnp.zeros((4, 16, 1, 2, 128), jnp.bfloat16)
        kv_lens = jnp.array([total_q_tokens], jnp.int32)
        page_indices = jnp.arange(16, dtype=jnp.int32)
        cu_q_lens = jnp.array([0, total_q_tokens], jnp.int32)
        dist = jnp.array([0, 0, 1], jnp.int32)
        return wrapper.ragged_paged_attention(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            return_lse=True,
            compact_lse=compact_arg,
        )

    with wrapper.jax.disable_jit():
        seen_compact.clear()
        _, _, lse_512 = _run(512, None)
        assert lse_512.shape == (512, 8)
        assert seen_compact == [False, False]

        seen_compact.clear()
        _, _, lse_1024 = _run(1024, None)
        assert lse_1024.shape == (1024, 8)
        assert seen_compact == [True, True]

        seen_compact.clear()
        _, _, lse_explicit = _run(512, True)
        assert lse_explicit.shape == (512, 8)
        assert seen_compact == [True, True]
