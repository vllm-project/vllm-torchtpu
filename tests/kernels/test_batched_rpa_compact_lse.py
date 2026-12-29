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

from unittest.mock import patch

import jax.numpy as jnp
import pytest

from tests.kernels.test_batched_rpa_config import _create_mock_tpu_info
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper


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
    tpu_64m = _create_mock_tpu_info(7, "v7x", vmem_capacity_bytes=64 * 1024 * 1024)
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_64m):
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
        assert decode_blk == configs.BlockSizes(
            bq_sz=1, bq_c_sz=1, bkv_sz=256, batch_size=8
        )
        assert prefill_blk == configs.BlockSizes(
            bq_sz=256, bq_c_sz=32, bkv_sz=256, batch_size=2
        )

    # Compact LSE is one kernel-wide 2 MiB scratch (not scaled by batch_size).
    tight_model = configs.ModelConfigs(
        num_q_heads=32, num_kv_heads=4, head_dim=128, mask_value=-1e9
    )
    tight_serve = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=32768,
        num_page_indices=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        return_lse=True,
        compact_lse=True,
    )
    tpu_8m = _create_mock_tpu_info(7, "v7x", vmem_capacity_bytes=8 * 1024 * 1024)
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_8m):
        decode_tight, prefill_tight = wrapper.calculate_block_sizes(
            tight_model, tight_serve, 8 * 1024 * 1024
        )
        assert decode_tight == configs.BlockSizes(
            bq_sz=1, bq_c_sz=1, bkv_sz=128, batch_size=6
        )
        assert prefill_tight == configs.BlockSizes(
            bq_sz=128, bq_c_sz=64, bkv_sz=128, batch_size=1
        )


def test_compact_lse_gates_cap_and_unpack(monkeypatch):
    seen_compact: list[bool] = []

    def fake_rpa_kernel(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen_compact.append(bool(cfgs.serve.compact_lse))
        q_hbm = args[5]
        kv_cache = args[7]
        lse_hbm = args[8]
        o_hbm = kwargs.get("o_hbm")
        out_buf = q_hbm if o_hbm is None else o_hbm
        if kwargs.get("alias_q_hbm"):
            return out_buf, kv_cache, lse_hbm, q_hbm
        return out_buf, kv_cache, lse_hbm

    monkeypatch.setattr(wrapper.kernel, "rpa_kernel", fake_rpa_kernel)
    monkeypatch.setattr(wrapper.schedule, "generate_rpa_metadata", lambda *a, **k: None)
    monkeypatch.setattr(
        "jax.experimental.pallas.tpu.get_tpu_info",
        lambda: _create_mock_tpu_info(7, "v7x", vmem_capacity_bytes=64 * 1024 * 1024),
    )

    def _run(
        total_q_tokens: int,
        compact_arg: bool | str = False,
        *,
        num_q_heads: int = 8,
        out_dtype=None,
    ):
        q = jnp.zeros((total_q_tokens, num_q_heads, 128), jnp.bfloat16)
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
            out_dtype=out_dtype,
            return_lse=True,
            compact_lse=compact_arg,  # type: ignore[arg-type]
        )

    with wrapper.jax.disable_jit():
        seen_compact.clear()
        _, _, lse_512 = _run(512, "auto")
        assert lse_512.shape == (512, 8)
        assert seen_compact == [False, False]

        seen_compact.clear()
        _, _, lse_1024 = _run(1024, "auto")
        assert lse_1024.shape == (1024, 8)
        assert seen_compact == [True, True]

        seen_compact.clear()
        _, _, lse_explicit = _run(512, True)
        assert lse_explicit.shape == (512, 8)
        assert seen_compact == [True, True]

        # Mismatched query packing (bf16 -> 2) vs out_dtype packing (f32 -> 1)
        # with non-multiple q_heads_per_kv=3 must unpack cleanly.
        seen_compact.clear()
        _, _, lse_f32_out = _run(512, True, num_q_heads=3, out_dtype=jnp.float32)
        assert lse_f32_out.shape == (512, 3)
        assert seen_compact == [True, True]

        # Buffer > 2 MiB: "auto" falls back with warning_once, True raises.
        # 256 heads * 4096 tokens * 2 bytes = 2 MiB, so 4097 (padded 4224) exceeds cap.
        seen_compact.clear()
        with patch.object(wrapper.logger, "warning_once") as warn_once:
            _, _, lse_cap_auto = _run(4097, "auto", num_q_heads=256)
            assert lse_cap_auto.shape == (4097, 256)
            assert seen_compact == [False, False]
            warn_once.assert_called_once()

        with pytest.raises(ValueError, match="2097152-byte limit"):
            _run(4097, True, num_q_heads=256)

        with pytest.raises(ValueError, match="compact_lse must be bool or 'auto'"):
            _run(512, "invalid")
