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
"""Pooled KDA op layer on CPU: direct-pool path selection and verify/commit."""

import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.gdn_pool_layout import derive_pooled_gdn_state_layout
from vllm_torchtpu.kernels.gdn.v3 import config as gdn_config
from vllm_torchtpu.layers.adapter.custom_ops import kda_attention_op as kop

H, D, KS = 2, 128, 4
PACK, LANES = 2, 640
LOWER_BOUND, EPS = -5.0, 1e-5
K_SPEC = 7
W = K_SPEC + 1


@pytest.fixture(autouse=True)
def _cpu_tpu_info(monkeypatch):
    """Answer `pltpu.get_tpu_info()` on CPU without initializing a TPU."""
    if jax.default_backend() != "tpu":
        v6e = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
        monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v6e)


class _RecordingKernel:
    """Stand-in for `fused_conv1d_gdn` that records its bound arguments."""

    def __init__(self, real):
        self.sig = inspect.signature(real)
        self.calls = []

    def __call__(self, *args, **kwargs):
        bound = self.sig.bind(*args, **kwargs)
        bound.apply_defaults()
        call = dict(bound.arguments)
        self.calls.append(call)
        n_v, d_v = call["n_v"], call["d_v"]
        v = call["qkv"][:, -n_v * d_v :].astype(jnp.float32)
        out = v + 0.25 * call["a"][:, : n_v * d_v].astype(jnp.float32)
        return call["states"], out.astype(call["qkv"].dtype)


@pytest.fixture
def kernel(monkeypatch):
    fake = _RecordingKernel(kop.gdn_wrapper.fused_conv1d_gdn)
    monkeypatch.setattr(kop.gdn_wrapper, "fused_conv1d_gdn", fake)
    return fake


def _bf16(rng, shape, scale=0.5):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


def _pool_rows():
    layout = derive_pooled_gdn_state_layout(
        ssm_bytes=H * D * D * 4,
        conv_bytes=(KS - 1) * 3 * H * D * 4,
        token_bytes=PACK * LANES * 2,
    )
    return layout, -(-layout.required_tokens // 10) * 10


def _batch(rng, query_lens, pad_rows, num_tokens):
    """Persistent-batch layout [windows / decodes][prefill][padding]."""
    layout, rows = _pool_rows()
    num_reqs = len(query_lens)
    lens = list(query_lens) + [0] * pad_rows
    return dict(
        pool=_bf16(rng, (1 + num_reqs, rows, PACK, LANES), 0.05),
        layout=layout,
        mixed_qkv=_bf16(rng, (num_tokens, 3 * H * D)),
        raw_gate=_bf16(rng, (num_tokens, H * D)),
        beta=_bf16(rng, (num_tokens, H)),
        output_gate=_bf16(rng, (num_tokens, H * D)),
        conv_weight=_bf16(rng, (KS, 3, H, D)),
        a_log=jnp.asarray(rng.standard_normal(H), jnp.float32),
        dt_bias=jnp.asarray(rng.standard_normal(H * D), jnp.float32),
        norm_weight=_bf16(rng, (D,)),
        query_start_loc=jnp.asarray(np.cumsum([0] + lens), jnp.int32),
        state_indices=jnp.asarray(
            list(range(1, num_reqs + 1)) + [0] * pad_rows, jnp.int32
        ),
        seq_lens=jnp.asarray([q + 50 for q in query_lens] + [0] * pad_rows, jnp.int32),
        pool_block_tokens=rows * PACK,
    )


def test_six_head_d128_conv_granule_offset_is_770():
    # 6 local heads, d=128 on 5-granule token rows: ssm=154, conv=16 -> 770 granules.
    pool = jnp.zeros((2, 170, PACK, LANES), jnp.bfloat16)
    geom = kop._kda_pool_geometry(
        pool, num_heads=6, head_dim=128, kernel_size=4, pool_block_tokens=340
    )
    assert geom.layout.ssm_tokens == 154
    assert geom.layout.conv_tokens == 16
    assert kop._shared_conv_granule_offset(geom) == 770


def _core(b, **kw):
    return kop._pooled_kda_core(
        b["mixed_qkv"],
        b["raw_gate"],
        b["beta"],
        b["output_gate"],
        b["pool"],
        b["conv_weight"],
        b["a_log"],
        b["dt_bias"],
        b["norm_weight"],
        b["query_start_loc"],
        b["state_indices"],
        b["seq_lens"],
        kw.pop("distribution"),
        lower_bound=LOWER_BOUND,
        eps=EPS,
        pool_block_tokens=b["pool_block_tokens"],
        **kw,
    )


class TestPooledCorePathSelection:
    def _decode_batch(self):
        b = _batch(np.random.default_rng(1), [1, 1, 1, 9], pad_rows=2, num_tokens=16)
        return b, jnp.asarray([3, 4, 4], jnp.int32)

    @pytest.mark.parametrize(
        ("pool_dtype", "pack"),
        [(jnp.bfloat16, 2), (jnp.float8_e4m3fn, 4)],
        ids=["bf16", "fp8"],
    )
    def test_unsharded_pool_streams_directly(self, kernel, pool_dtype, pack):
        b, dist = self._decode_batch()
        num_blocks, rows, _, lanes = b["pool"].shape
        pool_in = jnp.zeros((num_blocks, rows, pack, lanes), pool_dtype)
        b = {**b, "pool": pool_in, "pool_block_tokens": rows * pack}
        out, pool = _core(b, distribution=dist, conv_shard_heads=None)
        (call,) = kernel.calls
        assert call["states"] is pool_in
        assert call["shared_conv_granule_offset"] == b["layout"].ssm_tokens * 5
        assert call["recurrent_dtype"] == jnp.dtype(jnp.float32)
        assert call["conv_dtype"] == jnp.dtype(jnp.float32)
        assert call["read_offsets"] is None
        assert call["num_spec_tokens"] == 0
        assert call["batched_state_write"] == gdn_config.StateWrite.ALL
        assert call["conv_weight"].shape == (3 * H * D, 1, KS)
        assert out.shape == (16, H, D)
        assert pool is pool_in

    def test_direct_path_supports_split_pool_and_window_distribution(self, kernel):
        b, dist = self._decode_batch()
        num_blocks, rows, pack, lanes = b["pool"].shape
        assert rows % 2 == 0
        split_pool = b["pool"].reshape(num_blocks * 2, rows // 2, pack, lanes)
        b = {**b, "pool": split_pool}
        wdist = jnp.asarray([2, 4, 4], jnp.int32)
        _, new_pool = _core(b, distribution=dist, window_distribution=wdist)
        (call,) = kernel.calls
        assert call["states"].shape == (num_blocks, rows, pack, lanes)
        assert call["distribution"] is wdist
        assert new_pool.shape == split_pool.shape

    @pytest.mark.parametrize("conv_shard_heads", [1, H])
    def test_sharded_conv_state_gathers_and_scatters(
        self, kernel, monkeypatch, conv_shard_heads
    ):
        b, dist = self._decode_batch()
        gather_calls = []

        def stop_at_gather(*args, **kwargs):
            gather_calls.append((args, kwargs))
            raise StopIteration

        monkeypatch.setattr(kop.pool_adapters, "gather_region", stop_at_gather)
        with pytest.raises(StopIteration):
            _core(b, distribution=dist, conv_shard_heads=conv_shard_heads)
        assert len(gather_calls) == 1
        assert not kernel.calls

    def test_speculative_window_gathers_and_scatters(self, kernel, monkeypatch):
        b, dist = self._decode_batch()
        gather_calls = []

        def stop_at_gather(*args, **kwargs):
            gather_calls.append((args, kwargs))
            raise StopIteration

        monkeypatch.setattr(kop.pool_adapters, "gather_region", stop_at_gather)
        num_reqs = b["state_indices"].shape[0]
        with pytest.raises(StopIteration):
            _core(
                b,
                distribution=dist,
                num_spec_tokens=K_SPEC,
                slot_read_offsets=jnp.zeros((num_reqs + 2,), jnp.int32),
                ckpt_indices=jnp.zeros((num_reqs, W), jnp.int32),
            )
        assert len(gather_calls) == 1
        assert not kernel.calls

    @pytest.mark.parametrize(
        ("pool_shape", "pool_block_tokens"),
        [
            ((5, 60, PACK * LANES), 60),
            ((5, 60, 1, PACK * LANES), 60),
            ((5, 60, 2, PACK, LANES), 120),
        ],
        ids=["3d", "4d-noncompact", "5d"],
    )
    def test_non_compact_or_non_4d_pool_gathers_and_scatters(
        self, kernel, monkeypatch, pool_shape, pool_block_tokens
    ):
        b, dist = self._decode_batch()
        b = {
            **b,
            "pool": jnp.zeros(pool_shape, jnp.bfloat16),
            "pool_block_tokens": pool_block_tokens,
        }
        gather_calls = []

        def stop_at_gather(*args, **kwargs):
            gather_calls.append((args, kwargs))
            raise StopIteration

        monkeypatch.setattr(kop.pool_adapters, "gather_region", stop_at_gather)
        with pytest.raises(StopIteration):
            _core(b, distribution=dist)
        assert len(gather_calls) == 1
        assert not kernel.calls

    def test_jit_traces_the_direct_path(self, kernel):
        b = _batch(np.random.default_rng(5), [1, 1], pad_rows=0, num_tokens=2)
        dist = jnp.asarray([2, 2, 2], jnp.int32)
        out, _ = jax.jit(lambda: _core(b, distribution=dist))()
        assert out.shape == (2, H, D)

    def test_rejects_unequal_head_widths(self):
        b, dist = self._decode_batch()
        b = {**b, "norm_weight": jnp.ones((2 * D,), jnp.bfloat16)}
        with pytest.raises(NotImplementedError, match="equal key and value head"):
            _core(b, distribution=dist)

    @pytest.mark.parametrize(
        ("raiden_admission", "transfer_tp", "conv_shard_heads", "expect_direct_suffix"),
        [
            (False, 4, None, True),
            (True, 4, 2, False),
            (True, 1, 8, False),
        ],
    )
    def test_build_pooled_op_derives_conv_sharding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        raiden_admission: bool,
        transfer_tp: int,
        conv_shard_heads: int | None,
        expect_direct_suffix: bool,
    ) -> None:
        monkeypatch.setattr(
            kop.tpu_envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", raiden_admission
        )
        monkeypatch.setattr(
            kop.tpu_envs, "TPU_RAIDEN_KIMIK3_ADMISSION", raiden_admission
        )
        monkeypatch.setattr(
            kop.tpu_envs, "TPU_RAIDEN_TRANSFER_PARALLELISM", transfer_tp
        )
        registered: dict[str, object] = {}

        class _FakeOp:
            def register_fake(self, _fake):
                pass

        def fake_jax_op(name, fn, donate_argnums=()):
            del donate_argnums
            registered["name"] = name
            registered["fn"] = fn
            return _FakeOp()

        seen: dict[str, object] = {}

        def fake_core(*args, **kwargs):
            del args
            seen.update(kwargs)
            return "out", "pool"

        monkeypatch.setattr(kop.pallas, "jax_op", fake_jax_op)
        monkeypatch.setattr(kop, "_pooled_kda_core", fake_core)
        vllm_cfg = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(linear_attn_config={"num_heads": 8})
            ),
        )
        kop.build_kimi_pooled_kda_op(
            "model.layers.0.self_attn",
            lower_bound=LOWER_BOUND,
            eps=EPS,
            vllm_config=vllm_cfg,
            num_spec_tokens=0,
        )
        op_name = str(registered["name"])
        assert op_name.endswith("_direct_pool") is expect_direct_suffix
        if conv_shard_heads is not None:
            assert f"_conv_rank_blocks_v1_h{conv_shard_heads}" in op_name
        fn = registered["fn"]
        assert callable(fn)
        fn(*([None] * 13))
        assert seen["conv_shard_heads"] == conv_shard_heads
        assert seen["pool_block_tokens"] == 128


class TestVerifyAndCommit:
    def _verify(self, kernel, query_lens, pad_rows, num_tokens, cache_rows):
        b = _batch(np.random.default_rng(2), query_lens, pad_rows, num_tokens)
        n = len(query_lens)
        wdist = jnp.asarray([n, n, n], jnp.int32)
        caches = (
            jnp.zeros((cache_rows, 3 * H * D), jnp.bfloat16),
            jnp.zeros((cache_rows, H * D), jnp.bfloat16),
            jnp.zeros((cache_rows, H), jnp.bfloat16),
        )
        result = kop.pooled_kda_verify(
            b["mixed_qkv"],
            b["raw_gate"],
            b["beta"],
            b["output_gate"],
            b["pool"],
            b["conv_weight"],
            b["a_log"],
            b["dt_bias"],
            b["norm_weight"],
            b["query_start_loc"],
            b["state_indices"],
            b["seq_lens"],
            wdist,
            *caches,
            lower_bound=LOWER_BOUND,
            eps=EPS,
            pool_block_tokens=b["pool_block_tokens"],
            num_spec_tokens=K_SPEC,
        )
        return b, wdist, result

    def test_verify_uses_state_write_none_and_caches_inputs(self, kernel):
        b, _, (out, pool, cq, cg, cb) = self._verify(
            kernel, [8, 5, 8], pad_rows=2, num_tokens=32, cache_rows=4 * W
        )
        (call,) = kernel.calls
        assert call["batched_state_write"] == gdn_config.StateWrite.NONE
        assert call["num_spec_tokens"] == K_SPEC
        np.testing.assert_array_equal(np.asarray(call["read_offsets"]), 0)
        assert call["ckpt_indices"] is None
        assert call["b"] is b["beta"]
        assert call["conv_weight"].shape == (3 * H * D, 1, KS)
        assert pool is b["pool"]
        assert out.shape == (32, H, D)
        np.testing.assert_array_equal(np.asarray(cq), np.asarray(b["mixed_qkv"]))
        np.testing.assert_array_equal(np.asarray(cg), np.asarray(b["raw_gate"]))
        np.testing.assert_array_equal(np.asarray(cb), np.asarray(b["beta"]))

    def test_verify_output_is_the_gated_norm_of_the_kernel_output(self, kernel):
        b, _, (out, *_rest) = self._verify(
            kernel, [8, 8], pad_rows=0, num_tokens=16, cache_rows=2 * W
        )
        (call,) = kernel.calls
        v = call["qkv"][:, -H * D :].astype(jnp.float32)
        raw = (v + 0.25 * call["a"][:, : H * D].astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        want = kop._gated_output_norm(
            raw.reshape(16, H, D), b["output_gate"], b["norm_weight"], EPS, jnp.bfloat16
        )
        np.testing.assert_array_equal(np.asarray(out), np.asarray(want))

    def test_verify_requires_spec_tokens(self, kernel):
        b = _batch(np.random.default_rng(3), [1], pad_rows=0, num_tokens=1)
        z = jnp.zeros((1, 1), jnp.bfloat16)
        with pytest.raises(ValueError, match="num_spec_tokens"):
            kop.pooled_kda_verify(
                *(
                    b[k]
                    for k in ("mixed_qkv", "raw_gate", "beta", "output_gate", "pool")
                ),
                *(b[k] for k in ("conv_weight", "a_log", "dt_bias", "norm_weight")),
                b["query_start_loc"],
                b["state_indices"],
                b["seq_lens"],
                jnp.zeros((3,), jnp.int32),
                z,
                z,
                z,
                lower_bound=LOWER_BOUND,
                eps=EPS,
                pool_block_tokens=b["pool_block_tokens"],
                num_spec_tokens=0,
            )

    def test_commit_writes_the_last_accepted_position(self, kernel):
        rng = np.random.default_rng(4)
        b = _batch(rng, [8, 8, 8], pad_rows=1, num_tokens=32)
        cache_rows = 3 * W
        caches = (
            _bf16(rng, (cache_rows, 3 * H * D)),
            _bf16(rng, (cache_rows, H * D)),
            _bf16(rng, (cache_rows, H)),
        )
        accepted = jnp.asarray([3, 1, 8, 0], jnp.int32)
        pool = kop.pooled_kda_commit(
            b["pool"],
            *caches,
            b["conv_weight"],
            b["a_log"],
            b["dt_bias"],
            b["query_start_loc"],
            b["state_indices"],
            b["seq_lens"],
            jnp.asarray([3, 3, 3], jnp.int32),
            accepted,
            lower_bound=LOWER_BOUND,
            pool_block_tokens=b["pool_block_tokens"],
            num_spec_tokens=K_SPEC,
        )
        (call,) = kernel.calls
        assert pool is b["pool"]
        assert call["batched_state_write"] == gdn_config.StateWrite.LAST
        assert call["batched_only"]
        assert call["qkv"] is caches[0]
        # The padded fourth request row is clamped to the 3 cached windows.
        assert call["state_indices"].shape == (3,)
        assert call["query_start_loc"].shape == (4,)
        np.testing.assert_array_equal(np.asarray(call["window_lens"]), [3, 1, 8])
        np.testing.assert_array_equal(np.asarray(call["read_offsets"]), 0)

    def test_verify_cache_truncates_extra_tokens_and_preserves_tail(self, kernel):
        b_big, _, (_, _, cq_big, cg_big, cb_big) = self._verify(
            kernel, [8, 8], pad_rows=0, num_tokens=24, cache_rows=2 * W
        )
        np.testing.assert_array_equal(
            np.asarray(cq_big), np.asarray(b_big["mixed_qkv"][: 2 * W])
        )
        np.testing.assert_array_equal(
            np.asarray(cg_big), np.asarray(b_big["raw_gate"][: 2 * W])
        )
        np.testing.assert_array_equal(
            np.asarray(cb_big), np.asarray(b_big["beta"][: 2 * W])
        )

        b_small = _batch(np.random.default_rng(5), [8], pad_rows=0, num_tokens=8)
        tail_val = jnp.asarray(7.0, jnp.bfloat16)
        caches = (
            jnp.full((2 * W, 3 * H * D), tail_val, jnp.bfloat16),
            jnp.full((2 * W, H * D), tail_val, jnp.bfloat16),
            jnp.full((2 * W, H), tail_val, jnp.bfloat16),
        )
        _, _, cq_s, cg_s, cb_s = kop.pooled_kda_verify(
            b_small["mixed_qkv"],
            b_small["raw_gate"],
            b_small["beta"],
            b_small["output_gate"],
            b_small["pool"],
            b_small["conv_weight"],
            b_small["a_log"],
            b_small["dt_bias"],
            b_small["norm_weight"],
            b_small["query_start_loc"],
            b_small["state_indices"],
            b_small["seq_lens"],
            jnp.asarray([1, 1, 1], jnp.int32),
            *caches,
            lower_bound=LOWER_BOUND,
            eps=EPS,
            pool_block_tokens=b_small["pool_block_tokens"],
            num_spec_tokens=K_SPEC,
        )
        np.testing.assert_array_equal(
            np.asarray(cq_s[:8]), np.asarray(b_small["mixed_qkv"])
        )
        np.testing.assert_array_equal(np.asarray(cq_s[8:]), np.asarray(caches[0][8:]))
        np.testing.assert_array_equal(np.asarray(cg_s[8:]), np.asarray(caches[1][8:]))
        np.testing.assert_array_equal(np.asarray(cb_s[8:]), np.asarray(caches[2][8:]))

    def test_split_pool_round_trip_and_non_divisible_block_count(self, kernel):
        b = _batch(np.random.default_rng(6), [8], pad_rows=0, num_tokens=8)
        num_blocks, rows, pack, lanes = b["pool"].shape
        assert rows % 2 == 0
        split_pool = b["pool"].reshape(num_blocks * 2, rows // 2, pack, lanes)
        caches = (
            jnp.zeros((W, 3 * H * D), jnp.bfloat16),
            jnp.zeros((W, H * D), jnp.bfloat16),
            jnp.zeros((W, H), jnp.bfloat16),
        )
        _, new_pool, *_ = kop.pooled_kda_verify(
            b["mixed_qkv"],
            b["raw_gate"],
            b["beta"],
            b["output_gate"],
            split_pool,
            b["conv_weight"],
            b["a_log"],
            b["dt_bias"],
            b["norm_weight"],
            b["query_start_loc"],
            b["state_indices"],
            b["seq_lens"],
            jnp.asarray([1, 1, 1], jnp.int32),
            *caches,
            lower_bound=LOWER_BOUND,
            eps=EPS,
            pool_block_tokens=b["pool_block_tokens"],
            num_spec_tokens=K_SPEC,
        )
        assert new_pool.shape == split_pool.shape
        assert kernel.calls[-1]["states"].shape == b["pool"].shape

        odd_pool = jnp.zeros((num_blocks * 2 + 1, rows // 2, pack, lanes), jnp.bfloat16)
        with pytest.raises(ValueError, match="not divisible by manager block split"):
            kop.pooled_kda_verify(
                b["mixed_qkv"],
                b["raw_gate"],
                b["beta"],
                b["output_gate"],
                odd_pool,
                b["conv_weight"],
                b["a_log"],
                b["dt_bias"],
                b["norm_weight"],
                b["query_start_loc"],
                b["state_indices"],
                b["seq_lens"],
                jnp.asarray([1, 1, 1], jnp.int32),
                *caches,
                lower_bound=LOWER_BOUND,
                eps=EPS,
                pool_block_tokens=b["pool_block_tokens"],
                num_spec_tokens=K_SPEC,
            )

    def test_commit_requires_positive_spec_tokens(self, kernel):
        b = _batch(np.random.default_rng(7), [1], pad_rows=0, num_tokens=1)
        z = jnp.zeros((1, 1), jnp.bfloat16)
        with pytest.raises(ValueError, match="num_spec_tokens"):
            kop.pooled_kda_commit(
                b["pool"],
                z,
                z,
                z,
                b["conv_weight"],
                b["a_log"],
                b["dt_bias"],
                b["query_start_loc"],
                b["state_indices"],
                b["seq_lens"],
                jnp.zeros((3,), jnp.int32),
                jnp.zeros((1,), jnp.int32),
                lower_bound=LOWER_BOUND,
                pool_block_tokens=b["pool_block_tokens"],
                num_spec_tokens=0,
            )


class TestVerifyCommitBuilder:
    def test_requires_spec_tokens(self):
        with pytest.raises(ValueError, match="num_spec_tokens"):
            kop.build_pooled_kda_verify_commit_ops(
                lower_bound=LOWER_BOUND,
                eps=EPS,
                vllm_config=None,
                num_spec_tokens=0,
            )

    def test_requires_the_unified_pool(self, monkeypatch):
        monkeypatch.setattr(kop.tpu_envs, "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", False)
        monkeypatch.setattr(kop.tpu_envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False)
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(architecture="AnyHybridModel")
        )
        assert not kop.supports_deferred_spec_commit(vllm_config)
        with pytest.raises(NotImplementedError, match="unified"):
            kop.build_pooled_kda_verify_commit_ops(
                lower_bound=LOWER_BOUND,
                eps=EPS,
                vllm_config=vllm_config,
                num_spec_tokens=K_SPEC,
            )

    @pytest.mark.parametrize(
        (
            "pp_size",
            "raiden_mgr",
            "raiden_k3",
            "enable_prefix_caching",
            "mamba_cache_mode",
            "kv_connector",
            "expected",
        ),
        [
            (1, False, False, False, "none", None, True),
            (1, False, False, False, "none", "DecodeBenchConnector", True),
            (1, True, False, False, "none", None, True),
            (1, True, True, False, "none", None, False),
            (2, False, False, False, "none", None, False),
            (1, False, False, True, "none", None, False),
            (1, False, False, False, "align", None, False),
            (1, False, False, False, "none", "TPURaidenConnector", False),
        ],
    )
    def test_supports_deferred_spec_commit_admission_gates(
        self,
        monkeypatch,
        pp_size,
        raiden_mgr,
        raiden_k3,
        enable_prefix_caching,
        mamba_cache_mode,
        kv_connector,
        expected,
    ):
        monkeypatch.setattr(
            kop, "unified_kv_layout_enabled_for_architecture", lambda _arch: True
        )
        monkeypatch.setattr(kop.tpu_envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", raiden_mgr)
        monkeypatch.setattr(kop.tpu_envs, "TPU_RAIDEN_KIMIK3_ADMISSION", raiden_k3)
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(architecture="KimiK3ForCausalLM"),
            parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
            cache_config=SimpleNamespace(
                enable_prefix_caching=enable_prefix_caching,
                mamba_cache_mode=mamba_cache_mode,
            ),
            kv_transfer_config=(
                None
                if kv_connector is None
                else SimpleNamespace(kv_connector=kv_connector)
            ),
        )
        assert kop.supports_deferred_spec_commit(vllm_config) is expected

    def test_verify_op_donates_pool_and_caches_with_16_operands(self, monkeypatch):
        import torch

        recorded = []

        def fake_jax_op(name, fn, **kwargs):
            def op(*args):
                if "verify" in name:
                    out = torch.full((args[0].size(0), H, D), 3.0, dtype=args[0].dtype)
                    return (
                        out,
                        args[4] + 1,
                        args[13] + 2,
                        args[14] + 3,
                        args[15] + 4,
                    )
                return args[0] + 5

            op.name = name
            op.fn = fn
            op.kwargs = kwargs
            op.fakes = []
            op.register_fake = op.fakes.append
            recorded.append(op)
            return op

        monkeypatch.setattr(kop, "_POOLED_KDA_VERIFY_COMMIT_OPS", {})
        monkeypatch.setattr(kop.pallas, "jax_op", fake_jax_op)
        monkeypatch.setattr(kop, "supports_deferred_spec_commit", lambda _cfg: True)
        vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=340))
        verify_impl, commit_impl = kop.build_pooled_kda_verify_commit_ops(
            lower_bound=LOWER_BOUND,
            eps=EPS,
            vllm_config=vllm_config,
            num_spec_tokens=K_SPEC,
        )
        kop.build_pooled_kda_verify_commit_ops(
            lower_bound=LOWER_BOUND,
            eps=EPS,
            vllm_config=vllm_config,
            num_spec_tokens=K_SPEC,
        )
        verify_op, commit_op = recorded
        assert "layers" not in verify_op.name
        assert "layers" not in commit_op.name
        assert len(inspect.signature(verify_op.fn).parameters) == 16
        assert verify_op.kwargs["donate_argnums"] == (4, 13, 14, 15)
        assert commit_op.kwargs["donate_argnums"] == (0,)
        (fake_verify,) = verify_op.fakes
        (fake_commit,) = commit_op.fakes
        pool = torch.zeros((2, 4), dtype=torch.bfloat16)
        cq = torch.zeros((8, 3 * H * D), dtype=torch.bfloat16)
        cg = torch.zeros((8, H * D), dtype=torch.bfloat16)
        cb = torch.zeros((8, H), dtype=torch.bfloat16)
        out, *_ = fake_verify(
            torch.empty((8, 3 * H * D), dtype=torch.bfloat16),
            None,
            None,
            None,
            pool,
            None,
            torch.empty((H,)),
            None,
            torch.empty((D,)),
            None,
            None,
            None,
            None,
            cq,
            cg,
            cb,
        )
        assert out.shape == (8, H, D)
        assert fake_commit(pool).shape == pool.shape

        v_out = verify_impl(
            torch.zeros((8, 3 * H * D), dtype=torch.bfloat16),
            None,
            None,
            None,
            pool,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            cq,
            cg,
            cb,
        )
        assert torch.all(v_out == 3.0)
        assert torch.all(pool == 1.0)
        assert torch.all(cq == 2.0)
        assert torch.all(cg == 3.0)
        assert torch.all(cb == 4.0)
        commit_impl(pool, cq, cg, cb, None, None, None, None, None, None, None, None)
        assert torch.all(pool == 6.0)

        # Distinct configs must register distinct custom-op names (no collision).
        other_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=340))
        kop.build_pooled_kda_verify_commit_ops(
            lower_bound=None,
            eps=EPS,
            vllm_config=other_config,
            num_spec_tokens=K_SPEC,
        )
        assert len(recorded) == 4
        assert recorded[2].name != verify_op.name
        assert recorded[3].name != commit_op.name

    def test_rejects_beta_scale_and_unequal_head_widths(self, monkeypatch):
        monkeypatch.setattr(kop, "supports_deferred_spec_commit", lambda _cfg: True)
        vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=340))
        with pytest.raises(NotImplementedError, match="beta_scale"):
            kop.build_pooled_kda_verify_commit_ops(
                lower_bound=LOWER_BOUND,
                eps=EPS,
                vllm_config=vllm_config,
                num_spec_tokens=K_SPEC,
                beta_scale=0.5,
            )
        pool = jnp.zeros((2, 34, PACK, LANES), jnp.bfloat16)
        with pytest.raises(NotImplementedError, match="equal key and value head"):
            kop.pooled_kda_verify(
                jnp.zeros((8, H * (2 * D + 2 * D)), jnp.bfloat16),
                jnp.zeros((8, H * D), jnp.bfloat16),
                jnp.zeros((8, H), jnp.bfloat16),
                jnp.zeros((8, H * 2 * D), jnp.bfloat16),
                pool,
                jnp.zeros((KS, 1, H * 4 * D), jnp.float32),
                jnp.zeros((H,), jnp.float32),
                jnp.zeros((H * D,), jnp.float32),
                jnp.ones((2 * D,), jnp.float32),
                jnp.array([0, 4, 8], jnp.int32),
                jnp.array([0, 1], jnp.int32),
                jnp.array([4, 4], jnp.int32),
                jnp.array([2, 2, 2], jnp.int32),
                jnp.zeros((8, H * 4 * D), jnp.bfloat16),
                jnp.zeros((8, H * D), jnp.bfloat16),
                jnp.zeros((8, H), jnp.bfloat16),
                lower_bound=LOWER_BOUND,
                eps=EPS,
                pool_block_tokens=340,
                num_spec_tokens=K_SPEC,
            )
        with pytest.raises(NotImplementedError, match="equal key and value head"):
            kop.pooled_kda_commit(
                pool,
                jnp.zeros((8, H * 4 * D), jnp.bfloat16),
                jnp.zeros((8, H * D), jnp.bfloat16),
                jnp.zeros((8, H), jnp.bfloat16),
                jnp.zeros((KS, 1, H * 4 * D), jnp.float32),
                jnp.zeros((H,), jnp.float32),
                jnp.zeros((H * D,), jnp.float32),
                jnp.array([0, 4, 8], jnp.int32),
                jnp.array([0, 1], jnp.int32),
                jnp.array([4, 4], jnp.int32),
                jnp.array([2, 2, 2], jnp.int32),
                jnp.array([2, 2], jnp.int32),
                lower_bound=LOWER_BOUND,
                pool_block_tokens=340,
                num_spec_tokens=K_SPEC,
            )
