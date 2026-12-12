# SPDX-License-Identifier: Apache-2.0
"""TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK: the flag that lets the fused live window
prep serve one-chunk calls of fewer than 128 tokens. CPU-only checks of its
registration and of the gate: with the flag off, the gate equals the one before
the short-chunk path existed on every shape, so those calls keep the unfused
prep."""

import itertools
import os
from unittest import mock

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel
from vllm_torchtpu.layers.core import attention_interface

FLAG = "TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK"
# The served decode geometry: top-k 2048, 16 tokens per grid step, 512-slot windows.
TOPK, BATCH, CAP = 2048, 16, 512


def _gate_before(num_tokens, topk, chunk_size, kernel_batch_size, topk_cap):
    """The gate as it was before the short-chunk path."""
    return (
        sparse_kernel.live_group_supported(chunk_size, kernel_batch_size, topk_cap)
        and num_tokens % chunk_size == 0
        and chunk_size % 128 == 0
        and topk % topk_cap == 0
        and topk % 128 == 0
    )


SHAPES = [
    (t, c)
    for t, c in itertools.product(
        (16, 32, 48, 64, 80, 96, 112, 128, 192, 256, 512, 1024, 2048),
        # 192: a one-chunk call of 128 tokens or more that is not whole rows.
        (16, 32, 48, 64, 80, 96, 112, 128, 192, 256, 512),
    )
    if c <= t
]


def test_flag_registered_off_by_default():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(FLAG, None)
        assert envs.TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK is False
    with mock.patch.dict(os.environ, {FLAG: "1"}):
        assert envs.TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK is True


def test_flag_is_in_the_compile_key():
    # Arms that differ only in this flag must not share compiled artifacts.
    assert FLAG not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert FLAG in tpu_compiler._tpu_compile_env_factors()


@pytest.mark.parametrize("num_tokens,chunk_size", SHAPES)
def test_flag_off_gate_equals_the_gate_before(num_tokens, chunk_size):
    assert sparse_kernel.mixed_fused_prep_supported(
        num_tokens, TOPK, chunk_size, BATCH, CAP
    ) == _gate_before(num_tokens, TOPK, chunk_size, BATCH, CAP)
    assert sparse_kernel.mixed_fused_prep_supported(
        num_tokens, TOPK, chunk_size, BATCH, CAP, short_chunk=False
    ) == _gate_before(num_tokens, TOPK, chunk_size, BATCH, CAP)


@pytest.mark.parametrize("num_tokens,chunk_size", SHAPES)
def test_flag_on_adds_only_one_short_chunk_calls(num_tokens, chunk_size):
    on = sparse_kernel.mixed_fused_prep_supported(
        num_tokens, TOPK, chunk_size, BATCH, CAP, short_chunk=True
    )
    before = _gate_before(num_tokens, TOPK, chunk_size, BATCH, CAP)
    one_short_chunk = (
        num_tokens == chunk_size < 128
        and sparse_kernel.live_group_supported(chunk_size, BATCH, CAP)
    )
    assert on == (before or one_short_chunk)


def test_served_short_buckets_need_the_flag():
    # The 48 / 64 / 80 / 96-token decode buckets: one chunk, live-group layout.
    for t in (48, 64, 80, 96):
        assert sparse_kernel.live_group_supported(t, BATCH, CAP), t
        assert not sparse_kernel.mixed_fused_prep_supported(t, TOPK, t, BATCH, CAP)
        assert sparse_kernel.mixed_fused_prep_supported(
            t, TOPK, t, BATCH, CAP, short_chunk=True
        )


BUCKETS = (4, 8, 16, 32, 48, 64, 80, 96, 128, 256)


def _applies(flag):
    with mock.patch.dict(os.environ, {FLAG: flag}):
        return {
            n: attention_interface.fused_prep_short_chunk_applies(n) for n in BUCKETS
        }


def test_call_site_takes_only_the_table_token_counts():
    assert attention_interface.FUSED_PREP_SHORT_CHUNK_TOKENS == (48, 64, 96)
    got = _applies("1")
    assert got == {n: n in (48, 64, 96) for n in BUCKETS}
    assert got[80] is False


def test_call_site_does_nothing_with_the_flag_off():
    assert _applies("0") == {n: False for n in BUCKETS}
