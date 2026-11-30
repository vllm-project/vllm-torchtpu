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
        (16, 32, 48, 64, 80, 96, 112, 128, 256, 512),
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


SIZES_FLAG = "TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK_SIZES"
BUCKETS = (4, 8, 16, 32, 48, 64, 80, 96, 128, 256)


def _applies(env):
    from vllm_torchtpu.layers.core import attention_interface

    with mock.patch.dict(os.environ, env):
        for name in (FLAG, SIZES_FLAG):
            if name not in env:
                os.environ.pop(name, None)
        return {
            n: attention_interface.fused_prep_short_chunk_applies(n) for n in BUCKETS
        }


def test_sizes_flag_registered_empty_by_default_and_in_the_compile_key():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(SIZES_FLAG, None)
        assert envs.TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK_SIZES == []
    with mock.patch.dict(os.environ, {SIZES_FLAG: "96, 48,64"}):
        assert envs.TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK_SIZES == [48, 64, 96]
    assert SIZES_FLAG not in tpu_compiler._TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize("flag", ["0", "1"])
def test_sizes_unset_keeps_the_flag_alone_at_every_bucket(flag):
    # Today's behaviour: the call site passes the flag itself.
    assert _applies({FLAG: flag}) == {n: flag == "1" for n in BUCKETS}


def test_sizes_list_excludes_the_unlisted_buckets():
    got = _applies({FLAG: "1", SIZES_FLAG: "48,64,96"})
    assert got == {n: n in (48, 64, 96) for n in BUCKETS}
    assert got[80] is False


def test_sizes_list_does_nothing_with_the_flag_off():
    assert _applies({FLAG: "0", SIZES_FLAG: "48,64,96"}) == {n: False for n in BUCKETS}


@pytest.mark.parametrize("bad", ["48,x", "0", "-16"])
def test_bad_sizes_value_raises(bad):
    with mock.patch.dict(os.environ, {SIZES_FLAG: bad}), pytest.raises(ValueError):
        envs.TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK_SIZES  # noqa: B018
