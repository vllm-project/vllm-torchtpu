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

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.flash_attention import kernel, tuned_params
from vllm_torchtpu.kernels.flash_attention.kernel import (
    BlockSizes,
    SegmentIds,
    flash_attention,
)
from vllm_torchtpu.kernels.flash_attention.tuned_params import (
    TunableParams,
    get_tuned_params,
    make_tuning_key,
    tuned_params_mapping,
)

_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _qkv(num_heads: int, seq_len: int, head_dim: int, batch_size: int = 1):
    qkv = jax.ShapeDtypeStruct((batch_size, num_heads, seq_len, head_dim), jnp.bfloat16)
    segment = jax.ShapeDtypeStruct((batch_size, seq_len), jnp.int32)
    return qkv, SegmentIds(q=segment, kv=segment)


def _tuning_params(
    num_heads: int,
    seq_len: int,
    head_dim: int,
    *,
    has_segment_ids: bool = True,
    batch_size: int = 1,
) -> TunableParams | None:
    qkv, _ = _qkv(num_heads, seq_len, head_dim, batch_size)
    key = make_tuning_key(
        qkv,
        qkv,
        qkv,
        causal=False,
        has_segment_ids=has_segment_ids,
        has_attention_bias=False,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        device_kind="TPU7x",
    )
    return get_tuned_params(key)


# The batched vision entries: (seq_len, batch_size) -> block sizes.
_BATCHED_VISION = {
    (2560, 1): TunableParams(2560, 2560, 512, 1),
    (2560, 2): TunableParams(640, 2560, 512, 2),
    (2560, 3): TunableParams(2560, 2560, 512, 1),
    (2560, 4): TunableParams(640, 2560, 512, 4),
    (2560, 6): TunableParams(1280, 2560, 512, 2),
    (2560, 8): TunableParams(1280, 2560, 512, 2),
    (1280, 1): TunableParams(1280, 1280, 256, 1),
    (1280, 2): TunableParams(1280, 1280, 256, 2),
    (1280, 4): TunableParams(1280, 1280, 256, 4),
    (1280, 8): TunableParams(1280, 1280, 256, 8),
    (640, 1): TunableParams(640, 640, 128, 1),
    (640, 2): TunableParams(640, 640, 128, 2),
    (640, 4): TunableParams(640, 640, 128, 4),
    (640, 8): TunableParams(640, 640, 128, 8),
}


def test_tuned_entries_use_valid_blocks() -> None:
    for key, params in tuned_params_mapping.items():
        assert params.block_q <= key.q_seq_len
        assert key.kv_seq_len % params.block_k_major == 0
        assert params.block_k_major % params.block_k == 0
        assert key.batch_size % params.block_b == 0


def test_tuning_table_has_requested_vision_grids() -> None:
    kimi_seq_lens = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 67328)
    qwen_seq_lens = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
    expected = (
        {(12, 128, seq_len, 1) for seq_len in kimi_seq_lens}
        | {(16, 80, seq_len, 1) for seq_len in qwen_seq_lens}
        | {(16, 72, seq_len, batch) for seq_len, batch in _BATCHED_VISION}
    )
    actual = {
        (key.num_heads, key.head_dim, key.q_seq_len, key.batch_size)
        for key in tuned_params_mapping
    }

    assert actual == expected


@pytest.mark.parametrize(
    ("num_heads", "seq_len", "head_dim", "expected"),
    (
        (12, 256, 128, TunableParams(256, 256, 256, 1)),
        (12, 4096, 128, TunableParams(1024, 4096, 512, 1)),
        (12, 16384, 128, TunableParams(1024, 8192, 512, 1)),
        (12, 65536, 128, TunableParams(512, 16384, 512, 1)),
        (12, 67328, 128, TunableParams(8192, 256, 256, 1)),
        (16, 256, 80, TunableParams(256, 256, 256, 1)),
        (16, 4096, 80, TunableParams(1024, 4096, 512, 1)),
        (16, 16384, 80, TunableParams(512, 16384, 512, 1)),
        (16, 65536, 80, TunableParams(512, 16384, 512, 1)),
    ),
)
def test_representative_vision_tuning(
    num_heads: int, seq_len: int, head_dim: int, expected: TunableParams
) -> None:
    assert _tuning_params(num_heads, seq_len, head_dim) == expected


@pytest.mark.parametrize(("seq_len", "batch_size"), sorted(_BATCHED_VISION))
def test_batched_vision_tuning(seq_len: int, batch_size: int) -> None:
    assert (
        _tuning_params(16, seq_len, 72, batch_size=batch_size)
        == _BATCHED_VISION[seq_len, batch_size]
    )


def test_batched_vision_tuning_needs_exact_batch() -> None:
    # The batch size is part of the key: untuned batch sizes use the fallback.
    assert _tuning_params(16, 2560, 72, batch_size=5) is None
    assert _tuning_params(16, 2560, 72, batch_size=7) is None
    assert _tuning_params(16, 1280, 72, batch_size=6) is None


def test_tuning_lookup_requires_exact_setup() -> None:
    assert _tuning_params(12, 65536, 128, has_segment_ids=False) is None
    assert _tuning_params(12, 44032, 128) is None
    assert _tuning_params(12, 67200, 128) is None


def _selected_block_sizes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    seq_len: int,
    explicit: BlockSizes | None = None,
    vmem_limit_bytes: int | None = _VMEM_LIMIT_BYTES,
) -> BlockSizes:
    qkv, segment_ids = _qkv(1, seq_len, 128)
    selected = []

    def capture(*args, **_kwargs):
        selected.append(args[8])
        return args[0]

    monkeypatch.setattr(tuned_params, "current_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(
        kernel.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_lanes=128, num_sublanes=8, vmem_capacity_bytes=_VMEM_LIMIT_BYTES
        ),
    )
    monkeypatch.setattr(kernel, "_flash_attention", capture)
    kernel.flash_attention.__wrapped__(
        qkv,
        qkv,
        qkv,
        segment_ids=segment_ids,
        block_sizes=explicit,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    return selected[0]


def test_fitting_unknown_shape_uses_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _selected_block_sizes(monkeypatch, seq_len=21760) == BlockSizes(
        128, 21760, 21760, 1
    )


def test_unspecified_vmem_limit_uses_device_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _selected_block_sizes(
        monkeypatch, seq_len=21760, vmem_limit_bytes=None
    ) == BlockSizes(128, 21760, 21760, 1)


def test_oversized_unknown_shape_uses_safe_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _selected_block_sizes(monkeypatch, seq_len=44032) == BlockSizes.get_default(
        1, 1, 44032, 44032, 128
    )


def test_explicit_block_sizes_take_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = BlockSizes(256, 512, 256, 1)

    assert (
        _selected_block_sizes(monkeypatch, seq_len=21760, explicit=explicit) == explicit
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("num_heads", "seq_len", "head_dim", "batch_size", "has_tuning"),
    (
        (12, 21760, 128, 1, False),
        (12, 44032, 128, 1, False),
        (12, 65536, 128, 1, True),
        (12, 67200, 128, 1, False),
        (12, 67328, 128, 1, True),
        (16, 32768, 80, 1, True),
        (16, 65536, 80, 1, True),
        *((16, seq, 72, batch, True) for seq, batch in sorted(_BATCHED_VISION)),
    ),
)
def test_profile_compiles(
    num_heads: int, seq_len: int, head_dim: int, batch_size: int, has_tuning: bool
) -> None:
    devices = jax.local_devices()
    if not devices or devices[0].platform != "tpu":
        pytest.skip("requires a TPU compiler")
    if devices[0].device_kind != "TPU7x":
        pytest.skip("tuned for TPU7x")

    qkv, segment_ids = _qkv(num_heads, seq_len, head_dim, batch_size)
    tuned = _tuning_params(num_heads, seq_len, head_dim, batch_size=batch_size)
    assert (tuned is not None) is has_tuning

    try:
        flash_attention.lower(
            qkv,
            qkv,
            qkv,
            segment_ids=segment_ids,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ).compile()
    finally:
        flash_attention.clear_cache()


def _softmax_attention(q, k, v, segment, scale):
    """fp32 softmax attention for one row; ``segment=None`` attends to all."""
    highest = jax.lax.Precision.HIGHEST
    q, k, v = (x.astype(jnp.float32) for x in (q, k, v))
    logits = jnp.einsum("hqd,hkd->hqk", q, k, precision=highest) * scale
    if segment is not None:
        same = segment[None, :, None] == segment[None, None, :]
        logits = jnp.where(same, logits, -jnp.inf)
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("hqk,hkd->hqd", probs, v, precision=highest)


@pytest.mark.tpu_test
@pytest.mark.parametrize(("seq", "batch"), sorted(_BATCHED_VISION))
def test_batched_vision_entry_matches_reference(seq: int, batch: int) -> None:
    """Each batched vision entry against plain softmax attention.

    Each row has its own number of real tokens and its own segment ID, so a
    tile that mixed two rows' Q/K/V, scratch or segment IDs would not match.
    """
    devices = jax.local_devices()
    if not devices or devices[0].platform != "tpu":
        pytest.skip("requires a TPU")
    if devices[0].device_kind != "TPU7x":
        pytest.skip("tuned for TPU7x")

    heads, dim = 16, 72
    assert (
        _tuning_params(heads, seq, dim, batch_size=batch) == _BATCHED_VISION[seq, batch]
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    q, k, v = (
        jax.random.normal(key, (batch, heads, seq, dim), jnp.bfloat16) for key in keys
    )
    # Row b: real tokens in segment b + 1, padding in segment 0.
    step = seq // (2 * batch)
    num_real = jnp.array([seq - 40 - step * b for b in range(batch)])
    real = jnp.arange(seq)[None, :] < num_real[:, None]
    segment = jnp.where(real, jnp.arange(1, batch + 1)[:, None], 0).astype(jnp.int32)
    scale = dim**-0.5

    try:
        out = flash_attention(
            q,
            k,
            v,
            segment_ids=SegmentIds(q=segment, kv=segment),
            sm_scale=scale,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ).astype(jnp.float32)
    finally:
        flash_attention.clear_cache()

    def rel_err(got, want):
        mask = real[:, None, :, None]
        diff = jnp.sum(jnp.where(mask, jnp.abs(got - want), 0.0))
        return float(diff / jnp.sum(jnp.where(mask, jnp.abs(want), 0.0)))

    want = jnp.stack(
        [_softmax_attention(q[b], k[b], v[b], segment[b], scale) for b in range(batch)]
    )
    assert rel_err(out, want) < 1e-2
    # Must-fail control: attending to the padding is caught by this check.
    unmasked = jnp.stack(
        [_softmax_attention(q[b], k[b], v[b], None, scale) for b in range(batch)]
    )
    assert rel_err(unmasked, want) > 1e-2
