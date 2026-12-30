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
"""Batched RPA tile rules on TPU7x.

By default every layer gets the tiles the block-size heuristic chose before the
tuned tile rules: the expected values for the models other than Qwen3.5 are
main's choices. On TPU7x, engine traces of the tile calls show the same values
for Qwen2.5-1.5B and Qwen3-0.6B, and the compiled kernel names show them for
Gemma-4-31B. With ``tuned_tiles`` the Qwen3.5 PD shapes get the tiles their
deployments run.
"""

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import pytest
from jax._src import test_util as jtu

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    on_chip,
    rpa_kernels,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_HEAD = configs.KVLayout.HEAD_ALONG_SUBLANE
_SEQ = configs.KVLayout.SEQ_ALONG_LANE
# The device kinds `on_chip` takes, by pltpu.ChipVersion name.
_DEVICE_KIND = {
    "TPU_7X": "TPU7x",
    "TPU_8I": "TPU8i",
    "TPU_V5E": "TPU v5e",
    "TPU_V5P": "TPU v5p",
}


@pytest.fixture(autouse=True)
def tpu7x(request):
    if request.node.get_closest_marker("tpu_test"):
        # On the TPU itself, not a stand-in chip.
        yield
        return
    with on_chip("TPU7x"):
        yield


def _tiles(
    num_q_heads,
    num_kv_heads,
    head_dim,
    *,
    kv,
    layout,
    num_seqs,
    pages_per_seq,
    tokens,
    decode_query_size,
    sliding_window=None,
    serve_extra=None,
    q="bf16",
    **tile_options,
):
    model = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        mask_value=-1e30,
        sliding_window=sliding_window,
    )
    fp8 = kv in ("fp8", "fp8_e5m2")
    fp8_q = q == "fp8"
    # A packed fp4 KV cache is stored as uint8, two fp4 values per byte.
    dtype_kv = {
        "bf16": jnp.bfloat16,
        "fp8": jnp.float8_e4m3fn,
        "fp8_e5m2": jnp.float8_e5m2,
        "fp4": jnp.uint8,
    }[kv]
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=128,
        total_q_tokens=tokens,
        num_page_indices=num_seqs * pages_per_seq,
        dtype_q=jnp.float8_e4m3fn if fp8_q else jnp.bfloat16,
        scale_q=1.0 if fp8_q else None,
        dtype_kv=dtype_kv,
        dtype_out=jnp.bfloat16,
        scale_k=1.0 if fp8 else None,
        scale_v=1.0 if fp8 else None,
        kv_layout=layout,
        **(serve_extra or {}),
    )
    decode, prefill = wrapper.calculate_block_sizes(
        model,
        serve,
        # The wrapper's default VMEM limit: the chip's capacity.
        pltpu.get_tpu_info().vmem_capacity_bytes,
        decode_query_size=decode_query_size,
        tile_options=configs.TileOptions(**tile_options),
    )
    return (
        (decode.bq_sz, decode.bq_c_sz, decode.bkv_sz, decode.batch_size),
        (prefill.bq_sz, prefill.bq_c_sz, prefill.bkv_sz, prefill.batch_size),
    )


def _qwen2_5_1_5b(kv, tokens):
    # 12 q heads, 2 KV heads, head_dim 128; 8 sequences of 16 pages.
    return dict(
        args=(12, 2, 128),
        kv=kv,
        layout=_HEAD,
        num_seqs=8,
        pages_per_seq=16,
        tokens=tokens,
        decode_query_size=1,
    )


def _qwen3_0_6b(kv, tokens):
    return dict(_qwen2_5_1_5b(kv, tokens), args=(16, 8, 128))


def _gemma4_31b_tp8(layer, tokens):
    # One TP8 device: 4 q heads; sliding layers have 2 KV heads of 256 and a
    # 1024-token window, global layers 1 (replicated) KV head of 512. fp8 KV,
    # head-major (HND) cache, MTP K=3, max_model_len 2048.
    sliding = layer == "sliding"
    return dict(
        args=(4, 2, 256) if sliding else (4, 1, 512),
        sliding_window=1024 if sliding else None,
        kv="fp8",
        layout=_SEQ,
        num_seqs=8,
        pages_per_seq=16,
        tokens=tokens,
        decode_query_size=4,
    )


# (layer, expected decode tiles, expected prefill tiles), as (bq, bq_c, bkv,
# batch).
_OTHER_MODELS = [
    *(
        pytest.param(
            _qwen2_5_1_5b("bf16", t),
            (1, 1, 1280, 8),
            (512, 32, 512, 2),
            id=f"qwen2.5-1.5b-bf16-{t}tok",
        )
        for t in (16, 64, 256)
    ),
    *(
        pytest.param(
            _qwen2_5_1_5b("fp8", t),
            (1, 1, 2048, 8),
            (512, 32, 512, 2),
            id=f"qwen2.5-1.5b-fp8-{t}tok",
        )
        for t in (16, 64, 256)
    ),
    *(
        pytest.param(
            _qwen3_0_6b("bf16", t),
            (1, 1, 256, 8),
            (256, 64, 256, 2),
            id=f"qwen3-0.6b-bf16-{t}tok",
        )
        for t in (16, 256)
    ),
    *(
        pytest.param(
            _qwen3_0_6b("fp8", t),
            (1, 1, 512, 8),
            (512, 32, 512, 2),
            id=f"qwen3-0.6b-fp8-{t}tok",
        )
        for t in (16, 256)
    ),
    *(
        pytest.param(
            _gemma4_31b_tp8("sliding", t),
            # Main caps the TPU7x decode KV block of a 1024-token window at
            # half the window. The Gemma-4 kernel names that the module
            # docstring cites predate the cap.
            (4, 4, 512, 8),
            (1024, 64, 1024, 2),
            id=f"gemma4-31b-tp8-sliding-{t}tok",
        )
        for t in (16, 512)
    ),
    *(
        pytest.param(
            _gemma4_31b_tp8("global", t),
            (4, 4, 1536, 8),
            (512, 64, 512, 2),
            id=f"gemma4-31b-tp8-global-{t}tok",
        )
        for t in (16, 512)
    ),
]


@pytest.mark.parametrize("layer, decode, prefill", _OTHER_MODELS)
def test_other_models_keep_their_tiles(layer, decode, prefill):
    layer = dict(layer)
    args = layer.pop("args")
    assert _tiles(*args, **layer) == (decode, prefill)


@pytest.mark.parametrize(
    "chip, layer, decode, prefill",
    [
        # fp8 queries: the fp8/bf16 throughput ratio of TPU7x (1.99) floors to 1.
        pytest.param(
            "TPU_7X",
            dict(_qwen3_0_6b("fp8", 256), q="fp8"),
            (1, 1, 512, 8),
            (256, 64, 256, 2),
            id="tpu7x-fp8-queries",
        ),
        # fp8 KV with bf16 queries on a chip whose ratio floors above 1 (8).
        pytest.param(
            "TPU_8I",
            _qwen2_5_1_5b("fp8", 1024),
            (1, 1, 2048, 8),
            (1280, 8, 1280, 2),
            id="tpu8i-fp8-kv",
        ),
    ],
)
def test_other_chips_keep_their_tiles(chip, layer, decode, prefill):
    layer = dict(layer)
    args = layer.pop("args")
    with on_chip(_DEVICE_KIND[chip]):
        assert _tiles(*args, **layer) == (decode, prefill)


def _qwen3_5(shape, **serve):
    # Qwen3.5-397B-A17B: 32 q heads, 2 KV heads, head_dim 256; fp8 KV in the
    # head-major cache with 128-token kernel pages; max_model_len 262144.
    layer = dict(
        kv="fp8",
        layout=_SEQ,
        pages_per_seq=262144 // 128,
        tuned_tiles=True,
    )
    if shape == "tp1-prefill":
        # A PP=8 x TP1 prefill stage (MTP K=1).
        layer.update(args=(32, 2, 256), num_seqs=32, decode_query_size=2)
    elif shape == "tp8-decode":
        # One TP8 decode device (MTP K=3).
        layer.update(args=(4, 1, 256), num_seqs=16, tokens=64, decode_query_size=4)
    elif shape == "tp8-dcp4-cache-only":
        # DCP4: the cached-token pass attends with the queries of 4 devices.
        layer.update(
            args=(16, 1, 256),
            num_seqs=16,
            tokens=64,
            decode_query_size=4,
            serve_extra=dict(
                cp_group_size=4,
                return_lse=True,
                attention_scope=configs.AttentionScope.CACHE_ONLY,
            ),
        )
    elif shape == "tp8-dcp4-new-tokens":
        layer.update(
            args=(4, 1, 256),
            num_seqs=16,
            tokens=64,
            decode_query_size=4,
            serve_extra=dict(
                cp_group_size=4,
                return_lse=True,
                attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY,
            ),
        )
    elif shape == "dp4tp2-decode":
        # One DP4 x TP2 decode device: the tuned decode lanes give it 4.
        layer.update(
            args=(16, 1, 256),
            num_seqs=32,
            tokens=128,
            decode_query_size=4,
        )
    layer.update(serve)
    return layer


_QWEN3_5 = [
    *(
        pytest.param(
            _qwen3_5("tp1-prefill", tokens=t),
            (2, 2, 1792, 8),
            # The tuned prefill table's entry.
            (256, 16, 1024, 1),
            id=f"tp1-prefill-{t}tok",
        )
        for t in (256, 2048, 8192)
    ),
    pytest.param(
        _qwen3_5("tp8-decode"), (4, 4, 4096, 8), (256, 128, 1024, 2), id="tp8-decode"
    ),
    # A DCP pass keeps the default decode tiles.
    pytest.param(
        _qwen3_5("tp8-dcp4-cache-only"),
        (4, 2, 3072, 8),
        (256, 64, 256, 2),
        id="tp8-dcp4-cache-only",
    ),
    pytest.param(
        _qwen3_5("tp8-dcp4-new-tokens"),
        (4, 4, 3328, 8),
        (256, 64, 1024, 2),
        id="tp8-dcp4-new-tokens",
    ),
    pytest.param(
        _qwen3_5("dp4tp2-decode"),
        (4, 4, 4096, 4),
        (256, 128, 256, 2),
        id="dp4tp2-decode",
    ),
]


@pytest.mark.parametrize("layer, decode, prefill", _QWEN3_5)
def test_tuned_tiles_at_the_qwen3_5_shapes(layer, decode, prefill):
    layer = dict(layer)
    args = layer.pop("args")
    assert _tiles(*args, **layer) == (decode, prefill)


def _qwen3_5_call(layer):
    """The jitted wrapper's call at a _QWEN3_5 layer, and its abstract
    arguments: bf16 queries, the fp8 cache of every slot's pages, new K/V in
    the cache's dtype, k and v scales of 1, and a DCP pass's options on rank
    0. The attention layer quantizes the new K/V to the cache's dtype before
    it calls the kernel (quantize_kv), and the kernel copies them as they are
    into its KV buffer, which has the cache's dtype."""
    layer = dict(layer)
    q_heads, kv_heads, head_dim = layer.pop("args")
    seqs, pages_per_seq, tokens = (
        layer["num_seqs"],
        layer["pages_per_seq"],
        layer["tokens"],
    )
    kwargs = dict(layer.get("serve_extra") or {})
    if "cp_group_size" in kwargs:
        kwargs["cp_rank"] = jnp.zeros((1,), jnp.int32)
    options = {k: layer[k] for k in ("tuned_tiles", "decode_batch_size") if k in layer}

    def call(*args):
        return wrapper.ragged_paged_attention(
            *args,
            sm_scale=head_dim**-0.5,
            k_scale=1.0,
            v_scale=1.0,
            kv_layout=layer["layout"],
            decode_query_size=layer["decode_query_size"],
            tile_options=configs.TileOptions(**options),
            **kwargs,
        )

    kv_dtype = jnp.float8_e4m3fn
    cache = wrapper.get_kv_cache_shape(
        seqs * pages_per_seq,
        128,
        kv_heads,
        head_dim,
        kv_dtype,
        kv_layout=layer["layout"],
    )
    spec = jax.ShapeDtypeStruct
    args = (
        spec((tokens, q_heads, head_dim), jnp.bfloat16),
        spec((tokens, kv_heads, head_dim), kv_dtype),
        spec((tokens, kv_heads, head_dim), kv_dtype),
        spec(cache, kv_dtype),
        spec((seqs,), jnp.int32),
        spec((seqs * pages_per_seq,), jnp.int32),
        spec((seqs + 1,), jnp.int32),
        spec((3,), jnp.int32),
    )
    return call, args


def _check_traced_tiles(call, args, decode, prefill):
    """The RPA kernels the call traces carry the decode and prefill tiles
    (their names hold the batch, bq and bkv; each kernel's metadata its
    bq_c)."""
    kernels = rpa_kernels(call, *args)
    for symbol, (bq, bq_c, bkv, batch) in (
        (configs.RpaCase.DECODE.symbol, decode),
        (configs.RpaCase.MIXED.symbol, prefill),
    ):
        mine = [e for e in kernels if e.params["name"].startswith(f"RPA{symbol}-")]
        assert len(mine) == 1, [e.params["name"] for e in kernels]
        (eqn,) = mine
        assert f"-b{batch}-q{bq}-k{bkv}" in eqn.params["name"], eqn.params["name"]
        assert dict(eqn.params["metadata"])["block.bq_c_sz"] == bq_c, symbol


@pytest.mark.parametrize("layer, decode, prefill", _QWEN3_5)
def test_the_wrapper_traces_the_tuned_tiles_at_the_qwen3_5_shapes(
    layer, decode, prefill
):
    """The jitted wrapper's own call at each Qwen3.5 shape traces its DECODE
    and MIXED kernels with the tiles above: the call that
    test_the_tuned_tiles_at_the_qwen3_5_shapes_compile compiles on TPU7x."""
    _check_traced_tiles(*_qwen3_5_call(layer), decode, prefill)


@pytest.mark.parametrize("layer, decode, prefill", _QWEN3_5)
def test_the_tuned_tiles_at_the_qwen3_5_shapes_lower_for_tpu7x(layer, decode, prefill):
    """The same call lowers for TPU7x on any host: Pallas lowers each kernel
    to Mosaic and runs Mosaic's verifier, which refuses, for example, a copy
    of new K/V into a KV buffer of another dtype. It does not compile the
    kernels; test_the_tuned_tiles_at_the_qwen3_5_shapes_compile does that on
    TPU7x, within the chip's VMEM."""
    call, args = _qwen3_5_call(layer)
    lowered = jax.jit(call).trace(*args).lower(lowering_platforms=("tpu",))
    assert "tpu_custom_call" in lowered.as_text()


@pytest.mark.parametrize(
    "shape", ["tp8-dcp4-cache-only", "tp8-dcp4-new-tokens", "tp8-decode"]
)
def test_only_the_full_scope_takes_the_tuned_decode_tiles(shape):
    """The tuned decode VMEM model applies to the FULL scope only: at both
    DCP passes of the Qwen3.5 TP8 + DCP4 shape the tuned tiles' decode tiles
    are the default ones (on TPU7x the tuned ones were slower there), while
    the TP8 decode layer without DCP still takes the tuned decode tile. The
    prefill/mixed tiles of a DCP pass keep the tuned rules."""
    layer = dict(_qwen3_5(shape))
    args = layer.pop("args")
    tuned_decode, tuned_prefill = _tiles(*args, **layer)
    default_decode, default_prefill = _tiles(*args, **dict(layer, tuned_tiles=False))
    if shape == "tp8-decode":
        assert tuned_decode != default_decode
    else:
        assert tuned_decode == default_decode
    if shape == "tp8-dcp4-new-tokens":
        assert tuned_prefill != default_prefill


@pytest.mark.tpu_test
@pytest.mark.parametrize("layer, decode, prefill", _QWEN3_5)
def test_the_tuned_tiles_at_the_qwen3_5_shapes_compile(layer, decode, prefill):
    """Compile-only, on one TPU7x device: Mosaic compiles each Qwen3.5 shape's
    DECODE and MIXED kernels at their tuned tiles within the chip's VMEM, as
    test_dcp_vmem.py does for a DCP prefill."""
    if not jtu.is_device_tpu_at_least(version=7):
        pytest.skip("The tuned tiles are TPU7x's")
    if pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X:
        pytest.skip("The tuned tiles are TPU7x's")
    call, args = _qwen3_5_call(layer)
    _check_traced_tiles(call, args, decode, prefill)
    jax.jit(call).lower(*args).compile()


def _correctness_test_shape(kv):
    # The call of test_ragged_paged_attention_tuned_tiles in
    # experimental/batched_rpa/correctness_test.py: 32 q / 2 KV heads of 256,
    # 8 sequence slots of 33 pages (4,100 tokens), 512 padded tokens, MTP K=3.
    return dict(
        args=(32, 2, 256),
        kv=kv,
        layout=_SEQ,
        num_seqs=8,
        pages_per_seq=33,
        tokens=512,
        decode_query_size=4,
        tuned_tiles=True,
    )


@pytest.mark.parametrize(
    "kv, layout",
    [("fp4", _SEQ), ("bf16", _SEQ), ("fp8", _HEAD)],
    ids=["packed-fp4", "bf16", "fp8-head-along-sublane"],
)
def test_the_tuned_tiles_refuse_any_cache_but_fp8_seq_along_lane(kv, layout):
    """The tuned rules run on TPU only with an fp8 SEQ_ALONG_LANE KV cache.
    Their decode VMEM model counts the compute tiles once, not per lane, for
    any cache, and its tiles do not fit TPU7x VMEM with two KV heads in the
    HEAD_ALONG_SUBLANE layout, so every other cache is refused, including a
    packed fp4 cache (one byte per element, like fp8). Without tuned_tiles
    the same layers keep the heuristic's tiles."""
    layer = dict(_correctness_test_shape(kv), layout=layout)
    args = layer.pop("args")
    with pytest.raises(NotImplementedError, match="fp8 SEQ_ALONG_LANE"):
        _tiles(*args, **layer)
    _tiles(*args, **{**layer, "tuned_tiles": False})


def test_the_tpu_tuned_tiles_test_runs_different_tiles():
    """test_ragged_paged_attention_tuned_tiles runs its call with and without
    tuned_tiles on TPU7x, the chip of the TPU CI lane. Both tile sets must
    differ there, or its tuned case runs the default kernels again. The tuned
    ones are the fp8 rules' 4,4,1280,8 and the prefill table's 256,16,1024,1."""
    layer = _correctness_test_shape("fp8")
    args = layer.pop("args")
    default_decode, default_prefill = _tiles(*args, **{**layer, "tuned_tiles": False})
    tuned_decode, tuned_prefill = _tiles(*args, **layer)
    assert (default_decode, default_prefill) == ((4, 2, 1280, 8), (256, 64, 256, 1))
    assert (tuned_decode, tuned_prefill) == ((4, 4, 1280, 8), (256, 16, 1024, 1))
    assert tuned_decode != default_decode
    assert tuned_prefill != default_prefill


@pytest.mark.parametrize(
    "chip, decode, prefill",
    [
        ("TPU_V5E", (4, 2, 4096, 8), (128, 8, 1792, 2)),
        ("TPU_V5P", (4, 2, 3072, 8), (128, 16, 1024, 2)),
    ],
)
def test_a_chip_without_fp8_compute_keeps_the_bf16_threshold(chip, decode, prefill):
    """The tuned rules' fp8 threshold for an fp8 KV cache scales the bf16 one by
    the chip's fp8/bf16 throughput. A chip without fp8 compute
    (fp8_ops_per_second == 0) keeps the bf16 threshold: with a ratio of 0 the
    threshold would be 0 and every q tile would split into the smallest
    sub-chunks (prefill bq_c 2)."""
    layer = _qwen3_5("tp8-decode")
    args = layer.pop("args")
    with on_chip(_DEVICE_KIND[chip]):
        assert pltpu.get_tpu_info().fp8_ops_per_second == 0
        assert _tiles(*args, **layer) == (decode, prefill)


def _tp8_decode_test_shape(**kwargs):
    # The call of test_ragged_paged_attention_tuned_tiles_at_a_tp8_decode_shape
    # in experimental/batched_rpa/correctness_test.py: 4 q / 1 KV head of 256,
    # 8 sequence slots of 40 pages (5,000 tokens), 512 padded tokens, MTP K=3.
    return dict(
        args=(4, 1, 256),
        kv="fp8",
        layout=_SEQ,
        num_seqs=8,
        pages_per_seq=40,
        tokens=512,
        decode_query_size=4,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs, decode, prefill",
    [
        (dict(), (4, 4, 3328, 8), (1024, 64, 1024, 2)),
        # The 85% decode VMEM cap reaches the 4096-token KV block, and the
        # prefill bq is clamped to the 512-token bucket.
        (dict(tuned_tiles=True), (4, 4, 4096, 8), (512, 128, 1024, 2)),
        # The DP4 x TP2 decode legs' 4 decode lanes.
        (
            dict(tuned_tiles=True, decode_batch_size=4),
            (4, 4, 4096, 4),
            (512, 128, 1024, 2),
        ),
    ],
    ids=["default", "tuned", "tuned-4-lanes"],
)
def test_the_tpu_tp8_decode_test_runs_the_tuned_rules_and_lane_counts(
    kwargs, decode, prefill
):
    """The TPU test's three cases run the tiles named here on TPU7x: the
    default tiles, the tuned ones (the decode VMEM cap and the prefill bq
    clamp both change a tile), and the tuned ones with 4 decode lanes."""
    layer = _tp8_decode_test_shape(**kwargs)
    args = layer.pop("args")
    assert _tiles(*args, **layer) == (decode, prefill)


# --- tuned decode lanes ------------------------------------------------------


def _tuned_lanes_layer(**changes):
    """The layer of the one `_TUNED_DECODE_LANES` entry: the DP4 x TP2 decode
    leg of Qwen3.5-397B (16 q / 1 KV head of 256, an fp8_e4m3fn SEQ_ALONG_LANE
    cache, 4-token verify windows) with the tuned tiles, and a block table of
    the entry's context."""
    layer = dict(
        args=(16, 1, 256),
        kv="fp8",
        layout=_SEQ,
        num_seqs=32,
        pages_per_seq=wrapper.TUNED_DECODE_LANES_MIN_CONTEXT // 128,
        tokens=128,
        decode_query_size=4,
        tuned_tiles=True,
    )
    layer.update(changes)
    return layer


@pytest.mark.parametrize(
    "key, lanes", list(wrapper._TUNED_DECODE_LANES.items()), ids=str
)
def test_each_tuned_decode_lanes_entry_enlarges_the_decode_kv_block(key, lanes):
    """An entry's lanes buy a larger decode KV block than the default 8 lanes
    get at the same shape with the tuned tiles. A block table one page short
    of the entry's context keeps the 8 lanes, and its KV block is the one 8
    lanes get at the entry's context: both tables hold far more than one
    block."""
    chip, q_heads, kv_heads, head_dim, kv_dtype, decode_query_size = key
    kv = {jnp.dtype(jnp.float8_e4m3fn): "fp8", jnp.dtype(jnp.float8_e5m2): "fp8_e5m2"}
    pages = wrapper.TUNED_DECODE_LANES_MIN_CONTEXT // 128
    layer = dict(
        kv=kv[kv_dtype],
        layout=_SEQ,
        num_seqs=32,
        tokens=32 * decode_query_size,
        decode_query_size=decode_query_size,
        tuned_tiles=True,
    )
    with on_chip(_DEVICE_KIND[chip.name]):
        tuned, _ = _tiles(q_heads, kv_heads, head_dim, pages_per_seq=pages, **layer)
        default, _ = _tiles(
            q_heads, kv_heads, head_dim, pages_per_seq=pages - 1, **layer
        )
    assert (tuned[3], default[3]) == (lanes, 8)
    assert tuned[2] > default[2]


_CACHE_ONLY = dict(
    cp_group_size=4, return_lse=True, attention_scope=configs.AttentionScope.CACHE_ONLY
)
_NEW_TOKENS_ONLY = dict(
    cp_group_size=4,
    return_lse=True,
    attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY,
)


@pytest.mark.parametrize(
    "changes, lanes",
    [
        pytest.param({}, 4, id="the-entry"),
        # Anything else keeps the default 8 lanes.
        pytest.param(dict(kv="fp8_e5m2"), 8, id="fp8-e5m2"),
        pytest.param(dict(args=(8, 1, 256)), 8, id="8-q-heads"),
        pytest.param(dict(args=(16, 2, 256)), 8, id="2-kv-heads"),
        pytest.param(dict(args=(16, 1, 128)), 8, id="head-dim-128"),
        pytest.param(dict(decode_query_size=1, tokens=32), 8, id="1-token-window"),
        pytest.param(dict(tuned_tiles=False), 8, id="untuned"),
        pytest.param(
            dict(pages_per_seq=wrapper.TUNED_DECODE_LANES_MIN_CONTEXT // 128 - 1),
            8,
            id="shorter-block-table",
        ),
        # The two passes of decode context parallelism were not measured.
        pytest.param(dict(serve_extra=_CACHE_ONLY), 8, id="dcp-cache-pass"),
        pytest.param(dict(serve_extra=_NEW_TOKENS_ONLY), 8, id="dcp-new-pass"),
        # Lanes a caller asks for are its own.
        pytest.param(dict(decode_batch_size=2), 2, id="2-lanes-asked"),
    ],
)
def test_the_tuned_decode_lanes_go_only_to_the_listed_layer(changes, lanes):
    layer = _tuned_lanes_layer(**changes)
    args = layer.pop("args")
    assert _tiles(*args, **layer)[0][3] == lanes


def test_another_chip_keeps_the_default_decode_lanes():
    """The entry is TPU7x's, where it was measured, and calculate_block_sizes
    looks it up for the chip it runs on."""
    layer = _tuned_lanes_layer()
    args = layer.pop("args")
    with on_chip("TPU v6e"):
        assert _tiles(*args, **layer)[0][3] == 8
