# SPDX-License-Identifier: Apache-2.0
"""A source layer's fused selection, gather and attention equals the
separate selection followed by `_gather_attend`."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import prepare_swa_metadata
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import csa2_adapter
from vllm_torchtpu.models.vllm.deepseek_v41.v2.csa2_adapter import (
    _gather_attend,
    _source_attention,
    source_attention_supported,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_fp8 import (
    select_fp8_indexer_jax,
)

# One decode request (6 rows), one prefill chunk, then padding rows: a mixed
# step's 1,024-row bucket.
TOKENS, LIVE, HEADS, RATIO = 1024, 1016, 64, 2
MAIN_ROWS, HIGH_ROWS, MAIN_PAGE = 262144, 4096, 128
INDEX_PAGES, INDEX_PAGE, SCORE_WIDTH = 512, 256, 524288
SWA_PAGE, SWA_PAGES = 64, 64


def _inputs(context):
    rng = np.random.default_rng(5)
    layout = PackedFP8Layout(INDEX_PAGES, page_size=INDEX_PAGE)
    pool = rng.integers(
        0, 0x38, (layout.pages * layout.page_stride * 128, 4), dtype=np.uint8
    ).view(np.int32)[:, 0]
    # Field 32 of every record is its FP32 scale.
    pages = pool.reshape(layout.pages, -1)
    pages[:, 32 * INDEX_PAGE : 33 * INDEX_PAGE] = np.float32(0.01).view(np.int32)
    positions = np.zeros(TOKENS, np.int32)
    positions[:6] = 146296 + np.arange(6)
    positions[6:LIVE] = context + np.arange(LIVE - 6)

    def words(rows):
        return rng.integers(0, 0x70, (rows, 128, 4), dtype=np.uint8).view(np.int32)[
            ..., 0
        ]

    arrays = dict(
        index_q=rng.standard_normal((TOKENS, 32, 128), dtype=np.float32).astype(
            ml_dtypes.float8_e4m3fn
        ),
        index_banks=(pool.reshape(-1, 128),),
        index_table=rng.integers(
            0, INDEX_PAGES, (2, SCORE_WIDTH // INDEX_PAGE), dtype=np.int32
        ),
        index_weights=rng.uniform(0.01, 0.1, (TOKENS, 32)).astype(np.float32),
        positions=positions,
        q=(rng.standard_normal((TOKENS, HEADS, 512), dtype=np.float32) * 0.2).astype(
            ml_dtypes.bfloat16
        ),
        raw=words(MAIN_ROWS),
        high=words(HIGH_ROWS),
        scales=rng.uniform(0.01, 0.02, MAIN_ROWS).astype(np.float32),
        high_scales=rng.uniform(0.01, 0.02, HIGH_ROWS).astype(np.float32),
        pages=rng.integers(
            0, (MAIN_ROWS + HIGH_ROWS) // MAIN_PAGE, (2, 4096), dtype=np.int32
        ),
        swa=rng.integers(0, 0x3E00, (SWA_PAGES * 2 * SWA_PAGE, 128, 2), np.uint16).view(
            np.int32
        )[..., 0],
        swa_table=rng.integers(1, SWA_PAGES, (2, 32), dtype=np.int32),
        sink=np.linspace(-1, 1, HEADS, dtype=np.float32),
        rope_rows=rng.uniform(-1, 1, (TOKENS, 64)).astype(np.float32),
    )
    return arrays, (
        layout.pages,
        layout.page_stride,
        layout.page_offset,
        INDEX_PAGE,
    )


def _both(arrays, layout_args):
    rows = jnp.arange(TOKENS)
    live = rows < LIVE
    requests = jnp.where(rows < 6, 0, jnp.where(live, 1, -1)).astype(jnp.int32)
    starts = jnp.array([0, 6, LIVE], jnp.int32)
    positions = arrays["positions"]
    lengths = (positions + 1) // RATIO
    active = jnp.where(live, lengths, 0)
    metadata, bounds, _ = prepare_swa_metadata(
        arrays["swa_table"],
        starts,
        positions,
        jnp.zeros(2, jnp.int32),
        page_size=SWA_PAGE,
        page_stride=SWA_PAGE,
        row_offset=0,
    )
    attention = (
        arrays["q"],
        arrays["raw"],
        arrays["high"],
        arrays["scales"],
        arrays["high_scales"],
    )
    window = (arrays["swa"], None, starts, positions, arrays["sink"])
    window += (arrays["rope_rows"], metadata, bounds)
    statics = (MAIN_PAGE, SWA_PAGE, RATIO, 512**-0.5, False, 16)
    selected, _ = select_fp8_indexer_jax(
        arrays["index_q"],
        arrays["index_banks"],
        arrays["index_table"],
        arrays["index_weights"],
        active,
        jnp.empty((TOKENS, 0), jnp.int32),
        requests,
        active.max().reshape(1),
        starts,
        layout_args,
        512,
        1,
        False,
        False,
        True,
        SCORE_WIDTH,
    )
    valid = (selected >= 0) & (selected < lengths[:, None]) & live[:, None]
    records = jnp.where(valid, selected, -1)
    output, words, scales, counts = _gather_attend(
        *attention, records, arrays["pages"], starts, *window, *statics
    )
    fused = _source_attention(
        arrays["index_q"],
        arrays["index_banks"],
        arrays["index_table"],
        arrays["index_weights"],
        active,
        requests,
        active.max().reshape(1),
        starts,
        lengths,
        live,
        *attention,
        arrays["pages"],
        starts,
        *window,
        layout_args,
        512,
        1,
        SCORE_WIDTH,
        *statics,
    )
    return (output, records, words, scales, counts), fused


# The fused op keeps four score tiles at 48k and splits the last at 213k;
# "swapped" forces the other tiling at each context.
@pytest.mark.parametrize("tiles", ["auto", "swapped"])
@pytest.mark.parametrize("context", [48364, 212992])
def test_fused_source_attention_matches_separate_ops(context, tiles, monkeypatch):
    if jax.default_backend() != "tpu":
        pytest.skip("The overlapped prefill selection runs on TPU")
    if tiles == "swapped":
        split = context // RATIO <= csa2_adapter._SPLIT_LAST_TILE_KEYS
        threshold = -1 if split else 1 << 30
        monkeypatch.setattr(csa2_adapter, "_SPLIT_LAST_TILE_KEYS", threshold)
    # Traces read the split threshold: drop those of other parametrizations.
    jax.clear_caches()
    arrays, layout_args = _inputs(context)
    assert source_attention_supported(TOKENS, SCORE_WIDTH, layout_args, 512)
    arrays = jax.tree.map(jnp.asarray, arrays)
    separate, fused = jax.jit(_both, static_argnums=1)(arrays, layout_args)
    names = ("attention", "records", "words", "scales", "counts")
    for name, want, got in zip(names, separate, fused, strict=True):
        # Gathered KV rows past the last request are unspecified.
        rows = slice(0, LIVE) if name == "words" else slice(None)
        np.testing.assert_array_equal(got[rows], want[rows], err_msg=name)
