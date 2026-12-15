# SPDX-License-Identifier: Apache-2.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.attention_preprocessing import rope_gather


@pytest.mark.parametrize("rows", [5, 240, 256, 257, 288, 520, 1024, 2048])
def test_blocked_rope_gather_matches_one_gather(rows):
    table = jax.random.normal(jax.random.PRNGKey(0), (4096, 64), jnp.float32)
    positions = jax.random.randint(jax.random.PRNGKey(1), (rows,), -8, 4104)
    ref = rope_gather.gather_rows(table, positions)
    got = rope_gather.gather_rows_blocked(table, positions)
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))
    inside = jnp.clip(positions, 0, table.shape[0] - 1)
    ref = table[inside]
    got = rope_gather.by_row_blocks(lambda r: table[r], inside, True)
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))


def _dma_positions(kind: str, tokens: int, table_rows: int) -> np.ndarray:
    rng = np.random.default_rng(tokens)
    if kind == "chunk":  # decode rows, then a prefill chunk
        decode = rng.integers(0, table_rows, 6)
        return np.concatenate([decode, np.arange(tokens - 6) + 1001])
    if kind == "odd_run":
        return np.arange(tokens) + 77
    if kind == "table_end":  # runs that end on the table's last row
        return np.arange(tokens) + table_rows - tokens
    if kind == "repeated":
        return np.zeros(tokens, int)
    return rng.integers(-8, table_rows + 8, tokens)  # "random", out of range too


@pytest.mark.parametrize("tokens", [64, 128, 1024])
@pytest.mark.parametrize(
    "kind", ["chunk", "odd_run", "table_end", "repeated", "random"]
)
def test_dma_paired_gather_matches_xla_gather(tokens, kind):
    table = jax.random.normal(jax.random.PRNGKey(0), (4096, 64), jnp.float32)
    pairs = table.reshape(2048, 128)
    positions = jnp.asarray(_dma_positions(kind, tokens, 4096), jnp.int32)
    ref = rope_gather.gather_rows(table, positions)
    if jax.default_backend() == "tpu":
        got = rope_gather.gather_paired_rows_dma(pairs, positions)
    else:
        from jax.experimental import pallas as pl

        with pytest.MonkeyPatch.context() as mp:
            call = pl.pallas_call
            mp.setattr(
                rope_gather.pl,
                "pallas_call",
                lambda *a, **k: call(*a, interpret=True, **k),
            )
            got = rope_gather.gather_paired_rows_dma(pairs, positions)
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))


def test_paired_gather_by_size_takes_dma_from_threshold(monkeypatch):
    monkeypatch.setattr(rope_gather, "gather_paired_rows_dma", lambda *_: "dma")
    pairs = jnp.zeros((2048, 128), jnp.float32)
    for tokens, dma in (
        (rope_gather.DMA_GATHER_MIN_TOKENS, True),
        (rope_gather.DMA_GATHER_MAX_TOKENS, True),
        (rope_gather.DMA_GATHER_MIN_TOKENS // 2, False),
        (rope_gather.DMA_GATHER_MAX_TOKENS + 64, False),
        (1028, False),  # buckets that are not a multiple of the 64-row tile
        (1032, False),
    ):
        positions = jnp.zeros((tokens,), jnp.int32)
        got = rope_gather.gather_paired_rows_by_size(pairs, positions)
        if dma:
            assert got == "dma"
        else:
            assert got.shape == (tokens, 64)
