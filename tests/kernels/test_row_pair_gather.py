# SPDX-License-Identifier: Apache-2.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import row_pair_gather


def _ids(kind: str, tokens: int, rows: int) -> np.ndarray:
    rng = np.random.default_rng(tokens)
    if kind == "random":  # out-of-range ids too: clamped like the XLA gather
        return rng.integers(-3, rows + 3, tokens)
    if kind == "padding":  # a few real tokens, then one padding id
        return np.concatenate([rng.integers(0, rows, 6), np.full(tokens - 6, 77)])
    if kind == "runs":  # runs of 24: uniform 16-token groups and straddling ones
        return np.repeat(rng.integers(0, rows, tokens // 24 + 1), 24)[:tokens]
    return np.full(tokens, rows - 1)  # "last_row": the odd half of the last pair


@pytest.mark.parametrize("tokens", [128, 384, 1024])  # 3+ tiles reuse slots
@pytest.mark.parametrize("kind", ["random", "padding", "runs", "last_row"])
def test_row_pair_gather_matches_take(tokens, kind):
    rows = 1000
    table = jax.random.normal(jax.random.PRNGKey(0), (rows, 256), jnp.bfloat16)
    ids = jnp.asarray(_ids(kind, tokens, rows), jnp.int32)
    want = jnp.take(table, jnp.clip(ids, 0, rows - 1), axis=0)
    if jax.default_backend() == "tpu":
        got = row_pair_gather.gather_rows(table, ids)
    else:
        from jax.experimental import pallas as pl

        with pytest.MonkeyPatch.context() as mp:
            call = pl.pallas_call
            mp.setattr(
                row_pair_gather.pl,
                "pallas_call",
                lambda *a, **k: call(*a, interpret=True, **k),
            )
            got = row_pair_gather.gather_rows(table, ids)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


def test_supports():
    assert row_pair_gather.supports(129280, 5120, 1024)
    assert not row_pair_gather.supports(129281, 5120, 1024)  # odd row count
    assert not row_pair_gather.supports(129280, 5120, 144)  # not whole tiles
