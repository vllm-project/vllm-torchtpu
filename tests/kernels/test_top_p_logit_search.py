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
"""TPU_SAMPLER_TOPP_LOGIT_SEARCH: top_p_rows(full=True) with the bf16 logit-key
threshold search and the draft-row p(draft) read against the float search
(interpret mode), bit for bit, on gaussian, peaked and tie-heavy rows."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from vllm_torchtpu.kernels import top_p_sample as tps  # noqa: E402

TEMPS = [0.0, 0.6, 1.0, 1.3, 1.0, 1.0, 1.0, 0.8]
TOP_P = [0.95, 0.5, 0.9, 0.95, 1.0, 0.95, 0.95, 0.99]


def _inputs(rows, groups, seed, kind):
    rng = np.random.default_rng(seed)
    vocab = groups * 128
    if kind == "ties":
        logits = np.round(rng.standard_normal((rows, vocab)) * 1.5)
        logits[:, rng.integers(0, vocab, 8)] = 6.0
    else:
        logits = rng.standard_normal((rows, vocab)) * rng.choice(
            [1.0, 2.0, 4.0], (rows, 1)
        )
        if kind == "peaked":
            logits[np.arange(rows), rng.integers(0, vocab, rows)] += 10.0
    logits = jnp.asarray(logits.astype(np.float32)).astype(jnp.bfloat16)
    # Drafts: the argmax, a random id, none, and ids in the slab's last rows.
    top = np.asarray(jnp.argmax(logits.astype(jnp.float32), axis=1))
    choices = [
        top,
        rng.integers(0, vocab, rows),
        np.full(rows, -1),
        vocab - 1 - rng.integers(0, 3 * 128, rows),
    ]
    draft = np.stack(choices)[np.arange(rows) % 4, np.arange(rows)].astype(np.int32)
    params = np.stack([TEMPS[:rows], TOP_P[:rows]]).astype(np.float32)
    keys = rng.integers(-(2**31), 2**31 - 1, rows, dtype=np.int64).astype(np.int32)
    return (
        logits.reshape(rows, groups, 128),
        jnp.asarray(keys),
        jnp.asarray(params),
        jnp.asarray(draft),
    )


def _words(args, **kw):
    out = tps.top_p_rows(*args, interpret=True, full=True, **kw)
    return np.asarray(out)[: args[0].shape[0], :3]


@pytest.mark.parametrize("kind", ["gauss", "peaked", "ties"])
@pytest.mark.parametrize("rows,groups", [(8, 37), (3, 5), (2, 48)])
def test_logit_search_bitwise(kind, rows, groups):
    for seed in range(3):
        args = _inputs(rows, groups, seed, kind)
        want = _words(args)
        got = _words(args, logit_search=True, gather_draft=True)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(_words(args, logit_search=True), want)


def test_coarse_search_is_caught(monkeypatch):
    """Negative control: a search that ignores the 4 low key bits keeps a lower
    threshold, and the comparison above sees it."""
    args = _inputs(8, 37, 0, "gauss")
    want = _words(args)
    exact = tps._logit_of_key
    monkeypatch.setattr(tps, "_logit_of_key", lambda key: exact(key & ~0xF))
    assert not np.array_equal(_words(args, logit_search=True), want)


def test_logit_search_needs_bf16_and_dense_rows():
    logits, keys, params, draft = _inputs(2, 5, 0, "gauss")
    with pytest.raises(ValueError, match="bf16"):
        tps.top_p_rows(
            logits.astype(jnp.float32),
            keys,
            params,
            draft,
            interpret=True,
            full=True,
            logit_search=True,
        )
    with pytest.raises(ValueError, match="dense"):
        tps.top_p_rows(
            logits,
            keys,
            params,
            draft,
            interpret=True,
            full=True,
            gather_draft=True,
            row_width=600,
        )
    with pytest.raises(ValueError, match="dense"):
        tps.top_p_rows(logits, keys, params, draft, interpret=True, gather_draft=True)
