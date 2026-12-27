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
"""Token runs of a paged KV write: maximal spans of consecutive tokens that
write one page (shared by the MiniMax M3 MSA cache writes and the context
parallel draft KV writes, `layers/adapter/cp_draft_attention.py`)."""

import jax
import jax.numpy as jnp


def token_runs(pages: jax.Array, slots: jax.Array, num_pages: int, max_runs: int):
    """Token runs: maximal spans of consecutive tokens writing one page;
    ``(count, page, first slot, end slot, first token)`` (unset past `count`).

    Compares of every run against every token (``[max_runs, T]``, fused into
    reductions) and two small gathers: XLA's scatters of each token to its run
    cost ~27 us each per step at 8K tokens (twins j-a4c2ab21, j-0a66fa2e).
    """
    num_tokens = pages.shape[0]
    if num_tokens == 0:
        zeros = jnp.zeros((max_runs,), jnp.int32)
        return jnp.int32(0), zeros, zeros, zeros, zeros
    valid = (pages >= 0) & (pages < num_pages)
    prev_page = jnp.concatenate([jnp.full((1,), -1, pages.dtype), pages[:-1]])
    prev_slot = jnp.concatenate([jnp.full((1,), -2, slots.dtype), slots[:-1]])
    start = valid & ((pages != prev_page) | (slots != prev_slot + 1))
    # Starts up to each token: token t is in run starts[t] - 1 (if valid).
    starts = jnp.cumsum(start.astype(jnp.int32))
    num_runs = jnp.minimum(starts[-1], max_runs)
    run = jnp.arange(max_runs, dtype=jnp.int32)[:, None]
    # Run r starts after every token with at most r starts up to it.
    run_tok0 = jnp.sum(starts[None, :] <= run, axis=1, dtype=jnp.int32)
    count = jnp.sum(
        valid[None, :] & (starts[None, :] == run + 1), axis=1, dtype=jnp.int32
    )
    first = jnp.minimum(run_tok0, num_tokens - 1)
    run_lo = slots[first].astype(jnp.int32)
    return num_runs, pages[first].astype(jnp.int32), run_lo, run_lo + count, run_tok0


def max_write_runs(num_tokens: int, max_num_seqs: int, page_size: int) -> int:
    """Runs of a batch: a request's q tokens span at most
    ``(q - 1) // page_size + 2`` pages."""
    return max(1, min(num_tokens, num_tokens // page_size + 2 * max_num_seqs))
