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
"""Entry points of the batched RPA kernel copy for the attention adapter
(layers/adapter/attention.py) and the MTP proposer (spec_decode/eagle3.py),
which call them through the shared feature `batched_rpa_kernel_module`:

- `kernel_options(vllm_config)`: the flags of the batched RPA entry that
  TPU_BATCHED_RPA_VERIFY_BLOCK and the decode switches turn on, read when
  each attention layer is built;
- `build_rpa_func(decode_query_size, **flags)`: the kernel call that the
  batched RPA entry (`_pallas_rpa_kernel_batched`) runs for a layer's flags
  and KV page runs;
- `mark_draft_layers(vllm_config, layers, names)`: gives the draft's
  verify-window attention layers the one-query kernel (path draft_one_query).
"""

import functools
from collections.abc import Callable, Mapping, Set
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

from vllm_torchtpu import (  # experimental-env-read: Qwen3.8 decode switch (move as is)
    envs,
)
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa import wrapper

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The copy's batched RPA kernel, looked up when a kernel call is built.
ragged_paged_attention_batched = wrapper.ragged_paged_attention


def build_rpa_func(
    decode_query_size: int = 1,
    *,
    verify_window: bool = False,
    one_query_steps: bool = False,
    unmasked_interior_blocks: bool = False,
    static_full_block_copies: bool = False,
    kv_run_pages: int | None = None,
) -> Callable:
    """The kernel call of the batched RPA entry for a layer that runs
    `decode_query_size` queries per request in the DECODE stage.
    verify_window computes each verify window in one query chunk per KV block
    (TPU_BATCHED_RPA_VERIFY_BLOCK); one_query_steps adds the one-query kernel
    for calls whose sequences all carry one query. unmasked_interior_blocks
    and static_full_block_copies are passed to the kernel as they are.
    kv_run_pages, if set, is the number of kernel pages per manager block,
    which decode steps copy with one DMA (batched_rpa_kv_page_runs)."""
    rpa_func = (
        functools.partial(
            ragged_paged_attention_batched, decode_query_size=decode_query_size
        )
        if decode_query_size > 1
        else ragged_paged_attention_batched
    )
    if verify_window and decode_query_size > 1:
        rpa_func = functools.partial(rpa_func, decode_window=decode_query_size)
    if one_query_steps and decode_query_size > 1:
        rpa_func = _with_one_query_steps(rpa_func, decode_query_size)
    kernel_flags = {
        "unmasked_interior_blocks": unmasked_interior_blocks,
        "static_full_block_copies": static_full_block_copies,
    }
    kernel_flags = {name: True for name, on in kernel_flags.items() if on}
    if kernel_flags:
        rpa_func = functools.partial(rpa_func, **kernel_flags)
    if kv_run_pages is not None:
        rpa_func = functools.partial(rpa_func, kv_run_pages=kv_run_pages)
    return rpa_func


def _with_one_query_steps(verify_func, decode_query_size: int):
    """Run calls whose sequences all carry one query through the one-query kernel.

    MTP draft steps after the first attend one query per sequence but still
    run the verify-window kernel, which loads and computes the whole window.
    This wrapper adds the one-query decode kernel at the KV block and
    sequences per block of the kernel's default verify-window block
    (`decode_window`) and picks it on device when every live sequence decodes
    exactly one token. The KV block fixes each row's accumulation order and
    query rows are independent, so the outputs and KV cache are identical to
    the verify-window kernel's. Programs with room for full verify windows
    skip the switch.
    """

    def call(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        **kwargs,
    ):
        args = (
            queries,
            keys,
            values,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
        )
        num_seqs = kv_lens.shape[0]
        if queries.shape[0] >= decode_query_size * num_seqs:
            return verify_func(*args, **kwargs)
        q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
        live = jnp.arange(num_seqs) < distribution[2]
        one_query = (distribution[0] == distribution[2]) & jnp.all(
            jnp.where(live, q_lens == 1, True)
        )

        def one_query_call(*a):
            return ragged_paged_attention_batched(
                *a, decode_window=decode_query_size, **kwargs
            )

        return jax.lax.cond(
            one_query,
            one_query_call,
            lambda *a: verify_func(*a, **kwargs),
            *args,
        )

    return call


def kernel_options(vllm_config: "VllmConfig") -> tuple[str, ...]:
    """Flags of the batched RPA entry that the environment and `vllm_config`
    turn on: TPU_BATCHED_RPA_VERIFY_BLOCK and the batched RPA paths of
    `decode_switches`."""
    switches = decode_switches.get(vllm_config)
    verify_block = envs.TPU_BATCHED_RPA_VERIFY_BLOCK  # experimental-env-read: Qwen3.8 decode switch (move as is)  # noqa: E501  # fmt: skip
    flags = {
        "verify_window": verify_block is not None,
        "unmasked_interior_blocks": switches.path("interior_blocks"),
        "static_full_block_copies": switches.path("full_block_copies"),
    }
    return tuple(name for name, on in flags.items() if on)


def mark_draft_layers(
    vllm_config: "VllmConfig", layers: Mapping[str, Any], names: Set[str]
) -> None:
    """Give the draft's verify-window attention layers among `layers` (all
    attention layers, by name; `names` are the draft's) the one-query kernel
    when `vllm_config` turns on the path draft_one_query."""
    if decode_switches.get(vllm_config).path("draft_one_query"):
        _mark_one_query_draft_layers(layers, names)


def _mark_one_query_draft_layers(layers: Mapping[str, Any], names: Set[str]) -> None:
    """Give the draft's verify-window attention layers the one-query kernel.

    Draft steps after the first carry one query per request; these layers
    then pick the one-query decode kernel on device (`_with_one_query_steps`)
    instead of the verify-window kernel; the attention adapter logs the option
    where a kernel takes it.
    """
    from vllm_torchtpu.layers.adapter.attention import (
        PallasBatchedRPAAttentionBackendImpl,
    )

    for name in names:
        # A DSA draft's indexer K cache (DeepseekV32IndexerCache) has no impl.
        impl = getattr(layers[name], "impl", None)
        if (
            isinstance(impl, PallasBatchedRPAAttentionBackendImpl)
            and impl.decode_query_size > 1
        ):
            impl.one_query_steps = True
