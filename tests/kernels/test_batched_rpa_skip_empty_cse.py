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
"""TPU7x MLIR tests verifying CSE-safe TPU_BATCHED_RPA_SKIP_EMPTY_PASS."""

import jax
import jax.numpy as jnp
import pytest
from jax import export
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as rpa_configs,
    wrapper as rpa_wrapper,
)


def _count_sched_placement(mlir: str) -> tuple[int, int, int, bool]:
    """Count top-level vs in-case rpa_metadata_schedule ops, stablehlo.case ops, and KV alias attr."""
    depth = 0
    top_sched = 0
    in_case_sched = 0
    for line in mlir.splitlines():
        if "rpa_metadata_schedule" in line:
            if depth <= 2:
                top_sched += 1
            else:
                in_case_sched += 1
        depth += line.count("{") - line.count("}")
    n_case = mlir.count("stablehlo.case")
    has_kv_alias = (
        "input_output_aliases" in mlir
        or "aliasing" in mlir
        or "output_operand_aliases" in mlir
    )
    return top_sched, in_case_sched, n_case, has_kv_alias


@pytest.mark.parametrize(
    "label,T,sliding_window,num_pages",
    [
        ("decode_swa_256", 256, 512, 256),
        ("decode_global_320", 320, None, 256),
        ("prefill_swa_25600", 25600, 512, 1024),
    ],
)
def test_skip_empty_pass_hoists_schedule_for_xla_cse(
    monkeypatch, label, T, sliding_window, num_pages
):
    """Hoisted _compute_schedule(run_pred=None) keeps 0 schedules inside stablehlo.case and preserves KV aliasing."""
    tpu7x_mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    n_seq = 48
    page_size = 512
    hq, hkv, d = 4, 1, 128
    max_pages_per_seq = 20

    def run_2layers(q, k, v, kv0, kv1, kv_lens, page_idx, cu_q, dist):
        o0, kv0_out = rpa_wrapper.ragged_paged_attention(
            q,
            k,
            v,
            kv0,
            kv_lens,
            page_idx,
            cu_q,
            dist,
            sliding_window=sliding_window,
            kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=9,
            unmasked_interior_prefill=True,
        )
        o1, kv1_out = rpa_wrapper.ragged_paged_attention(
            o0,
            k,
            v,
            kv1,
            kv_lens,
            page_idx,
            cu_q,
            dist,
            sliding_window=sliding_window,
            kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=9,
            unmasked_interior_prefill=True,
        )
        return o1, kv0_out, kv1_out

    args = (
        jax.ShapeDtypeStruct((T, hq, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((T, hkv, d), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((T, hkv, d), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((num_pages, 2 * hkv, d // 4, 4, page_size), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((num_pages, 2 * hkv, d // 4, 4, page_size), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((n_seq,), jnp.int32),
        jax.ShapeDtypeStruct((n_seq * max_pages_per_seq,), jnp.int32),
        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )

    with use_abstract_mesh(tpu7x_mesh):
        monkeypatch.setenv("TPU_BATCHED_RPA_SKIP_EMPTY_PASS", "0")
        mlir_off = export.export(
            jax.jit(lambda *a: run_2layers(*a)), platforms=("tpu",)
        )(*args).mlir_module()
        top_off, in_off, case_off, alias_off = _count_sched_placement(mlir_off)
        assert case_off == 0
        assert in_off == 0
        assert top_off == 4
        assert alias_off is True

        monkeypatch.setenv("TPU_BATCHED_RPA_SKIP_EMPTY_PASS", "1")
        mlir_on = export.export(
            jax.jit(lambda *a: run_2layers(*a)), platforms=("tpu",)
        )(*args).mlir_module()
        top_on, in_on, case_on, alias_on = _count_sched_placement(mlir_on)
        # Note: JAX deduplicates the inner _ragged_paged_attention_jit callee
        # into 1 MLIR private function with 2 stablehlo.case ops (or 4 if inlined).
        assert case_on in (2, 4), f"{label}: expected 2 or 4 stablehlo.case ops, got {case_on}"
        assert in_on == 0, f"{label}: schedule leaked inside stablehlo.case ({in_on}), breaking XLA CSE!"
        assert top_on == top_off, f"{label}: top_sched mismatch {top_on} vs {top_off}"
        assert alias_on is True, f"{label}: KV-cache aliasing lost under skip_empty_pass=True"
