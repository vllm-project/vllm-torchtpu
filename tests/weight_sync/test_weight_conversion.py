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
"""CPU unit tests for pure-PyTorch 12-op executor, validator, and inverter."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import torch

from vllm_torchtpu.weight_sync import (
    SCHEMA_VERSION,
    execute_manifest,
    from_hf,
    from_hf_impl,
    invert_manifest,
    to_hf,
    to_hf_impl,
    validate_manifest,
)


def _m(rules: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "expert_axis_grouped": False,
        "stripes": {},
        "tied_keys": [],
        "dropped_keys": [],
        "rules": rules,
        **kw,
    }


def _op_m(
    op: dict[str, Any], src: list[str] | None = None, dst: list[str] | None = None
) -> dict[str, Any]:
    return _m([{"source_keys": src or ["a"], "target_keys": dst or ["b"], "ops": [op]}])


def _round_trip(
    manifest: dict[str, Any], src: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    validate_manifest(manifest)
    dst = from_hf(json.dumps(manifest), src)
    inv = invert_manifest(manifest)
    validate_manifest(inv)
    rec = to_hf(json.dumps(inv), dst)
    assert set(rec) == set(src)
    for k, v in src.items():
        assert rec[k].dtype == v.dtype and rec[k].shape == v.shape
        if v.dtype == torch.bfloat16:
            assert torch.equal(rec[k], v)
        else:
            torch.testing.assert_close(rec[k], v, rtol=0, atol=0)
    return dst, rec


def test_all_12_ops_round_trip() -> None:
    g = torch.Generator().manual_seed(0)

    # stack / unstack (positive & negative axis)
    es = [torch.randn(4, 6, generator=g, dtype=torch.bfloat16) for _ in range(3)]
    for axis in (0, -1):
        m = _op_m({"stack": {"axis": axis}}, ["e0", "e1", "e2"], ["stacked"])
        dst, _ = _round_trip(m, {"e0": es[0], "e1": es[1], "e2": es[2]})
        assert torch.equal(dst["stacked"], torch.stack(es, dim=axis))

    # concat / split
    a = torch.randn(4, 8, generator=g, dtype=torch.bfloat16)
    b = torch.randn(6, 8, generator=g, dtype=torch.bfloat16)
    dst, _ = _round_trip(
        _op_m({"concat": {"axis": 0, "sizes": [4, 6]}}, ["a", "b"], ["c"]),
        {"a": a, "b": b},
    )
    assert torch.equal(dst["c"], torch.cat([a, b], dim=0))

    # reshape & asymmetric transpose
    x = torch.randn(2, 3, 4, generator=g, dtype=torch.bfloat16)
    dst, _ = _round_trip(
        _op_m({"reshape": {"src_shape": [2, 3, 4], "dst_shape": [6, 4]}}), {"a": x}
    )
    assert torch.equal(dst["b"], x.reshape(6, 4))
    dst, _ = _round_trip(_op_m({"transpose": {"axes": [2, 0, 1]}}), {"a": x})
    assert torch.equal(dst["b"], x.permute(2, 0, 1))

    # pad / slice
    p = torch.randn(5, 4, generator=g, dtype=torch.bfloat16)
    dst, _ = _round_trip(_op_m({"pad": {"axis": 0, "sizes": [1, 2]}}), {"a": p})
    assert dst["b"].shape == (8, 4) and torch.equal(dst["b"][1:6], p)
    assert torch.all(dst["b"][:1] == 0) and torch.all(dst["b"][6:] == 0)

    # repeat / unrepeat (first-copy strided slice, preserves dtype without averaging)
    r = torch.randn(2, 4, generator=g, dtype=torch.bfloat16)
    dst, _ = _round_trip(_op_m({"repeat": {"axis": 0, "times": 3}}), {"a": r})
    assert torch.equal(dst["b"], r.repeat_interleave(3, dim=0))
    non_uniform = torch.tensor([[1.0, 2.0], [99.0, 99.0]], dtype=torch.bfloat16)
    unrep = execute_manifest(
        _op_m({"unrepeat": {"axis": 0, "times": 2}}), {"a": non_uniform}
    )["b"]
    assert unrep.dtype == torch.bfloat16 and torch.equal(unrep, non_uniform[:1])

    # scale (bf16 via fp32 compute + fp64 precision preserved)
    sbf = torch.randn(4, 4, generator=g, dtype=torch.bfloat16)
    dst_bf, _ = _round_trip(_op_m({"scale": {"factor": 4.0}}), {"a": sbf})
    assert dst_bf["b"].dtype == torch.bfloat16
    assert torch.equal(dst_bf["b"], (sbf.float() * 4.0).to(torch.bfloat16))
    s32 = torch.randn(4, 4, generator=g, dtype=torch.float32)
    dst, _ = _round_trip(_op_m({"scale": {"factor": 4.0}}), {"a": s32})
    torch.testing.assert_close(dst["b"], s32 * 4.0)
    s64 = torch.tensor([1.0 + 1e-12, -2.0 - 3e-13], dtype=torch.float64)
    dst64, _ = _round_trip(_op_m({"scale": {"factor": 2.0}}), {"a": s64})
    assert torch.equal(dst64["b"], s64 * 2.0)

    # cast (bf16 <-> fp32, and fp8 if supported)
    c = torch.randn(4, 4, generator=g, dtype=torch.bfloat16)
    dst, _ = _round_trip(
        _op_m({"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}), {"a": c}
    )
    assert dst["b"].dtype == torch.float32
    if hasattr(torch, "float8_e4m3fn"):
        f8 = torch.tensor([1.0, -0.5], dtype=torch.float32).to(torch.float8_e4m3fn)
        dst8, _ = _round_trip(
            _op_m({"cast": {"src_dtype": "float8_e4m3fn", "dst_dtype": "float32"}}),
            {"a": f8},
        )
        assert dst8["b"].dtype == torch.float32


def test_showcases_rope_and_moe_tp_interleaving() -> None:
    """Showcase 1 (RoPE complex-pair perm) and Showcase 2 (multi-tensor unary pad)."""
    g = torch.Generator().manual_seed(7)
    # Showcase 1: [H*D, C] -> swap real/imag halves
    w = torch.randn(4 * 8, 16, generator=g, dtype=torch.bfloat16)
    m1 = _m(
        [
            {
                "source_keys": ["q.weight"],
                "target_keys": ["q_rope.weight"],
                "ops": [
                    {"reshape": {"src_shape": [32, 16], "dst_shape": [4, 2, 4, 16]}},
                    {"transpose": {"axes": [0, 2, 1, 3]}},
                    {"reshape": {"src_shape": [4, 4, 2, 16], "dst_shape": [32, 16]}},
                ],
            }
        ]
    )
    _round_trip(m1, {"q.weight": w})

    # Showcase 2: 2 inputs -> unary pad broadcasts to both -> concat -> interleave
    gate = torch.randn(4, 6, 8, generator=g, dtype=torch.bfloat16)
    up = torch.randn(4, 6, 8, generator=g, dtype=torch.bfloat16)
    m2 = _m(
        [
            {
                "source_keys": ["gate", "up"],
                "target_keys": ["w13"],
                "ops": [
                    {"pad": {"axis": 1, "sizes": [0, 2]}},
                    {"reshape": {"src_shape": [4, 8, 8], "dst_shape": [4, 2, 4, 8]}},
                    {"concat": {"axis": 2, "sizes": [4, 4]}},
                    {"reshape": {"src_shape": [4, 2, 8, 8], "dst_shape": [4, 16, 8]}},
                ],
                "sharding": ["ep", "moe_tp", None],
            }
        ],
        expert_axis_grouped=True,
        stripes={"ep_size": 2, "moe_tp_size": 2},
    )
    dst2, _ = _round_trip(m2, {"gate": gate, "up": up})
    assert dst2["w13"].shape == (4, 16, 8)


def test_cardinalities_and_api_wrappers() -> None:
    """1->1, N->1, 1->N, N->M, plus from_hf/to_hf/mesh and TypeError checks."""
    g = torch.Generator().manual_seed(11)
    a = torch.randn(4, 4, generator=g, dtype=torch.bfloat16)
    b = torch.randn(4, 4, generator=g, dtype=torch.bfloat16)
    m = _m(
        [
            {
                "source_keys": ["a", "b"],
                "target_keys": ["c", "d"],
                "ops": [
                    {"concat": {"axis": 0, "sizes": [4, 4]}},
                    {"split": {"axis": 0, "sizes": [2, 6]}},
                ],
            }
        ]
    )
    dst, _ = _round_trip(m, {"a": a, "b": b})
    assert dst["c"].shape == (2, 4) and dst["d"].shape == (6, 4)
    assert torch.equal(from_hf(json.dumps(m), {"a": a, "b": b})["c"], dst["c"])
    sharded_m = _m(
        [
            {
                "source_keys": ["a"],
                "target_keys": ["a"],
                "ops": [],
                "sharding": ["tp", None],
            }
        ]
    )
    shard1 = from_hf(json.dumps(sharded_m), {"a": a}, mesh={"tp": (1, 2)})["a"]
    assert torch.equal(shard1, a[2:])
    assert torch.equal(
        from_hf_impl(sharded_m, {"a": a}, mesh={"tp": (1, 2)})["a"], a[2:]
    )
    assert torch.equal(
        execute_manifest(sharded_m, {"a": a}, mesh={"tp": (0, 2)})["a"], a[:2]
    )
    inv = invert_manifest(m)
    assert torch.equal(execute_manifest(inv, dst)["a"], a)
    assert torch.equal(to_hf_impl(inv, dst)["a"], a)
    assert torch.equal(to_hf_impl(json.dumps(inv), dst)["a"], a)
    with pytest.raises(TypeError, match="from_hf expects dst_rule to be str"):
        from_hf(m, {"a": a, "b": b})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="to_hf expects src_rule to be str"):
        to_hf(inv, dst)  # type: ignore[arg-type]


def test_tied_keys_dropped_keys_and_chaining_invariants() -> None:
    emb = torch.randn(8, 4, dtype=torch.bfloat16)
    norm = torch.randn(4, dtype=torch.bfloat16)
    m = _m(
        [
            {"source_keys": ["embed"], "target_keys": ["embed"], "ops": []},
            {"source_keys": ["norm"], "target_keys": ["norm"], "ops": []},
            {"source_keys": ["drop_src"], "target_keys": ["__tmp__:d"], "ops": []},
            {"source_keys": ["__tmp__:d"], "target_keys": ["drop_dst"], "ops": []},
        ],
        tied_keys=[["embed", "lm_head"]],
        dropped_keys=["drop_src"],
    )
    out = execute_manifest(m, {"embed": emb, "norm": norm})
    assert set(out) == {"embed", "norm", "lm_head"} and torch.equal(out["lm_head"], emb)
    inv = invert_manifest(m)
    assert inv["tied_keys"] == []
    assert inv["dropped_keys"] == ["drop_dst", "lm_head"]
    rec = execute_manifest(inv, out)
    assert set(rec) == {"embed", "norm"}
    assert torch.equal(rec["embed"], emb) and torch.equal(rec["norm"], norm)

    # Dropping a rule target key directly skips the rule, pops tmp, and inverts.
    m_drop_tgt = _m(
        [
            {"source_keys": ["keep"], "target_keys": ["keep"], "ops": []},
            {"source_keys": ["s"], "target_keys": ["__tmp__:mid"], "ops": []},
            {"source_keys": ["__tmp__:mid"], "target_keys": ["drop_t"], "ops": []},
        ],
        dropped_keys=["drop_t"],
    )
    out_dt = execute_manifest(m_drop_tgt, {"keep": norm, "s": norm})
    assert set(out_dt) == {"keep"}
    inv_dt = invert_manifest(m_drop_tgt)
    assert inv_dt["dropped_keys"] == ["drop_t"]
    assert set(execute_manifest(inv_dt, out_dt)) == {"keep"}

    # Same-name source key reused across rules is not pruned or clobbered.
    x = torch.tensor([1.0, 2.0])
    m_reuse = _m(
        [
            {
                "source_keys": ["x"],
                "target_keys": ["x"],
                "ops": [{"scale": {"factor": 2.0}}],
            },
            {
                "source_keys": ["x"],
                "target_keys": ["y"],
                "ops": [{"scale": {"factor": 3.0}}],
            },
        ]
    )
    res = execute_manifest(m_reuse, {"x": x})
    torch.testing.assert_close(res["x"], x * 2.0)
    torch.testing.assert_close(res["y"], x * 3.0)


def test_chained_rules_gqa_qkv_tp_interleaving() -> None:
    """Sequential ``__tmp__:*`` rule chaining for GQA QKV + KV replication."""
    g = torch.Generator().manual_seed(99)
    q = torch.randn(8, 16, generator=g, dtype=torch.bfloat16)
    k = torch.randn(2, 16, generator=g, dtype=torch.bfloat16)
    v = torch.randn(2, 16, generator=g, dtype=torch.bfloat16)
    m = _m(
        [
            {
                "source_keys": ["q"],
                "target_keys": ["__tmp__:q"],
                "ops": [{"reshape": {"src_shape": [8, 16], "dst_shape": [4, 2, 16]}}],
            },
            {
                "source_keys": ["k"],
                "target_keys": ["__tmp__:k"],
                "ops": [
                    {"reshape": {"src_shape": [2, 16], "dst_shape": [2, 1, 16]}},
                    {"repeat": {"axis": 0, "times": 2}},
                ],
            },
            {
                "source_keys": ["v"],
                "target_keys": ["__tmp__:v"],
                "ops": [
                    {"reshape": {"src_shape": [2, 16], "dst_shape": [2, 1, 16]}},
                    {"repeat": {"axis": 0, "times": 2}},
                ],
            },
            {
                "source_keys": ["__tmp__:q", "__tmp__:k", "__tmp__:v"],
                "target_keys": ["qkv"],
                "ops": [
                    {"concat": {"axis": 1, "sizes": [2, 1, 1]}},
                    {"reshape": {"src_shape": [4, 4, 16], "dst_shape": [16, 16]}},
                ],
                "sharding": ["tp", None],
            },
        ],
        stripes={"tp_size": 4},
    )
    dst, _ = _round_trip(m, {"q": q, "k": k, "v": v})
    assert set(dst) == {"qkv"} and dst["qkv"].shape == (16, 16)


def test_validate_manifest_strict_edge_cases() -> None:
    """MappingProxyType, tuples, int scale.factor, and 0-D reshape/transpose."""
    m = MappingProxyType(
        {
            "schema_version": SCHEMA_VERSION,
            "expert_axis_grouped": False,
            "stripes": MappingProxyType({"tp_size": 2}),
            "tied_keys": (("a", "b"),),
            "dropped_keys": ("unused",),
            "rules": (
                MappingProxyType(
                    {
                        "source_keys": ("x",),
                        "target_keys": ("y",),
                        "sharding": ("tp", None),
                        "ops": (
                            MappingProxyType(
                                {"scale": MappingProxyType({"factor": 2})}
                            ),
                            {"reshape": {"src_shape": (), "dst_shape": ()}},
                            {"transpose": {"axes": ()}},
                            {"pad": {"axis": 0, "sizes": (0, 1)}},
                            {"concat": {"axis": 0, "sizes": (2, 2)}},
                        ),
                    }
                ),
            ),
        }
    )
    validate_manifest(m)


@pytest.mark.parametrize(
    "bad",
    [
        "{not json",
        "[]",
        {"schema_version": "wrong", "rules": []},
        {"rules": []},
        {"schema_version": SCHEMA_VERSION, "rules": [], "extra_key": 1},
        {"schema_version": SCHEMA_VERSION, "rules": [], "expert_axis_grouped": "yes"},
        {"schema_version": SCHEMA_VERSION, "rules": [], "expert_axis_grouped": None},
        {"schema_version": SCHEMA_VERSION, "rules": [], "stripes": {"tp": 0}},
        {"schema_version": SCHEMA_VERSION, "rules": [], "stripes": {"tp": True}},
        {"schema_version": SCHEMA_VERSION, "rules": [], "tied_keys": [["only_one"]]},
        {"schema_version": SCHEMA_VERSION, "rules": [], "tied_keys": None},
        {"schema_version": SCHEMA_VERSION, "rules": [], "dropped_keys": None},
        {
            "schema_version": SCHEMA_VERSION,
            "rules": [{"source_keys": [], "target_keys": ["b"], "ops": []}],
        },
        {
            "schema_version": SCHEMA_VERSION,
            "rules": [{"source_keys": ["a"], "target_keys": ["b"]}],
        },
        {
            "schema_version": SCHEMA_VERSION,
            "rules": [
                {
                    "source_keys": ["a"],
                    "target_keys": ["b"],
                    "ops": [],
                    "sharding": None,
                }
            ],
        },
        {
            "schema_version": SCHEMA_VERSION,
            "rules": [
                {"source_keys": ["a"], "target_keys": ["b"], "ops": [], "extra": 1}
            ],
        },
        _op_m({"unknown_op": {}}),
        _op_m({"scale": {"factor": 0}}),
        _op_m({"scale": {"factor": True}}),
        _op_m({"scale": {"factor": float("nan")}}),
        _op_m({"scale": {"factor": float("inf")}}),
        _op_m({"scale": {"factor": -float("inf")}}),
        _op_m({"reshape": {"src_shape": [2, 3], "dst_shape": [2, 4]}}),
        _op_m({"reshape": {"src_shape": [-1, 3], "dst_shape": [2, 3]}}),
        _op_m({"transpose": {"axes": [0, 0]}}),
        _op_m({"pad": {"axis": 0, "sizes": [1]}}),
        _op_m({"pad": {"axis": 0, "sizes": [-1, 2]}}),
        _op_m({"cast": {"src_dtype": "float32", "dst_dtype": "int999"}}),
        _op_m({"repeat": {"axis": 0, "times": 0}}),
        _op_m({"concat": {"axis": 0, "sizes": [0, 2]}}),
        _op_m({"stack": {"axis": 0, "extra": 1}}),
        _op_m({"slice": {"axis": 0, "sizes": [0, 1]}}),
        _op_m({"mean_pool": {"axis": 0, "times": 2}}),
        _m(
            [
                {"source_keys": ["a"], "target_keys": ["b"], "ops": []},
                {"source_keys": ["c"], "target_keys": ["b"], "ops": []},
            ]
        ),
        _m([{"source_keys": ["__tmp__:x"], "target_keys": ["b"], "ops": []}]),
        _m([{"source_keys": ["a"], "target_keys": ["__tmp__:dangling"], "ops": []}]),
        # Empty / bare __tmp__: keys and reserved namespace checks
        _m([{"source_keys": [""], "target_keys": ["b"], "ops": []}]),
        _m([{"source_keys": ["a"], "target_keys": [""], "ops": []}]),
        _m([{"source_keys": ["__tmp__:"], "target_keys": ["b"], "ops": []}]),
        _m([{"source_keys": ["a"], "target_keys": ["__tmp__:"], "ops": []}]),
        _m([], tied_keys=[["__tmp__:a", "b"]]),
        _m([], tied_keys=[["a", "__tmp__:b"]]),
        _m([], tied_keys=[["", "b"]]),
        _m([], dropped_keys=["__tmp__:x"]),
        _m([], dropped_keys=[""]),
        # Linear single-use __tmp__:* consumption (no fan-out or duplicate read)
        _m(
            [
                {"source_keys": ["a"], "target_keys": ["__tmp__:t"], "ops": []},
                {"source_keys": ["__tmp__:t"], "target_keys": ["b"], "ops": []},
                {"source_keys": ["__tmp__:t"], "target_keys": ["c"], "ops": []},
            ]
        ),
        _m(
            [
                {"source_keys": ["a"], "target_keys": ["__tmp__:t"], "ops": []},
                {
                    "source_keys": ["__tmp__:t", "__tmp__:t"],
                    "target_keys": ["b"],
                    "ops": [{"concat": {"axis": 0, "sizes": [2, 2]}}],
                },
            ]
        ),
        # Mixed real + __tmp__:* targets and sharding on temporary rules
        _m(
            [
                {
                    "source_keys": ["a"],
                    "target_keys": ["real", "__tmp__:t"],
                    "ops": [{"split": {"axis": 0, "sizes": [2, 2]}}],
                },
                {"source_keys": ["__tmp__:t"], "target_keys": ["b"], "ops": []},
            ]
        ),
        _m(
            [
                {
                    "source_keys": ["a"],
                    "target_keys": ["__tmp__:t"],
                    "ops": [],
                    "sharding": ["tp", None],
                },
                {"source_keys": ["__tmp__:t"], "target_keys": ["b"], "ops": []},
            ]
        ),
        # Invalid default_float_dtype
        {"schema_version": SCHEMA_VERSION, "rules": [], "default_float_dtype": "int32"},
        {
            "schema_version": SCHEMA_VERSION,
            "rules": [],
            "default_float_dtype": "unknown",
        },
        {"schema_version": SCHEMA_VERSION, "rules": [], "default_float_dtype": 123},
    ],
)
def test_validate_manifest_rejects_invalid_schemas(bad: Any) -> None:
    with pytest.raises(ValueError, match=r".+"):
        validate_manifest(bad)


def test_passthrough_default_float_dtype_batched_concat_split_and_tmp_isolation() -> (
    None
):
    """Verify Protocol Doc pass-through, default_float_dtype, batched ops, and tmp."""
    from vllm_torchtpu.weight_sync.weight_installer import extract_sharding_map

    # 1. Batched concat (4 -> 2) and batched split (2 -> 4) round-trip cleanly.
    a0, a1 = torch.randn(2, 3), torch.randn(4, 3)
    b0, b1 = torch.randn(2, 3), torch.randn(4, 3)
    m_batched = _m(
        [
            {
                "source_keys": ["a0", "a1", "b0", "b1"],
                "target_keys": ["ab0", "ab1"],
                "ops": [{"concat": {"axis": 0, "sizes": [2, 4]}}],
            }
        ]
    )
    dst_b, _ = _round_trip(m_batched, {"a0": a0, "a1": a1, "b0": b0, "b1": b1})
    assert torch.equal(dst_b["ab0"], torch.cat([a0, a1], dim=0))
    assert torch.equal(dst_b["ab1"], torch.cat([b0, b1], dim=0))

    # 2. Unlisted-key pass-through + default_float_dtype (never casts __tmp__:*
    #    intermediates, non-floating tensors, or rules with explicit cast).
    x_fp32 = torch.randn(4, dtype=torch.float32)
    extra_fp32 = torch.randn(4, dtype=torch.float32)
    extra_int = torch.arange(4, dtype=torch.int64)
    y_fp32 = torch.randn(4, dtype=torch.float32)
    m_dfd = {
        "schema_version": SCHEMA_VERSION,
        "default_float_dtype": "bfloat16",
        "rules": [
            {"source_keys": ["x"], "target_keys": ["__tmp__:x"], "ops": []},
            {
                "source_keys": ["__tmp__:x"],
                "target_keys": ["x_kept_fp32"],
                "ops": [{"cast": {"src_dtype": "float32", "dst_dtype": "float32"}}],
            },
            {"source_keys": ["y"], "target_keys": ["y_out"], "ops": []},
        ],
    }
    out_dfd = execute_manifest(
        m_dfd,
        {"x": x_fp32, "y": y_fp32, "extra_f": extra_fp32, "extra_i": extra_int},
    )
    assert out_dfd["x_kept_fp32"].dtype == torch.float32
    assert out_dfd["y_out"].dtype == torch.bfloat16
    assert out_dfd["extra_f"].dtype == torch.bfloat16
    assert out_dfd["extra_i"].dtype == torch.int64
    assert torch.equal(out_dfd["extra_i"], extra_int)

    # 3. extract_sharding_map skips __tmp__:* targets.
    smap = extract_sharding_map(validate_manifest(m_dfd))
    assert "__tmp__:x" not in smap
    assert set(smap) == {"x_kept_fp32", "y_out"}

    # 4. src_weights using __tmp__:* prefix fails fast.
    with pytest.raises(ValueError, match="__tmp__:"):
        execute_manifest(_m([]), {"__tmp__:bad": x_fp32})

    # 5. invert_manifest validates its output (rejects non-invertible fan-out).
    m_fanout = _m(
        [
            {"source_keys": ["x"], "target_keys": ["a"], "ops": []},
            {"source_keys": ["x"], "target_keys": ["b"], "ops": []},
        ]
    )
    with pytest.raises(ValueError, match="duplicate target key"):
        invert_manifest(m_fanout)

    # 6. Bare "__tmp__:" key is rejected even when produced then consumed.
    m_bare_tmp = _m(
        [
            {"source_keys": ["a"], "target_keys": ["__tmp__:"], "ops": []},
            {"source_keys": ["__tmp__:"], "target_keys": ["b"], "ops": []},
        ]
    )
    with pytest.raises(ValueError, match="invalid manifest key"):
        validate_manifest(m_bare_tmp)

    # 7. tied_keys overwrites an existing target in out, and tied_dst in
    # src_weights does not pass through when src_k is dropped.
    m_tied_overwrite = _m(
        [
            {"source_keys": ["a_src"], "target_keys": ["a"], "ops": []},
            {"source_keys": ["b_src"], "target_keys": ["b"], "ops": []},
        ],
        tied_keys=[["a", "b"]],
    )
    a_val = torch.ones(2, 2, dtype=torch.float32)
    b_val = torch.full((2, 2), 9.0, dtype=torch.float32)
    out_tied = execute_manifest(m_tied_overwrite, {"a_src": a_val, "b_src": b_val})
    assert torch.equal(out_tied["b"], a_val)

    m_tied_dropped = _m([], tied_keys=[["a", "b"]], dropped_keys=["a"])
    out_dropped = execute_manifest(m_tied_dropped, {"a": a_val, "b": b_val})
    assert "a" not in out_dropped and "b" not in out_dropped


def test_runtime_mismatches_raise_errors() -> None:
    t = torch.zeros(4, 4, dtype=torch.float32)
    with pytest.raises(KeyError, match="missing source weight"):
        execute_manifest(_op_m({"scale": {"factor": 2.0}}), {})
    with pytest.raises(ValueError, match="reshape"):
        execute_manifest(
            _op_m({"reshape": {"src_shape": [2, 8], "dst_shape": [16]}}), {"a": t}
        )
    with pytest.raises(ValueError, match="cast"):
        execute_manifest(
            _op_m({"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}), {"a": t}
        )
    with pytest.raises(ValueError, match="concat"):
        execute_manifest(
            _op_m({"concat": {"axis": 0, "sizes": [2, 4]}}, ["a", "b"], ["c"]),
            {"a": t, "b": t},
        )
    with pytest.raises(ValueError, match="multiple of"):
        execute_manifest(
            _op_m({"concat": {"axis": 0, "sizes": [4, 4]}}, ["a", "b", "c"], ["d"]),
            {"a": t, "b": t, "c": t},
        )
    with pytest.raises(ValueError, match="rank"):
        execute_manifest(
            _op_m({"concat": {"axis": 0, "sizes": [4, 4]}}, ["a", "b"], ["c"]),
            {"a": t, "b": torch.zeros(4, dtype=torch.float32)},
        )
    with pytest.raises(ValueError, match="axis"):
        execute_manifest(_op_m({"pad": {"axis": 5, "sizes": [0, 1]}}), {"a": t})


def test_weight_sync_package_has_zero_jax_imports() -> None:
    pkg_dir = (
        Path(__file__).resolve().parents[2] / "src" / "vllm_torchtpu" / "weight_sync"
    )
    py_files = list(pkg_dir.glob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("jax") for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("jax")


def test_stage_and_from_hf_reject_mismatched_stripes() -> None:
    """Foreign manifest stripes (e.g. TP=2 vs TP=4) fail fast despite equal shapes."""
    from vllm_torchtpu.weight_sync.weight_installer import (
        ShardingCoords,
        stage_converted_weights,
    )

    m = _m(
        [
            {
                "source_keys": ["qkv"],
                "target_keys": ["qkv"],
                "ops": [],
                "sharding": ["tp", None],
            }
        ],
        stripes={"tp_size": 2, "ep_size": 2, "moe_tp_size": 1},
    )
    model = torch.nn.Module()
    model.register_parameter("qkv", torch.nn.Parameter(torch.zeros(2, 4)))
    global_t = torch.arange(32, dtype=torch.float32).reshape(8, 4)

    with pytest.raises(ValueError, match="tp_size=2.*world_size=4"):
        stage_converted_weights(
            model,
            {"qkv": global_t},
            json.dumps(m),
            ShardingCoords(tp_rank=1, tp_size=4, ep_size=2, moe_tp_size=1),
        )
    with pytest.raises(ValueError, match="ep_size=2.*world_size=4"):
        stage_converted_weights(
            model,
            {"qkv": global_t},
            json.dumps(m),
            ShardingCoords(tp_rank=0, tp_size=2, ep_size=4, moe_tp_size=1),
        )
    with pytest.raises(ValueError, match="moe_tp_size=1.*world_size=2"):
        stage_converted_weights(
            model,
            {"qkv": global_t},
            json.dumps(m),
            ShardingCoords(tp_rank=0, tp_size=2, ep_size=2, moe_tp_size=2),
        )
    with pytest.raises(ValueError, match="tp_size=2.*world_size=4"):
        from_hf(json.dumps(m), {"qkv": global_t}, mesh={"tp": (1, 4)})

    # Matching stripes succeed.
    model_tp2 = torch.nn.Module()
    model_tp2.register_parameter("qkv", torch.nn.Parameter(torch.zeros(4, 4)))
    staged = stage_converted_weights(
        model_tp2,
        {"qkv": global_t},
        json.dumps(m),
        ShardingCoords(tp_rank=1, tp_size=2, ep_size=2, moe_tp_size=1),
    )
    assert len(staged) == 1 and torch.equal(staged[0][1], global_t[4:])


def test_resolve_sharding_coords_requires_ep_group_under_ep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    from vllm_torchtpu.weight_sync.weight_installer import resolve_sharding_coords

    fake_utils = SimpleNamespace(
        get_dp_size=lambda pc: int(pc.data_parallel_size),
        ep_rank=lambda *, dp_rank, tp_rank, tp_size: dp_rank * tp_size + tp_rank,
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.utils", fake_utils)
    pc = SimpleNamespace(enable_expert_parallel=True, data_parallel_size=1)
    with pytest.raises(ValueError, match="ep_group is required"):
        resolve_sharding_coords(parallel_config=pc, tp_rank=0, tp_size=2, ep_group=None)


def test_tied_keys_dedup_canonical_order_and_mismatch() -> None:
    from vllm_torchtpu.weight_sync.weight_installer import (
        ShardingCoords,
        extract_sharding_map,
        slice_tensor_for_shard,
        stage_converted_weights,
    )

    model = torch.nn.Module()
    shared = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    model.a = shared
    model.b = shared
    m = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "expert_axis_grouped": False,
            "stripes": {},
            "tied_keys": [["a", "b"]],
            "dropped_keys": [],
            "rules": [
                {
                    "source_keys": ["a"],
                    "target_keys": ["a"],
                    "ops": [],
                    "sharding": [None, None],
                }
            ],
        }
    )
    t1 = torch.ones(4, 4, dtype=torch.bfloat16)
    staged = stage_converted_weights(
        model, {"a": t1, "b": t1.clone()}, m, ShardingCoords()
    )
    assert len(staged) == 1 and torch.equal(staged[0][1], t1)

    with pytest.raises(ValueError, match="Tied parameter"):
        stage_converted_weights(model, {"a": t1, "b": t1 * 2}, m, ShardingCoords())

    smap = extract_sharding_map(json.loads(m))
    assert smap["a"] == [None, None]
    assert smap["b"] == [None, None]
    assert torch.equal(
        slice_tensor_for_shard("a", t1, [None, None], ShardingCoords()), t1
    )


def test_install_converted_weights_from_safetensors_and_per_param_sync(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from safetensors.torch import save_file

    from vllm_torchtpu.weight_sync.weight_installer import (
        ShardingCoords,
        install_converted_weights,
    )

    m = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "expert_axis_grouped": False,
            "stripes": {},
            "tied_keys": [],
            "dropped_keys": [],
            "rules": [
                {
                    "source_keys": ["w1"],
                    "target_keys": ["w1"],
                    "ops": [],
                    "sharding": [None, None],
                },
                {
                    "source_keys": ["w2"],
                    "target_keys": ["w2"],
                    "ops": [],
                    "sharding": [None, None],
                },
            ],
        }
    )
    w1 = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    w2 = torch.arange(16, 32, dtype=torch.bfloat16).reshape(4, 4)
    path = tmp_path / "weights.safetensors"
    save_file({"w1": w1, "w2": w2}, str(path))

    # CPU file-path install preserves buffer identity and does not sync TPU.
    model = torch.nn.Module()
    model.w1 = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    model.w2 = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    ptrs = (model.w1.data.data_ptr(), model.w2.data.data_ptr())
    install_converted_weights(model, path, m, ShardingCoords())
    assert (model.w1.data.data_ptr(), model.w2.data.data_ptr()) == ptrs
    assert torch.equal(model.w1.data, w1) and torch.equal(model.w2.data, w2)

    # TPU destination parameters synchronize once per parameter inside the loop.
    import vllm_torchtpu

    events: list[str] = []
    p1_data = MagicMock(spec=torch.Tensor)
    p1_data.device = SimpleNamespace(type="tpu")
    p2_data = MagicMock(spec=torch.Tensor)
    p2_data.device = SimpleNamespace(type="tpu")
    p1_data.copy_.side_effect = lambda _src: events.append("copy:p1")
    p2_data.copy_.side_effect = lambda _src: events.append("copy:p2")

    def _record_sync(tensors: list[Any], *, wait: bool = False) -> None:
        assert wait is True
        assert len(tensors) == 1
        tag = "p1" if tensors[0] is p1_data else "p2"
        events.append(f"sync:{tag}")

    fake_sync = MagicMock(side_effect=_record_sync)
    fake_utils = SimpleNamespace(synchronize_tensors=fake_sync)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.utils", fake_utils)
    monkeypatch.setattr(vllm_torchtpu, "utils", fake_utils, raising=False)
    fake_staged = [
        (SimpleNamespace(data=p1_data), w1.t()),
        (SimpleNamespace(data=p2_data), w2),
    ]
    monkeypatch.setattr(
        "vllm_torchtpu.weight_sync.weight_installer.stage_converted_weights",
        lambda *_args, **_kwargs: fake_staged,
    )
    install_converted_weights(model, str(path), m, ShardingCoords())
    assert p1_data.copy_.call_args.args[0].is_contiguous()
    assert events == ["copy:p1", "sync:p1", "copy:p2", "sync:p2"]
