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
"""TPU_MLA_DECODE_VMEM_CAP, passed to the kernel as
`sparse_ragged_paged_attention(decode_vmem_cap=...)`: with it on, the plain
decode attention call (no send layout, no fused exchange, no out_vmem) of
exactly DECODE_VMEM_CAP_TOKENS tokens caps its scoped VMEM as the send-layout
call does with `send_vmem_cap`, and keeps its array operands in HBM. With it
off, at other token counts, and for every other kind of call, the call is
unchanged. The kernel body is the same either way.

Checked on CPU by lowering `sparse_ragged_paged_attention` for TPU (no device)
and reading the MLA call's tpu_custom_call backend config. The SparseCore
gather, a separate call that cannot be lowered off-TPU, is replaced by zero
buffers of its output shapes; the MLA call only reads them.
"""

import json
import re

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla

HEADS = 64
FLAG = "TPU_MLA_DECODE_VMEM_CAP"
PLACEMENT = ("input_memory_space_colors", "output_memory_space_colors")
# Lowering off-device has to name the target TPU (Pallas queries its geometry).
TPU7X = jax.sharding.AbstractMesh(
    (1,),
    ("x",),
    abstract_device=jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    ),
)
# The plain decode call: output and lse returned, one chunk, no send layout.
PLAIN = dict(topk=1024, topk_cap=256, batch=16, gather_and_attention_chunk_size=128)
# As served on 4-chip DCP8: the lse comes in as an operand (aliased to output
# 1) and the live-group gather adds two live-view KV operands.
SERVED = dict(PLAIN, lse_in_kernel=False, mixed_live_gather=True, mixed_fused_prep=True)
# The 32-token send-layout call (TPU_MLA_SEND_LAYOUT_VMEM_CAP's).
SEND_32 = dict(
    tokens=32,
    topk=2048,
    topk_cap=512,
    batch=8,
    fused_window_prep=True,
    decode_row_widths=(128, 256, 384),
    send_world=8,
)


def _stub_gather(
    cache_kv_nope, cache_kv_rope, indices, *, out_size, kv_write=None, **kwargs
):
    per_row = sparse_mla.native_sc_gather.ROPE_PACKING * (
        2 if kwargs.get("packed_out") else 1
    )
    out = (
        jnp.zeros((out_size, 128), jnp.uint32),
        jnp.zeros((out_size // per_row, 128), jnp.uint32),
    )
    return out + ((cache_kv_nope, cache_kv_rope) if kv_write is not None else ())


def _mla_call(
    monkeypatch,
    on,
    *,
    tokens,
    topk,
    topk_cap,
    batch,
    send_on=False,
    many=False,
    **kwargs,
):
    """(kernel name, backend config) of the one MLA call in the lowered module,
    or a list of them for every MLA call with `many`."""
    monkeypatch.setattr(
        sparse_mla.native_sc_gather, "dsa_gather_native_sc", _stub_gather
    )
    # Both caps are static arguments; drop traces made under the other values.
    jax.clear_caches()
    sds = jax.ShapeDtypeStruct
    with jax.sharding.use_abstract_mesh(TPU7X):
        lowered = sparse_mla.sparse_ragged_paged_attention.trace(
            sds((tokens, HEADS, 512), jnp.bfloat16),
            sds((256, 64, 128), jnp.uint32),  # NOPE cache [pages, page_size, 128]
            sds((256, 16, 128), jnp.uint32),  # ROPE cache [pages, page_size / 4, 128]
            sds((tokens, topk), jnp.int32),
            sds((tokens * 4,), jnp.int32),
            sds((tokens + 1,), jnp.int32),
            sds((3,), jnp.int32),
            q_pe=sds((tokens, HEADS, sparse_mla.Q_ROPE_HEAD_DIM), jnp.bfloat16),
            q_rope_table=sds((tokens, 2, 128), jnp.float32),
            attention_kernel_batch_size=batch,
            return_lse=True,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            topk_cap=topk_cap,
            is_dcp_mode=True,
            lse_lane_dense=True,
            lse_mask_empty=True,
            decode_body_levers=sparse_mla.DECODE_BODY_DEFAULT,
            decode_vmem_cap=on,
            send_vmem_cap=send_on,
            **{"lse_in_kernel": True, **kwargs},
        ).lower(lowering_platforms=("tpu",))
    # MLIR prints the JSON's quotes as \22; the config has no other escapes.
    calls = [
        (m.group(2), json.loads(m.group(1).replace("\\22", '"')))
        for line in lowered.as_text().splitlines()
        if (
            m := re.search(
                r'backend_config = "(.*?)".*kernel_name = "(MLA-[^"]*)"', line
            )
        )
    ]
    if not many:
        assert len(calls) == 1, [name for name, _ in calls]
        return calls[0]
    return calls


def _default_unpinned(config):
    assert config["scoped_memory_configs"] == [
        {"memory_space": 1, "offset": 0, "size": sparse_mla.DEFAULT_VMEM_LIMIT_BYTES}
    ]
    assert not set(PLACEMENT) & set(config["custom_call_config"])


@pytest.mark.parametrize("tokens", [80, 96])
def test_plain_call_off_keeps_default(monkeypatch, tokens):
    _, config = _mla_call(monkeypatch, False, tokens=tokens, **PLAIN)
    _default_unpinned(config)


@pytest.mark.parametrize("tokens", [80])
def test_plain_call_on_caps_vmem_and_pins_hbm(monkeypatch, tokens):
    name, config = _mla_call(monkeypatch, True, tokens=tokens, **PLAIN)
    assert "-xa2a" not in name and "-ov" not in name, name
    assert config["scoped_memory_configs"] == [
        {"memory_space": 1, "offset": 0, "size": 32 * 1024 * 1024}
    ]
    call = config["custom_call_config"]
    # Operands 0-3 are the grid bound and the scalar prefetches; 4-8 are q, the
    # NOPE and ROPE KV, q_pe and the q rope table: all in HBM (color 0).
    assert call["input_memory_space_colors"] == [
        {"operand_index": i, "color": 0} for i in range(4, 9)
    ]
    # The attention output is aliased to q, so it follows q into HBM.
    assert call["output_memory_space_colors"] == [{"color": 0, "shape_index": [0]}]


@pytest.mark.parametrize("tokens,shape", [(80, PLAIN), (80, SERVED)])
def test_decode_flag_changes_placement_only(monkeypatch, tokens, shape):
    _, off = _mla_call(monkeypatch, False, tokens=tokens, **shape)
    _, on = _mla_call(monkeypatch, True, tokens=tokens, **shape)
    for config in (off, on):
        config.pop("scoped_memory_configs")
        for key in PLACEMENT:
            config["custom_call_config"].pop(key, None)
    # Everything else, the serialized kernel body included, is the same.
    assert on == off


@pytest.mark.parametrize("tokens", [80])
def test_served_shape_call_pins_lse_and_both_outputs(monkeypatch, tokens):
    _, config = _mla_call(monkeypatch, True, tokens=tokens, **SERVED)
    assert config["scoped_memory_configs"][0]["size"] == 32 * 1024 * 1024
    call = config["custom_call_config"]
    # Operands 0-4 are the grid bound and the scalar prefetches; 5-12 are q, the
    # NOPE and ROPE KV, q_pe, the rope table, the two live-view KV and the lse.
    assert call["input_memory_space_colors"] == [
        {"operand_index": i, "color": 0} for i in range(5, 13)
    ]
    # Output 0 aliases q and output 1 the lse operand: both follow into HBM.
    assert call["output_memory_space_colors"] == [
        {"color": 0, "shape_index": [0]},
        {"color": 0, "shape_index": [1]},
    ]


@pytest.mark.parametrize("tokens", [64, 96, 112, 128])
def test_plain_call_of_other_token_counts_untouched(monkeypatch, tokens):
    assert tokens not in sparse_mla.DECODE_VMEM_CAP_TOKENS
    _, config = _mla_call(monkeypatch, True, tokens=tokens, **PLAIN)
    _default_unpinned(config)


def test_token_set_is_the_80_token_bucket():
    assert sparse_mla.DECODE_VMEM_CAP_TOKENS == (80,)


def test_served_shape_96_token_call_untouched(monkeypatch):
    # 96 is out of the set: the served 96-token call keeps the default limit
    # and placement with the flag on.
    _, config = _mla_call(monkeypatch, True, tokens=96, **SERVED)
    _default_unpinned(config)


@pytest.mark.parametrize(
    "tokens,extra",
    [
        (160, dict(gather_and_attention_chunk_size=80)),
        (192, dict(gather_and_attention_chunk_size=96)),
        (192, dict(gather_and_attention_chunk_size=96, out_pieces=2)),
    ],
)
def test_chunks_and_pieces_of_a_larger_call_untouched(monkeypatch, tokens, extra):
    # Chunks get the whole q, and out_pieces of 96 rows are not plain decode
    # calls of 96 tokens: no call of the program takes the cap.
    calls = _mla_call(monkeypatch, True, tokens=tokens, many=True, **{**PLAIN, **extra})
    assert len(calls) == 2, [name for name, _ in calls]
    for _, config in calls:
        _default_unpinned(config)


@pytest.mark.parametrize("send_on", [False, True])
def test_send_layout_call_ignores_the_decode_flag(monkeypatch, send_on):
    # The send-layout call has its own flag; this one leaves it as it is, with
    # the send-layout flag off or on.
    name, off = _mla_call(monkeypatch, False, send_on=send_on, **SEND_32)
    _, on = _mla_call(monkeypatch, True, send_on=send_on, **SEND_32)
    assert "-xa2a" not in name and "-ov" not in name, name
    assert on == off
    if not send_on:
        _default_unpinned(on)


def test_out_vmem_call_ignores_the_decode_flag(monkeypatch):
    # The 64-token -ov call (out_vmem) keeps its own 32 MiB limit and VMEM
    # outputs with the flag on.
    ov = dict(
        tokens=64,
        topk=2048,
        topk_cap=512,
        batch=16,
        gather_and_attention_chunk_size=64,
        lse_in_kernel=False,
        out_vmem=32 * 1024 * 1024,
    )
    name, off = _mla_call(monkeypatch, False, **ov)
    _, on = _mla_call(monkeypatch, True, **ov)
    assert name.endswith("-ov"), name
    assert on == off


def _exchange_call(monkeypatch, on):
    """The 16-token fused-exchange (-xa2a) call with the gathered KV pinned at
    32 MiB, as served: sparse_attention_chunk on pre-gathered KV inside a
    shard_map over the (dcp_lane 2, dcp 8) mesh."""
    jax.clear_caches()
    tokens, cap_rows, topk, world = 16, 512, 2048, 8
    windows = topk // cap_rows
    mesh = jax.sharding.AbstractMesh(
        (2, world),
        ("dcp_lane", "dcp"),
        abstract_device=TPU7X.abstract_device,
    )
    spec = jax.sharding.PartitionSpec(("dcp_lane", "dcp"))
    n = 2 * world
    shapes = (
        ((n, tokens, HEADS, 512), jnp.bfloat16),
        ((n, tokens, HEADS, sparse_mla.Q_ROPE_HEAD_DIM), jnp.bfloat16),
        ((n, tokens, 2, 128), jnp.float32),
        ((n, windows * tokens, cap_rows, 128), jnp.uint32),
        ((n, windows * tokens, cap_rows // 4, 128), jnp.uint32),
        ((n, tokens), jnp.int32),
        ((n,), jnp.int32),
        ((n,), jnp.int32),
    )

    def body(q, q_pe, tab, nope, rope, kv_lens, rank, lane):
        q, q_pe, tab, nope, rope, kv_lens = (
            a[0] for a in (q, q_pe, tab, nope, rope, kv_lens)
        )
        out = sparse_mla.sparse_attention_chunk(
            q,
            nope,
            rope,
            kv_lens,
            None,
            None,
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(tokens),
            sm_scale=1 / 24,
            k_scale=0.1,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            small_chunk_tokens=0,
            attention_kernel_batch_size=tokens,
            topk_cap=cap_rows,
            topk_override=topk,
            is_dcp_mode=True,
            q_pe=q_pe,
            lse_lane_dense=True,
            lse_mask_empty=True,
            row_widths=(128, 256, 384),
            row_levers=sparse_mla.DECODE_BODY_DEFAULT,
            q_rope_table=tab,
            lse_fill=True,
            send_world=world,
            pre_gathered=(nope, rope, None),
            send_exchange=("dcp", "dcp_lane", 32 * 1024 * 1024, ("kv",)),
            send_peer=jnp.stack([rank[0], lane[0]]),
            decode_vmem_cap=on,
        )
        return out[1][None]

    fn = jax.shard_map(
        body, mesh=mesh, in_specs=(spec,) * len(shapes), out_specs=spec, check_vma=False
    )
    sharding = jax.sharding.NamedSharding(mesh, spec)
    with jax.sharding.use_abstract_mesh(mesh):
        lowered = (
            jax.jit(fn)
            .trace(*(jax.ShapeDtypeStruct(s, d, sharding=sharding) for s, d in shapes))
            .lower(lowering_platforms=("tpu",))
        )
    calls = [
        json.loads(m.group(1).replace("\\22", '"'))
        for line in lowered.as_text().splitlines()
        if (m := re.search(r'backend_config = "(.*?)".*kernel_name = "MLA-', line))
    ]
    assert len(calls) == 1
    return calls[0]


def test_fused_exchange_call_ignores_the_decode_flag(monkeypatch):
    assert _exchange_call(monkeypatch, True) == _exchange_call(monkeypatch, False)


def test_flag_is_in_the_compile_key(monkeypatch):
    # Every registered env var not in _TPU_COMPILE_ENV_IGNORED is a compile-key
    # factor, so the flag's two values compile into separate caches.
    from vllm_torchtpu.compilation import tpu_compiler

    assert FLAG not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv(FLAG, "0")
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv(FLAG, "1")
    on = tpu_compiler._tpu_compile_env_factors()
    assert (off[FLAG], on[FLAG]) == (False, True)
    assert on != off


def test_attention_layer_passes_the_flag(monkeypatch):
    # The DCP attention layer hands the env value to the kernel at trace time,
    # as it does TPU_MLA_SEND_LAYOUT_VMEM_CAP.
    import inspect

    from vllm_torchtpu.layers.core import attention_interface

    src = inspect.getsource(attention_interface)
    assert "decode_vmem_cap=envs.TPU_MLA_DECODE_VMEM_CAP" in src
    monkeypatch.setenv(FLAG, "1")
    from vllm_torchtpu import envs

    assert envs.TPU_MLA_DECODE_VMEM_CAP is True
    monkeypatch.setenv(FLAG, "0")
    assert envs.TPU_MLA_DECODE_VMEM_CAP is False


# On a TPU: the capped 80-token call compiles and returns the same bits.
# Top-k 2048 and cap 512 as served: the SparseCore gather needs its row count
# (tokens x top-k) to be a multiple of 32,768.
_TPU_TOKENS, _TPU_TOPK, _TPU_CAP, _TPU_BATCH = 80, 2048, 512, 16
_PAGE_SIZE, _CACHE_TOKENS, _K_SCALE, _SM_SCALE = 256, 8192, 0.75, 0.125


def _require_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore-layout sparse MLA needs a TPU")


def _tpu_problem(seed):
    """One DCP rank's plain 80-token decode call (4 tokens per request), with
    an empty row and an overflowing row among the top-k counts."""
    import numpy as np

    from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout

    rng = np.random.default_rng(seed)
    pages = _CACHE_TOKENS // _PAGE_SIZE

    def quantized(dim):
        values = rng.random((pages, _PAGE_SIZE, dim), dtype=np.float32) * 2 - 1
        fp8 = jnp.asarray(values / _K_SCALE).astype(jnp.float8_e4m3fn)
        return np.asarray(jax.lax.bitcast_convert_type(fp8, jnp.uint8))

    nope = quantized(512).reshape(pages, _PAGE_SIZE, 4, 128)
    rope = np.pad(quantized(64), ((0, 0), (0, 0), (0, 64)))
    rope = rope.reshape(pages, _PAGE_SIZE // 4, 4, 128)
    counts = np.clip(
        rng.normal(_TPU_CAP // 2, _TPU_CAP // 6, size=_TPU_TOKENS), 0, _TPU_CAP
    ).astype(int)
    counts[3], counts[5] = 0, _TPU_CAP + 188
    physical = np.stack(
        [
            rng.choice(_CACHE_TOKENS, size=_TPU_TOPK, replace=False)
            for _ in range(_TPU_TOKENS)
        ]
    )
    page_table = rng.permutation(pages).astype(np.int32)
    inverse = np.argsort(page_table)
    logical = inverse[physical // _PAGE_SIZE] * _PAGE_SIZE + physical % _PAGE_SIZE
    live = np.arange(_TPU_TOPK)[None, :] < counts[:, None]
    seqs = _TPU_TOKENS // 4
    angle = rng.uniform(0, 2 * np.pi, size=(_TPU_TOKENS, 32)).astype(np.float32)
    cos, sin = np.cos(angle), np.sin(angle)
    table = np.stack([np.tile(cos, 4), np.concatenate([-sin, sin, -sin, sin], 1)], 1)
    return (
        jnp.asarray(rng.normal(size=(_TPU_TOKENS, HEADS, 512)), jnp.bfloat16),
        jnp.asarray(native_sc_cache_layout.pack_nope(nope)),
        jnp.asarray(native_sc_cache_layout.pack_rope_banded(rope)),
        jnp.asarray(np.where(live, logical, -1).astype(np.int32)),
        jnp.asarray(np.tile(page_table, seqs)),
        jnp.asarray(np.arange(seqs + 1) * 4, jnp.int32),
        jnp.array([seqs, seqs, seqs], jnp.int32),
        jnp.asarray(
            rng.normal(size=(_TPU_TOKENS, HEADS, sparse_mla.Q_ROPE_HEAD_DIM)),
            jnp.bfloat16,
        ),
        jnp.asarray(table, jnp.float32),
    )


def _tpu_attention(*arrays, decode_vmem_cap):
    ql_nope, nope, rope, topk, block_tables, cu_q_lens, distribution, q_pe, table = (
        arrays
    )
    return sparse_mla.sparse_ragged_paged_attention(
        ql_nope,
        nope,
        rope,
        topk,
        block_tables,
        cu_q_lens,
        distribution,
        sm_scale=_SM_SCALE,
        k_scale=_K_SCALE,
        return_lse=True,
        cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
        attention_kernel_batch_size=_TPU_BATCH,
        topk_cap=_TPU_CAP,
        q_pe=q_pe,
        q_rope_table=table,
        lse_lane_dense=True,
        lse_mask_empty=True,
        lse_in_kernel=True,
        is_dcp_mode=True,
        fused_window_prep=True,
        decode_row_widths=(128, 256, 384),
        decode_body_levers=sparse_mla.DECODE_BODY_DEFAULT,
        decode_vmem_cap=decode_vmem_cap,
    )


def _tpu_bits(decode_vmem_cap, arrays):
    import numpy as np

    out = jax.block_until_ready(
        _tpu_attention(*arrays, decode_vmem_cap=decode_vmem_cap)
    )
    # Raw bytes of every output (bf16 / f32 alike); the lse may come back strided.
    leaves = jax.tree.leaves(out)
    return [np.ascontiguousarray(np.asarray(x)).view(np.uint8) for x in leaves]


@pytest.mark.tpu_test
def test_capped_80_token_call_bit_identical_on_tpu():
    import numpy as np

    _require_tpu()
    arrays = _tpu_problem(seed=80)
    off = _tpu_bits(False, arrays)
    off_again = _tpu_bits(False, arrays)
    on = _tpu_bits(True, arrays)
    assert len(on) == len(off) == len(off_again) == 2  # output and lse
    for a, b in zip(off_again, off):
        assert np.array_equal(a, b), "two cap-off runs differ: no baseline"
    for a, b in zip(on, off):
        assert np.array_equal(a, b)


@pytest.mark.tpu_test
def test_switch_pins_the_80_token_call_and_sets_its_limit_on_tpu():
    _require_tpu()
    arrays = _tpu_problem(seed=81)

    def config(decode_vmem_cap):
        text = (
            jax.jit(_tpu_attention, static_argnames=("decode_vmem_cap",))
            .lower(*arrays, decode_vmem_cap=decode_vmem_cap)
            .as_text()
        )
        configs = [
            json.loads(m.group(1).replace("\\22", '"'))
            for line in text.splitlines()
            if (m := re.search(r'backend_config = "(.*?)".*kernel_name = "MLA-', line))
        ]
        assert configs
        return configs

    # This 80-token call lowers to two attention calls (chunks of the one call,
    # each with the whole 80-token q), so both take the cap and the pins.
    on, off = config(True), config(False)
    assert len(on) == len(off) == 2, (len(on), len(off))
    for c in on:
        assert "input_memory_space_colors" in c["custom_call_config"]
        size = c["scoped_memory_configs"][0]["size"]
        assert size == sparse_mla.SEND_LAYOUT_VMEM_LIMIT_BYTES
    for c in off:
        assert "input_memory_space_colors" not in c["custom_call_config"]
        size = c["scoped_memory_configs"][0]["size"]
        assert size == sparse_mla.DEFAULT_VMEM_LIMIT_BYTES
