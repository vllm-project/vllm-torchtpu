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
"""Wiring of the GDN decode paths: the keyword each path's op passes (shared
features `decode_switches.gdn_kernel_features`) reaches the copy's fused
conv1d + GDN kernel call through the shared layer functions, the kernel's name
says which verify-window kernel the wrapper builds, and gdn_paired_heads forms
every dot of that kernel over two value heads of one key head."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from model_features_test_utils import turn_on

from vllm_torchtpu.gdn_pool_layout import gdn_two_slot_ckpts
from vllm_torchtpu.layers.adapter.custom_ops import gdn_attention_op
from vllm_torchtpu.layers.core import gdn_attention
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn import (
    config,
    window_tile,
    wrapper,
)

pytestmark = pytest.mark.cpu_test

N_KQ, N_V, D, KERNEL_SIZE = 4, 32, 128, 4
DIM = N_KQ * D * 2 + N_V * D
BLOCK_ROWS = 256

# Decode path -> the kernel keyword of the pooled GDN op it turns on.
POOLED_PATHS = {
    "gdn_window_tile": "window_tile",
    "gdn_packed": "packed_tokens",
    "gdn_single_launch": "single_launch",
    "gdn_paired_heads": "paired_heads",
}
# The kernel keywords of the pooled GDN op's decode paths and two-slot
# checkpoints.
POOLED_KEYWORDS = (*POOLED_PATHS.values(), "two_slot_ckpts")


def _options(monkeypatch, keyword=None, *, pooled=True, num_spec_tokens=3):
    """The options the dense or pooled op passes the copy
    (`gdn_attention_op.gdn_kernel_options`) with only `keyword` on: its decode
    path alone in the tpu_decode_fast_paths section, or for two_slot_ckpts the
    shared feature; None turns nothing on."""
    section = {}
    if keyword in POOLED_PATHS.values():
        paths = {kw: path for path, kw in POOLED_PATHS.items()}
        off = [path for path in POOLED_PATHS if path != paths[keyword]]
        section = {"tpu_decode_fast_paths": {"enabled": True, "off": off}}
    config = SimpleNamespace(additional_config=section)
    turn_on(
        monkeypatch,
        gdn_kernel_module=wrapper.__name__,
        gdn_two_slot_ckpts=keyword == "two_slot_ckpts",
        **decode_switches.gdn_kernel_features(config),
    )
    two_slot = pooled and gdn_two_slot_ckpts(num_spec_tokens)
    return gdn_attention_op.gdn_kernel_options(pooled=pooled, two_slot_ckpts=two_slot)


@pytest.fixture
def kernel_kwargs(monkeypatch) -> dict:
    """The keywords the next call reaches the copy's fused_conv1d_gdn with;
    the shard map runs its body directly."""
    seen = {}

    def fused_conv1d_gdn(*args, **kwargs):
        seen.update(kwargs)
        return args[3], None

    monkeypatch.setattr(gdn_attention, "_is_seq_along_lane_pool", lambda: False)
    monkeypatch.setattr(wrapper, "fused_conv1d_gdn", fused_conv1d_gdn)
    monkeypatch.setattr(jax, "shard_map", lambda fn, **_kwargs: fn)
    monkeypatch.setattr(gdn_attention, "get_mesh_shape_product", lambda *_args: 1)
    return seen


def _pooled_call(kernel_options):
    gdn_attention_op.gdn_attention_pooled_core_tpu(
        *([None] * 3),
        jnp.zeros((2, BLOCK_ROWS, 4, 128), jnp.float8_e4m3fn),
        jnp.zeros((DIM, 1, KERNEL_SIZE)),
        *([None] * 7),
        mesh=None,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        pool_block_tokens=BLOCK_ROWS,
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        kernel_module=wrapper.__name__,
        kernel_options=kernel_options,
    )


@pytest.mark.parametrize("keyword", POOLED_KEYWORDS)
def test_each_pooled_path_reaches_the_kernel(kernel_kwargs, monkeypatch, keyword):
    _pooled_call(_options(monkeypatch, keyword))
    for other in POOLED_KEYWORDS:
        assert kernel_kwargs.get(other, False) is (other == keyword)


@pytest.mark.parametrize("num_spec_tokens", [3, 1])
def test_pooled_paths_stay_off_unless_set(kernel_kwargs, monkeypatch, num_spec_tokens):
    """No decode path in the config and two-slot checkpoints off, or on with
    fewer than two drafts: every keyword reaches the kernel off."""
    setting = "two_slot_ckpts" if num_spec_tokens < 2 else None
    _pooled_call(_options(monkeypatch, setting, num_spec_tokens=num_spec_tokens))
    for keyword in POOLED_KEYWORDS:
        assert kernel_kwargs.get(keyword, False) is False


@pytest.mark.parametrize("on", [False, True])
def test_window_tile_reaches_the_dense_kernel(kernel_kwargs, monkeypatch, on):
    options = _options(monkeypatch, "window_tile" if on else None, pooled=False)
    # The dense op takes window_tile only.
    assert options == ((("window_tile", True),) if on else ())
    gdn_attention_op.gdn_attention_core_tpu(
        *([None] * 3),
        jnp.zeros((2, KERNEL_SIZE - 1, DIM)),
        jnp.zeros((2, N_V, D, D)),
        jnp.zeros((DIM, 1, KERNEL_SIZE)),
        *([None] * 7),
        mesh=None,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        num_spec_tokens=3,
        kernel_module=wrapper.__name__,
        kernel_options=options,
    )
    assert kernel_kwargs.get("window_tile", False) is on


def _verify_jaxpr(
    n_kq: int = N_KQ,
    n_v: int = N_V,
    recurrent_dtype=jnp.bfloat16,
    dense: bool = False,
    tokens: int = 16,
    batched_only: bool = True,
    **keywords,
) -> str:
    """The jaxpr of a verify call (one core, 4 sequences of 4-token windows
    in a program of `tokens` token rows, batched segment only unless
    `batched_only` is False) on the unified pool, or on dense states. Traced
    only, from the unjitted wrapper so that every call runs it: an abstract
    chip stands in for a device."""
    dim = (2 * n_kq + n_v) * D
    seqs = 4
    sds = jax.ShapeDtypeStruct
    bf16, i32 = jnp.bfloat16, jnp.int32
    # Pool blocks of 2304 rows hold a bf16 recurrent state of 32 value heads
    # and the conv region; an fp32 state or more heads take more rows.
    block_rows = 2304 * jnp.dtype(recurrent_dtype).itemsize // 2
    block_rows *= max(1, n_v // N_V)
    states = sds((1 + seqs * 4, block_rows, 4, 128), jnp.float8_e4m3fn)
    ckpts = dict(ckpt_indices=sds((seqs, 4), i32))
    if dense:
        states = (
            sds((1 + seqs * 4, KERNEL_SIZE - 1, dim), jnp.float32),
            sds((1 + seqs * 4, n_v, D, D), recurrent_dtype),
        )
        # Dense spec decoding addresses checkpoints as base slot + position.
        ckpts = {}
    args = dict(
        qkv=sds((tokens, dim), bf16),
        b=sds((tokens, n_v), bf16),
        a=sds((tokens, n_v), bf16),
        states=states,
        conv_weight=sds((dim, 1, KERNEL_SIZE), bf16),
        a_log=sds((n_v,), jnp.float32),
        dt_bias=sds((n_v,), jnp.float32),
        query_start_loc=sds((seqs + 1,), i32),
        state_indices=sds((seqs,), i32),
        distribution=sds((3,), i32),
        seq_lens=sds((seqs,), i32),
        read_offsets=sds((seqs,), i32),
        **ckpts,
    )

    def call(args):
        return wrapper.fused_conv1d_gdn.__wrapped__(
            conv_bias=None,
            n_kq=n_kq,
            n_v=n_v,
            d_k=D,
            d_v=D,
            kernel_size=KERNEL_SIZE,
            recurrent_dtype=jnp.dtype(recurrent_dtype),
            conv_dtype=jnp.dtype(jnp.float32),
            num_spec_tokens=3,
            batched_only=batched_only,
            **keywords,
            **args,
        )

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        return str(jax.make_jaxpr(call)(args))


def _kernel_names(jaxpr: str) -> set[str]:
    return set(re.findall(r"name=(fused_conv1d_gdn_\w+)", jaxpr))


# (keywords, the tile-size keywords the wrapper passes for them)
@pytest.mark.parametrize(
    ("keywords", "sized_for"),
    [
        # Neither: inner_kernel's verify tiles.
        (dict(), dict(window_tile=False, two_slot_ckpts=False)),
        (dict(window_tile=True), dict(window_tile=True, two_slot_ckpts=False)),
        # Two-slot windows run window_tile.
        (dict(two_slot_ckpts=True), dict(window_tile=True, two_slot_ckpts=True)),
    ],
)
def test_dynamic_tiling_sizes_the_verify_kernel_it_builds(
    monkeypatch, keywords, sized_for
):
    """With TPU_ENABLE_GDN_DYNAMIC_TILING the decode tile is sized for the
    verify kernel the wrapper builds, whose scratches the estimate counts."""
    calls = []
    get_tile_sizes = wrapper.tiling.get_tile_sizes

    def spy(**kwargs):
        calls.append(kwargs)
        return get_tile_sizes(**kwargs)

    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "1")
    monkeypatch.setattr(wrapper.tiling, "get_tile_sizes", spy)
    _verify_jaxpr(**keywords)
    (call,) = calls
    assert {name: call[name] for name in sized_for} == sized_for


@pytest.mark.parametrize(
    ("n_kq", "n_v", "fits"),
    [(4, 32, True), (2, 8, False)],  # 12 qkv rows fill no whole registers
)
def test_window_tile_names_its_verify_kernel(monkeypatch, n_kq, n_v, fits):
    """window_tile=True builds the "_wt" kernel where the heads fit it, and
    otherwise keeps inner_kernel's kernel and logs that once."""
    logger = MagicMock()
    monkeypatch.setattr(wrapper, "logger", logger)
    (off,) = _kernel_names(_verify_jaxpr(n_kq, n_v))
    assert off.endswith("_w4")
    logger.info_once.assert_not_called()
    (on,) = _kernel_names(_verify_jaxpr(n_kq, n_v, window_tile=True))
    assert on == (off + "_wt" if fits else off)
    assert logger.info_once.called is not fits


@pytest.mark.parametrize(
    ("n_kq", "n_v", "window_tile", "suffix"),
    [
        (4, 32, True, "_w4_wt_packed"),
        # b and a of 256 heads take two lane rows each.
        (4, 256, True, "_w4_wt"),
        # inner_kernel's verify tiles: window_tile off, or heads it does not
        # take (12 qkv rows fill no whole registers).
        (4, 32, False, "_w4"),
        (2, 8, True, "_w4"),
    ],
)
def test_packed_tokens_name_their_verify_kernel(n_kq, n_v, window_tile, suffix):
    """packed_tokens=True packs the activations, "_packed", only of the
    window_tile kernel and only where b and a fit one lane row each; other
    verify kernels keep per-token tiles."""
    jaxpr = _verify_jaxpr(n_kq, n_v, window_tile=window_tile, packed_tokens=True)
    (name,) = _kernel_names(jaxpr)
    assert name.endswith(suffix)


@pytest.mark.parametrize(
    ("n_kq", "n_v", "window_tile", "state"),
    [
        (4, 32, True, None),
        (4, 256, True, "on"),
        (4, 32, False, "off"),
        (2, 8, True, "ineligible"),
    ],
)
def test_packed_tokens_log_where_they_keep_per_token_tiles(
    monkeypatch, n_kq, n_v, window_tile, state
):
    """packed_tokens=True logs once, with n_v, window_tile's state and
    num_lanes, where the verify kernel keeps per-token tiles, and nothing
    where it packs them."""
    logger = MagicMock()
    monkeypatch.setattr(wrapper, "logger", logger)
    _verify_jaxpr(n_kq, n_v, window_tile=window_tile, packed_tokens=True)
    logs = [
        call.args[2:]
        for call in logger.info_once.call_args_list
        if call.args[0].startswith("packed_tokens is on")
    ]
    assert logs == ([] if state is None else [(n_v, state, 128)])


@pytest.mark.parametrize("tokens", [256, 257])
def test_single_launch_runs_both_segments_up_to_256_rows(tokens):
    """single_launch=True runs both segments in one "_and_per_seq" kernel in
    programs of up to 256 token rows, and above that the two kernels of
    single_launch=False."""
    two = _kernel_names(_verify_jaxpr(tokens=tokens, batched_only=False))
    assert len(two) == 2
    names = _kernel_names(
        _verify_jaxpr(tokens=tokens, batched_only=False, single_launch=True)
    )
    if tokens <= 256:
        (batched,) = (name for name in two if name.endswith("_w4"))
        assert names == {batched + "_and_per_seq"}
    else:
        assert names == two


# (layout, kernel name suffix, keywords) of each verify-window kernel on each
# recurrent window layout it runs on.
WINDOW_KERNELS = [
    ("pool", "_wt", dict(window_tile=True)),
    ("dense", "_wt", dict(window_tile=True)),
    ("pool", "_wt_pairs", dict(window_tile=True, paired_heads=True)),
    ("dense", "_wt_pairs", dict(window_tile=True, paired_heads=True)),
    # Two-slot checkpoints need the unified pool.
    ("pool", "_wt_2slot", dict(two_slot_ckpts=True)),
    ("pool", "_wt_2slot_pairs", dict(two_slot_ckpts=True, paired_heads=True)),
]


@pytest.mark.parametrize("recurrent_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize(("layout", "suffix", "keywords"), WINDOW_KERNELS)
def test_window_kernels_trace_on_each_state_layout(
    layout, suffix, keywords, recurrent_dtype
):
    """window_tile reads and writes the recurrent windows that inner_kernel's
    allocations hold, the unified pool's compact window and dense states,
    of bf16 and fp32 states: tracing alone catches a shape mismatch."""
    jaxpr = _verify_jaxpr(
        recurrent_dtype=recurrent_dtype, dense=layout == "dense", **keywords
    )
    (name,) = _kernel_names(jaxpr)
    assert name.endswith("_w4" + suffix)


def _cfg(n_kq: int, n_v: int, paired: bool) -> config.GDNConfig:
    f32 = jnp.dtype(jnp.float32)
    return config.GDNConfig(
        mode=config.GDNMode.BATCHED,
        dtypes=config.Dtypes(
            act_in=f32,
            act_out=jnp.dtype(jnp.bfloat16),
            compute=f32,
            recurrent_state=f32,
            conv_state=f32,
        ),
        batch_size=8,
        dim_size=(2 * n_kq + n_v) * D,
        kernel_size=KERNEL_SIZE,
        tile_size=2,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=D,
        v_head_dim=D,
        window_size=4,
        window_tile=True,
        paired_heads=paired,
    )


@pytest.mark.parametrize(
    ("n_kq", "n_v", "paired", "groups"),
    [
        # Key head 1 of 4: value heads 8-15, head j of the first half with
        # head j of the second, or one per dot.
        (4, 32, True, [(8, 12), (9, 13), (10, 14), (11, 15)]),
        (4, 32, False, [(head,) for head in range(8, 16)]),
        (4, 8, True, [(2, 3)]),
        # An odd count per key head (a TP split of the value heads): one head
        # per dot.
        (4, 12, True, [(3,), (4,), (5,)]),
        (8, 8, True, [(1,)]),
    ],
)
def test_value_heads_pair_within_their_key_head(n_kq, n_v, paired, groups):
    assert window_tile._head_groups(_cfg(n_kq, n_v, paired), 1) == groups


@pytest.mark.parametrize("paired", [False, True])
def test_kernel_name_marks_paired_windows(paired):
    cfg = _cfg(4, 32, paired)
    assert cfg.get_kernel_name().endswith("_pairs") is paired


def test_switch_pairs_every_dot_of_the_window_kernel():
    two_slot = dict(two_slot_ckpts=True, packed_tokens=True)
    off = _verify_jaxpr(**two_slot, paired_heads=False)
    on = _verify_jaxpr(**two_slot, paired_heads=True)
    (off_name,), (on_name,) = (_kernel_names(t) for t in (off, on))
    assert off_name.endswith("_w4_wt_packed_2slot")
    assert on_name == off_name + "_pairs"
    # Window positions, pending-token replays and boundary recomputes alike:
    # one dot per two value heads.
    assert off.count("dot_general") == 2 * on.count("dot_general") > 0


@pytest.mark.parametrize(
    ("n_kq", "n_v", "window_tile", "state"),
    [
        (4, 32, True, None),
        # Three value heads per key head: window_tile keeps one per dot.
        (8, 24, True, "on"),
        # inner_kernel's verify tiles: window_tile off, or heads it does not
        # take (12 qkv rows fill no whole registers).
        (4, 32, False, "off"),
        (2, 8, True, "ineligible"),
    ],
)
def test_paired_heads_log_where_dots_keep_one_head(
    monkeypatch, n_kq, n_v, window_tile, state
):
    """paired_heads=True logs once, with n_kq, n_v, d_v, window_tile's state
    and mxu_column_size (256 on the abstract chip), where the verify kernel
    keeps one value head per dot, and nothing where it pairs them."""
    logger = MagicMock()
    monkeypatch.setattr(wrapper, "logger", logger)
    _verify_jaxpr(n_kq, n_v, window_tile=window_tile, paired_heads=True)
    logs = [
        call.args[2:]
        for call in logger.info_once.call_args_list
        if call.args[0].startswith("paired_heads is on")
    ]
    assert logs == ([] if state is None else [(n_kq, n_v, D, state, 256)])
