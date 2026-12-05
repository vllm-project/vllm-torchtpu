# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSv4.1 decoder's op per step: the narrowest table width that holds the
step's longest context, and one op per batch where the context class changes
nothing."""

import types

import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import decoder
from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram, stack

pytestmark = pytest.mark.cpu_test

POOL = stack.BoundPool(
    (1 << 22,), 1024, (256, 384, 512, 0), (712, 752, 792, 640), (0, 64, 128)
)


def _decoder(columns):
    program = decoder.StackDecoder.__new__(decoder.StackDecoder)
    program.sampling, program.synthetic = True, True
    program.expert_tp = True
    program.shards = tuple(range(8))
    tables = engram.layout_tables((1, 14), 1 << 20, 99092)
    program.host_spec = engram.HostTableSpec.of(tables, 8)
    program.bound = types.SimpleNamespace(pool=POOL, record_columns=columns)
    program._class_differs = {}
    program._force_columns = program._force_long = None
    program._unfit = set()
    return program


def _configured(max_model_len, batches, dspark=False):
    """A decoder's configuration-time state, as ``__init__`` builds it."""
    program = decoder.StackDecoder.__new__(decoder.StackDecoder)
    program.config = types.SimpleNamespace(
        max_model_len=max_model_len, tensor_parallel_size=8
    )
    program.tables = engram.layout_tables((1, 14), 1 << 20, 99092)
    program.batches = tuple(batches)
    program.dspark, program.expert_tp = dspark, True
    program.synthetic = True
    program.sampling = True
    program._unfit = set()
    program._check_vmem()
    return program


def test_widths_and_the_step_width():
    narrow = _decoder(544)
    assert narrow.widths == (544,)
    assert narrow._columns(130_000, 1) == 544
    wide = _decoder(2560)
    narrow, middle = stack.WIDE_INDEX_COLUMNS, stack.DCP_SPAN_COLUMNS
    assert wide.widths == (narrow, middle, 2560)
    edge = (narrow - 2) * 256
    assert wide._columns(0, 1) == narrow
    assert wide._columns(edge - 1, 1) == narrow
    assert wide._columns(edge, 1) == middle
    assert wide._columns((middle - 2) * 256, 1) == 2560
    assert wide._columns(600_000, 1) == 2560
    wide._unfit.add((narrow, 4))
    assert wide._columns(0, 4) == middle
    wide._force_columns = 2560
    assert wide._columns(0, 1) == 2560


def test_one_op_per_batch_unless_the_class_changes_the_spec():
    wide = _decoder(2560)
    for columns in wide.widths:
        for batch in (1, 2, 4, 8):
            assert not wide._class_matters(batch, columns), (batch, columns)
    # Verify B1 indexes dcp at long context, replicated at short, on the
    # narrow table; wider tables index dcp either way.
    assert wide._class_matters(1, stack.WIDE_INDEX_COLUMNS, 6)
    assert not wide._class_matters(1, 2560, 6)


def test_configuration_time_vmem_check():
    # Long tables at a small request cap, plain and DSpark: every op fits.
    for length in (655_360, 1_048_576):
        for dspark in (False, True):
            assert not _configured(length, (1, 2, 4, 8), dspark)._unfit
    # The decode microbenchmark's table: its own recipes are the baseline.
    assert not _configured(139_264, (1, 2, 4, 8, 16, 32, 64))._unfit
    assert not _configured(139_264, (1, 2, 4, 8, 16), dspark=True)._unfit
    # A wide table at 32 requests: the 768-column op does not fit B32, which
    # runs at the table's width instead.
    wide = _configured(655_360, (1, 2, 4, 8, 16, 32))
    assert wide._unfit == {(stack.WIDE_INDEX_COLUMNS, 32)}
    # 1M tables hold every serving bucket up to 32 requests.
    assert _configured(1_048_576, (1, 2, 4, 8, 16, 32))._unfit == wide._unfit
    _configured(1_048_576, decoder.verify_batches(32), dspark=True)
    # A table of 768 columns (no pieces) cannot hold B32 at all: refused.
    with pytest.raises(ValueError, match="B32 on 768 columns"):
        _configured(768 * 256, (1, 2, 4, 8, 16, 32))


def test_verify_buckets_and_the_fallback_to_the_next():
    assert decoder.verify_batches(8) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert decoder.verify_batches(6) == (1, 2, 3, 4, 5, 6)
    assert decoder.verify_batches(10) == (1, 2, 3, 4, 5, 6, 7, 8, 16)
    assert decoder.verify_batches(32)[-3:] == (8, 16, 32)
    # Every verify bucket fits every width at 1M; a bucket between powers of
    # two that did not would keep its narrower ops, a longer step the next.
    narrow = stack.WIDE_INDEX_COLUMNS
    program = _configured(1_048_576, decoder.verify_batches(8), dspark=True)
    assert not program._unfit
    program.bound = types.SimpleNamespace(record_columns=4096)
    program._unfit = {(stack.DCP_SPAN_COLUMNS, 3), (4096, 3)}
    assert program._fits(3, (narrow - 2) * 256 - 1)
    assert not program._fits(3, (narrow - 2) * 256)
    assert program._fits(4, 1_000_000)


@pytest.mark.parametrize(
    "batch, ep, whole",
    [(1, True, True), (8, True, True), (16, True, False), (8, False, False)],
)
def test_verify_rings_stream_in_chunks_above_48_rows(batch, ep, whole):
    """Verify steps keep the one-chunk attention rings up to 48 rows (B8;
    expert-TP: 32), within the VMEM budget on the widest table; above, they
    stream."""
    tables = engram.layout_tables((1, 14), 1 << 20, 99092)
    spec = decoder.serving_spec(
        batch,
        layers=stack.LAYERS,
        host_rows=engram.HostTableSpec.of(tables, 8).layer_rows,
        shards=tuple(range(8)),
        ep=ep,
        pool=POOL,
        block_columns=4096,
        group=6,
        sampling=True,
    )
    assert bool(spec.whole_attention) == whole
    plan = stack.vmem_plan(spec)
    assert plan["peak"] <= plan["budget"]
