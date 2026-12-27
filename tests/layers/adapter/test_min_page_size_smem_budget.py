"""get_tpu_min_page_size sizes the SMEM page table with the budget the runner
uses (`page_table_smem_budget`), so a 1M PP8 producer on int32 tables
(MiniMax M3 -pt32, 768 KiB) keeps 128-token pages at max_num_seqs 24."""

import types

import pytest

from vllm_torchtpu import page_table_entries
from vllm_torchtpu.layers.adapter import attention

ARCH = "S4BudgetTestArch"


def _config(seqs, dcp=1, arch=ARCH):
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=dcp
        ),
        scheduler_config=types.SimpleNamespace(max_num_seqs=seqs),
        model_config=types.SimpleNamespace(max_model_len=1 << 20, architectures=[arch]),
    )


@pytest.fixture
def budget768(monkeypatch):
    monkeypatch.setitem(page_table_entries._PAGE_TABLE_SMEM_BYTES, ARCH, 768 * 1024)
    monkeypatch.setattr(attention, "page_table_entry_bytes", lambda cfg: 4)


@pytest.mark.parametrize("seqs,page", [(16, 128), (24, 128), (25, 256), (32, 256)])
def test_registered_int32_budget_sets_the_floor(budget768, seqs, page):
    cfg = _config(seqs)
    assert attention.get_tpu_min_page_size(cfg) == page
    # The runner's per-forward cap at 1M agrees with the floor.
    cap = attention.PallasAttentionBackend.get_max_num_seqs_for_pages(
        (1 << 20) // 128, 4, attention.page_table_smem_budget(cfg, 4)
    )
    assert (cap >= seqs) == (page == 128)


@pytest.mark.parametrize("seqs,page", [(16, 128), (24, 256), (32, 256)])
def test_unregistered_keeps_half_smem(monkeypatch, seqs, page):
    monkeypatch.setattr(attention, "page_table_entry_bytes", lambda cfg: 4)
    assert attention.get_tpu_min_page_size(_config(seqs, arch="OtherArch")) == page


def test_dcp_floor_unchanged_for_two_byte_entries(budget768, monkeypatch):
    monkeypatch.setattr(attention, "page_table_entry_bytes", lambda cfg: 2)
    # 2-byte entries keep half the SMEM: 512 KiB / 32 / 2 = 8192 pages.
    assert attention.get_tpu_min_page_size(_config(32)) == 128


@pytest.mark.parametrize("seqs,page", [(20, 128), (21, 256), (24, 256)])
def test_640k_budget_floor(monkeypatch, seqs, page):
    """-pt32-b640 (page_table_smem_kib 640): 20 requests of 1M at 128."""
    monkeypatch.setitem(page_table_entries._PAGE_TABLE_SMEM_BYTES, ARCH, 640 * 1024)
    monkeypatch.setattr(attention, "page_table_entry_bytes", lambda cfg: 4)
    assert attention.get_tpu_min_page_size(_config(seqs)) == page
