# SPDX-License-Identifier: Apache-2.0
"""The TPU_SPEC_FULL_VERIFY_KERNEL proof line logs once per verify row count.
Warmup visits every row count, so without a reset the line never appears
for served traffic. reset_serving_proof_lines (called after capture_model)
re-arms only those lines."""

from types import SimpleNamespace
from unittest import mock

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner():
    r = SimpleNamespace(
        _spec_glue_logged={"OTHER_FLAG"},
        rejection_sampler=SimpleNamespace(synthetic_mode=True, verify_row_split=None),
        _sampler_applies_topk_topp=lambda: True,
        _sampler_applies_top_k=lambda: False,
        _verify_rows_split=lambda rows: False,
    )
    r.log = lambda rows: TPUModelRunner._log_full_verify_kernel_once(r, None, 0, rows)
    r.reset = lambda: TPUModelRunner.reset_serving_proof_lines(r)
    return r


def _lines(log):
    return [c.args[1] for c in log.info.call_args_list
            if c.args[0].startswith("TPU_SPEC_FULL_VERIFY_KERNEL")]


def test_proof_logs_again_for_served_traffic(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setattr(rs, "_full_verify_kernel_applies", lambda *a, **k: True)
    r = _runner()
    with mock.patch.object(tpu_runner, "logger") as log:
        for rows in (8, 16, 24, 8):  # warmup
            r.log(rows)
        assert _lines(log) == [8, 16, 24]
        r.reset()
        assert r._spec_glue_logged == {"OTHER_FLAG"}  # other once-lines kept
        for rows in (16, 16, 8):  # serving
            r.log(rows)
        assert _lines(log) == [8, 16, 24, 16, 8]


def test_without_reset_serving_is_silent(monkeypatch):
    """Negative control: the GSM-run symptom, proof only during warmup."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setattr(rs, "_full_verify_kernel_applies", lambda *a, **k: True)
    r = _runner()
    with mock.patch.object(tpu_runner, "logger") as log:
        for rows in (8, 16):
            r.log(rows)
        for rows in (8, 16):
            r.log(rows)
        assert _lines(log) == [8, 16]


def test_worker_resets_after_capture_model():
    import inspect

    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    src = inspect.getsource(TPUWorker.compile_or_warm_up_model)
    assert src.index("capture_model()") < src.index("reset_serving_proof_lines()")
