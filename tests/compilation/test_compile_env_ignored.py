from vllm_torchtpu.compilation import tpu_compiler


def test_pod_identity_envs_stay_out_of_the_compile_key(monkeypatch):
    for name in ("TPU_RAIDEN_ADVERTISE_HOST", "TPU_RAIDEN_RESHARD_PORT_BASE",
                 "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE"):
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv("TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.1")
    a = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.2")
    assert tpu_compiler._tpu_compile_env_factors() == a


def test_compile_affecting_envs_still_key():
    # A real kernel/config env must stay in the key.
    a = tpu_compiler._tpu_compile_env_factors()
    assert "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE" in a or "TPU_TP_QAR_MIN_TOKENS" in a
