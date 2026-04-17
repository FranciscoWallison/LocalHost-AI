"""Testes para o módulo TurboQuant."""

from ia.core.turboq import (
    TurboProfile,
    OllamaOptions,
    get_options,
    get_num_ctx,
    profile_for_task,
    describe_profile,
)


def test_get_options_known_model():
    opts = get_options("qwen2.5-coder:7b-instruct-q5_K_M", TurboProfile.BALANCED)
    assert isinstance(opts, OllamaOptions)
    assert opts.num_ctx == 8192
    assert opts.num_gpu == -1


def test_get_options_turbo_profile():
    opts = get_options("qwen2.5-coder:7b-instruct-q5_K_M", TurboProfile.TURBO)
    assert opts.num_ctx == 4096
    assert opts.temperature <= 0.1


def test_get_options_quality_profile():
    opts = get_options("llama3.1:8b-instruct-q5_K_M", TurboProfile.QUALITY)
    assert opts.num_ctx == 16384


def test_get_options_unknown_model():
    opts = get_options("some-unknown-model:latest", TurboProfile.BALANCED)
    assert opts.num_ctx == 8192
    assert opts.num_gpu == -1


def test_to_dict_removes_none():
    opts = OllamaOptions(num_ctx=4096, temperature=None, num_gpu=-1)
    d = opts.to_dict()
    assert "temperature" not in d
    assert d["num_ctx"] == 4096
    assert d["num_gpu"] == -1


def test_get_num_ctx():
    ctx = get_num_ctx("phi4-mini:3.8b-instruct-q8_0", TurboProfile.QUALITY)
    assert ctx == 32768


def test_profile_for_task_speed():
    assert profile_for_task("chat rápido") == TurboProfile.TURBO
    assert profile_for_task("ia chat --fast") == TurboProfile.TURBO


def test_profile_for_task_quality():
    assert profile_for_task("security scan") == TurboProfile.QUALITY
    assert profile_for_task("análise de arquitetura") == TurboProfile.QUALITY


def test_profile_for_task_default():
    assert profile_for_task("code review") == TurboProfile.BALANCED


def test_describe_profile_output():
    desc = describe_profile("qwen2.5-coder:7b-instruct-q5_K_M", TurboProfile.TURBO)
    assert "turbo" in desc
    assert "ctx=" in desc
    assert "gpu=" in desc


# ── Devstral-2 hybrid profiles ────────────────────────────────────────────

def test_devstral2_turbo_uses_partial_gpu():
    opts = get_options("devstral-2", TurboProfile.TURBO)
    assert opts.num_gpu == 14, "Deve usar 14 camadas GPU no modo turbo (conservador)"
    assert opts.num_ctx == 4096
    assert opts.temperature <= 0.1


def test_devstral2_balanced_more_gpu_layers():
    opts = get_options("devstral-2", TurboProfile.BALANCED)
    assert opts.num_gpu == 17
    assert opts.num_ctx == 8192


def test_devstral2_quality_max_gpu_layers():
    opts = get_options("devstral-2", TurboProfile.QUALITY)
    assert opts.num_gpu == 20, "Modo quality deve usar máximo seguro de camadas GPU"
    assert opts.num_ctx == 16384


def test_devstral2_not_minus_one_gpu():
    """Devstral-2 NUNCA deve usar -1 (max) pois excede 8GB VRAM."""
    for profile in TurboProfile:
        opts = get_options("devstral-2", profile)
        assert opts.num_gpu != -1, f"Perfil {profile} não deve usar num_gpu=-1 para Devstral-2"


def test_devstral_v1_alias_same_as_v2():
    """devstral (v1) deve ter o mesmo comportamento híbrido que devstral-2."""
    opts_v1 = get_options("devstral:24b", TurboProfile.BALANCED)
    assert opts_v1.num_gpu is not None and opts_v1.num_gpu != -1


def test_devstral_to_dict_has_num_thread():
    opts = get_options("devstral-2", TurboProfile.BALANCED)
    d = opts.to_dict()
    assert "num_thread" in d, "Deve incluir num_thread para threads CPU no modo híbrido"
    assert "num_batch" in d
