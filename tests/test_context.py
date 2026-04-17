"""Testes para o ContextManager e estimativa de tokens."""

from ia.core.context import (
    estimate_tokens,
    messages_token_count,
    get_context_limit,
    apply_sliding_window,
    ContextManager,
)


def test_estimate_tokens_basic():
    # ~4 chars/token para texto geral
    tokens = estimate_tokens("hello world foo bar")
    assert tokens > 0
    assert tokens < 20


def test_estimate_tokens_code():
    code = "def hello():\n    return 'world'\n"
    tokens = estimate_tokens(code)
    assert tokens > 5


def test_messages_token_count():
    msgs = [
        {"role": "user", "content": "olá, como vai?"},
        {"role": "assistant", "content": "Bem, obrigado!"},
    ]
    count = messages_token_count(msgs)
    assert count > 0


def test_get_context_limit_known_model():
    limit = get_context_limit("qwen2.5-coder:7b-instruct-q5_K_M")
    assert limit == 32_768


def test_get_context_limit_unknown_model():
    limit = get_context_limit("some-unknown-model:latest")
    assert limit == 8_192  # default


def test_sliding_window_no_trim():
    """Mensagens curtas não devem ser truncadas."""
    msgs = [{"role": "user", "content": "hello"} for _ in range(3)]
    result, truncated = apply_sliding_window(msgs, "llama3.1:8b-instruct-q5_K_M")
    assert not truncated
    assert len(result) == 3


def test_sliding_window_trims_old():
    """Mensagens longas devem ser truncadas."""
    long_content = "x" * 10_000
    msgs = [{"role": "user", "content": long_content} for _ in range(20)]
    result, truncated = apply_sliding_window(msgs, "phi4-mini:3.8b-instruct-q8_0")
    assert truncated
    assert len(result) < 20


def test_context_manager_ok():
    """Contexto curto deve ser retornado sem modificação."""
    cm = ContextManager("qwen2.5-coder:7b-instruct-q5_K_M", "system prompt")
    msgs = [{"role": "user", "content": "curto"}]
    result = cm.prepare(msgs)
    assert result == msgs


def test_context_manager_stats():
    cm = ContextManager("llama3.1:8b-instruct-q5_K_M")
    msgs = [{"role": "user", "content": "hello world"}]
    stats = cm.stats(msgs)
    assert "tokens_usados" in stats
    assert "uso_pct" in stats
    assert stats["tokens_usados"] > 0
