"""Testes para as ferramentas de compressão."""

import tempfile
from pathlib import Path

from ia.core.compressor import (
    compress_code,
    extract_relevant,
    smart_truncate,
    compress_prompt,
    QueryCache,
)
from ia.core.context import estimate_tokens


# ── compress_code ──────────────────────────────────────────────────────────

def test_compress_code_removes_blank_lines():
    code = "def foo():\n\n\n    return 1\n\n\n\ndef bar():\n    pass"
    compressed, stats = compress_code(code, "python", strip_blank_lines=True)
    assert "\n\n\n" not in compressed
    assert stats["original_chars"] > stats["compressed_chars"]
    assert stats["reduction_pct"] > 0


def test_compress_code_strips_python_comments():
    code = "# comentário\ndef foo():\n    # outro comentário\n    return 1"
    compressed, stats = compress_code(code, "python", strip_comments=True)
    assert "comentário" not in compressed
    assert "def foo" in compressed


def test_compress_code_strips_js_comments():
    code = "// comentário\nfunction foo() {\n    // inline\n    return 1;\n}"
    compressed, _ = compress_code(code, "javascript", strip_comments=True)
    assert "comentário" not in compressed
    assert "function foo" in compressed


def test_compress_code_no_changes_for_clean_code():
    code = "def foo():\n    return 1\n"
    compressed, stats = compress_code(code, "python", strip_blank_lines=True)
    assert "def foo" in compressed
    # Sem mudanças significativas
    assert stats["reduction_pct"] < 20


# ── extract_relevant ───────────────────────────────────────────────────────

def test_extract_relevant_finds_function():
    code = (
        "import os\n\n"
        "def helper():\n    pass\n\n"
        "def authenticate(user, password):\n"
        "    if not user:\n        raise ValueError('no user')\n"
        "    return True\n\n"
        "def logout():\n    pass\n"
    )
    result = extract_relevant(code, "authenticate", "python")
    assert "authenticate" in result
    assert "raise ValueError" in result


def test_extract_relevant_not_found_returns_original():
    code = "def foo():\n    pass\n"
    result = extract_relevant(code, "nonexistent_func", "python")
    assert result == code


def test_extract_relevant_js_function():
    code = (
        "const utils = require('./utils');\n\n"
        "function login(username, password) {\n"
        "    return db.query(`SELECT * FROM users WHERE name=${username}`);\n"
        "}\n\n"
        "module.exports = { login };\n"
    )
    result = extract_relevant(code, "login", "javascript")
    assert "login" in result


# ── smart_truncate ─────────────────────────────────────────────────────────

def test_smart_truncate_short_text():
    text = "short text"
    result = smart_truncate(text, max_chars=100)
    assert result == text


def test_smart_truncate_long_text():
    text = "a" * 2000
    result = smart_truncate(text, max_chars=1000)
    assert len(result) <= 1100  # margem para o marcador
    assert "omitidos" in result


def test_smart_truncate_preserves_start_and_end():
    text = "START" + "x" * 2000 + "END"
    result = smart_truncate(text, max_chars=100)
    assert "START" in result
    assert "END" in result


# ── compress_prompt ────────────────────────────────────────────────────────

def test_compress_prompt_short():
    prompt = "Revise este código:\n```python\ndef foo(): pass\n```"
    result = compress_prompt(prompt, max_chars=5000)
    assert result == prompt


def test_compress_prompt_long_code_block():
    long_code = "\n".join([f"# comment {i}\nx_{i} = {i}" for i in range(1000)])
    prompt = f"Revise:\n```python\n{long_code}\n```"
    result = compress_prompt(prompt, max_chars=10_000, code_max_chars=3_000)
    assert len(result) <= 11_000  # margem
    assert "python" in result


# ── QueryCache ─────────────────────────────────────────────────────────────

def test_query_cache_miss():
    with tempfile.TemporaryDirectory() as tmpdir:
        from unittest.mock import patch
        with patch("ia.core.compressor.config") as mock_config:
            mock_config.base_dir = Path(tmpdir)
            cache = QueryCache(ttl_seconds=3600)
            result = cache.get("model", "prompt", "system")
            assert result is None


def test_query_cache_hit():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.compressor.config") as mock_config:
            mock_config.base_dir = Path(tmpdir)
            cache = QueryCache(ttl_seconds=3600)
            cache.set("model", "prompt", "system", "resposta")
            result = cache.get("model", "prompt", "system")
            assert result == "resposta"


def test_query_cache_expired():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.compressor.config") as mock_config:
            mock_config.base_dir = Path(tmpdir)
            cache = QueryCache(ttl_seconds=0)  # TTL zero = sempre expirado
            cache.set("model", "prompt", "system", "resposta")
            import time; time.sleep(0.01)
            result = cache.get("model", "prompt", "system")
            assert result is None


def test_query_cache_clear():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.compressor.config") as mock_config:
            mock_config.base_dir = Path(tmpdir)
            cache = QueryCache(ttl_seconds=3600)
            cache.set("m", "p1", "s", "r1")
            cache.set("m", "p2", "s", "r2")
            n = cache.clear()
            assert n == 2
            assert cache.get("m", "p1", "s") is None


from unittest.mock import patch  # noqa: E402 (necessário para os testes de cache)
