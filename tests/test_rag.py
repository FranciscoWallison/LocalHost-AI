"""Testes para o pipeline RAG."""

import tempfile
from pathlib import Path

import pytest


def test_load_files_empty_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        from ia.rag.loaders import load_files
        docs = load_files(Path(tmpdir))
        assert docs == []


def test_load_files_with_python_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "main.py").write_text("def hello():\n    return 'world'\n")
        from ia.rag.loaders import load_files
        docs = load_files(tmp)
        assert len(docs) == 1
        assert docs[0].metadata["filename"] == "main.py"
        assert docs[0].metadata["language"] == "python"
        assert "hello" in docs[0].page_content


def test_load_files_ignores_node_modules():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        node_modules = tmp / "node_modules"
        node_modules.mkdir()
        (node_modules / "index.js").write_text("module.exports = {}")
        (tmp / "app.ts").write_text("const x = 1;")

        from ia.rag.loaders import load_files
        docs = load_files(tmp)
        filenames = [d.metadata["filename"] for d in docs]
        assert "index.js" not in filenames
        assert "app.ts" in filenames


def test_load_files_respects_gitignore():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / ".gitignore").write_text("secret.py\n")
        (tmp / "secret.py").write_text("API_KEY = 'abc123'")
        (tmp / "main.py").write_text("print('hello')")

        from ia.rag.loaders import load_files
        docs = load_files(tmp)
        filenames = [d.metadata["filename"] for d in docs]
        assert "secret.py" not in filenames
        assert "main.py" in filenames


def test_load_files_skips_large_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        large_file = tmp / "large.py"
        large_file.write_bytes(b"x = 1\n" * 100_000)  # ~600KB

        from ia.rag.loaders import load_files
        docs = load_files(tmp)
        filenames = [d.metadata["filename"] for d in docs]
        assert "large.py" not in filenames
