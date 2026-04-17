"""Testes para o gerenciador de sessões."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch


def test_session_add_and_history():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.session.config") as mock_config:
            mock_config.sessions_path = Path(tmpdir)
            from ia.core.session import Session
            s = Session("test_session")
            s.add("user", "Olá")
            s.add("assistant", "Olá! Como posso ajudar?")
            history = s.history_for_ollama()
            assert len(history) == 2
            assert history[0]["role"] == "user"
            assert history[1]["role"] == "assistant"


def test_session_persists_to_disk():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.session.config") as mock_config:
            mock_config.sessions_path = Path(tmpdir)
            from ia.core.session import Session
            s = Session("persist_test")
            s.add("user", "test message")

            session_file = Path(tmpdir) / "persist_test.json"
            assert session_file.exists()
            data = json.loads(session_file.read_text())
            assert len(data["messages"]) == 1


def test_session_clear():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.session.config") as mock_config:
            mock_config.sessions_path = Path(tmpdir)
            from ia.core.session import Session
            s = Session("clear_test")
            s.add("user", "hello")
            s.clear()
            assert s.messages == []


def test_session_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ia.core.session.config") as mock_config:
            mock_config.sessions_path = Path(tmpdir)
            from ia.core.session import Session
            Session("alpha").add("user", "msg")
            Session("beta").add("user", "msg")
            sessions = Session.list_sessions()
            assert "alpha" in sessions
            assert "beta" in sessions
