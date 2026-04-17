"""Testes para o cliente Ollama."""

from unittest.mock import MagicMock, patch

import pytest


def test_is_available_true():
    with patch("ia.core.ollama_client._get_client") as mock_client:
        mock_instance = MagicMock()
        mock_instance.list.return_value = {"models": []}
        mock_client.return_value = mock_instance
        from ia.core import ollama_client
        assert ollama_client.is_available() is True


def test_is_available_false():
    with patch("ia.core.ollama_client._get_client") as mock_client:
        mock_instance = MagicMock()
        mock_instance.list.side_effect = ConnectionError("refused")
        mock_client.return_value = mock_instance
        from ia.core import ollama_client
        assert ollama_client.is_available() is False


def test_list_local_models_empty():
    with patch("ia.core.ollama_client._get_client") as mock_client:
        mock_instance = MagicMock()
        mock_instance.list.return_value = {"models": []}
        mock_client.return_value = mock_instance
        from ia.core import ollama_client
        result = ollama_client.list_local_models()
        assert result == []


def test_list_local_models_with_data():
    with patch("ia.core.ollama_client._get_client") as mock_client:
        mock_instance = MagicMock()
        mock_instance.list.return_value = {
            "models": [
                {"model": "llama3.1:8b", "size": 4_000_000_000, "modified_at": "2024-01-15T10:00:00Z"}
            ]
        }
        mock_client.return_value = mock_instance
        from ia.core import ollama_client
        result = ollama_client.list_local_models()
        assert len(result) == 1
        assert result[0]["name"] == "llama3.1:8b"
        assert result[0]["size"] == "4.0 GB"


def test_is_model_local_found():
    with patch("ia.core.ollama_client.list_local_models") as mock_list:
        mock_list.return_value = [{"name": "qwen2.5-coder:7b-instruct-q5_K_M", "size": "5.4 GB"}]
        from ia.core import ollama_client
        assert ollama_client.is_model_local("qwen2.5-coder:7b-instruct-q5_K_M") is True


def test_is_model_local_not_found():
    with patch("ia.core.ollama_client.list_local_models") as mock_list:
        mock_list.return_value = [{"name": "llama3.1:8b", "size": "5.0 GB"}]
        from ia.core import ollama_client
        assert ollama_client.is_model_local("nonexistent:7b") is False
