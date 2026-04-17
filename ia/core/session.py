"""Gerenciamento de histórico de conversa com persistência em JSON."""

import json
from datetime import datetime
from pathlib import Path

from ia.config import config


class Session:
    def __init__(self, name: str | None = None):
        self.name = name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.messages: list[dict] = []
        self._path = config.sessions_path / f"{self.name}.json"
        config.sessions_path.mkdir(parents=True, exist_ok=True)

        # Carrega sessão existente se o arquivo já existir
        if self._path.exists():
            self._load()

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self._save()

    def clear(self) -> None:
        self.messages = []
        self._save()

    def history_for_ollama(self) -> list[dict]:
        """Retorna mensagens no formato esperado pelo SDK Ollama."""
        return self.messages.copy()

    def _save(self) -> None:
        self._path.write_text(
            json.dumps({"name": self.name, "messages": self.messages}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _load(self) -> None:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        self.messages = data.get("messages", [])

    @staticmethod
    def list_sessions() -> list[str]:
        config.sessions_path.mkdir(parents=True, exist_ok=True)
        return sorted(
            [p.stem for p in config.sessions_path.glob("*.json")],
            reverse=True,
        )

    @staticmethod
    def delete_session(name: str) -> bool:
        path = config.sessions_path / f"{name}.json"
        if path.exists():
            path.unlink()
            return True
        return False
