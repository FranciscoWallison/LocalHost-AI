"""
Gerenciamento de janela de contexto para LLMs locais.

Problema: modelos têm limite de tokens (ex: 8192 tokens para llama3.1:8b).
Quando a conversa fica longa demais, o LLM perde o início ou retorna erro.

Solução implementada:
  1. Estimativa rápida de tokens (sem biblioteca externa)
  2. Sliding window: descarta mensagens antigas quando necessário
  3. Compressão por sumarização: resume mensagens antigas usando modelo rápido
  4. Injeção de resumo: mantém contexto sem perder informações críticas
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ia.config import config
from ia.core.output import console, print_info

# Limites de contexto por modelo (em tokens)
# Fonte: documentação Ollama e fichas técnicas dos modelos
MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "qwen2.5-coder:7b-instruct-q5_K_M": 32_768,
    "llama3.1:8b-instruct-q5_K_M":      131_072,
    "deepseek-r1:7b-qwen-distill-q5_K_M": 32_768,
    "phi4-mini:3.8b-instruct-q8_0":      16_384,
    "nomic-embed-text:v1.5":              8_192,
    # Fallback para modelos desconhecidos
    "_default": 8_192,
}

# Porcentagem segura da janela de contexto para usar
# (reserva 20% para o system prompt e a resposta)
SAFE_CONTEXT_RATIO = 0.75


# ---------------------------------------------------------------------------
# Estimativa de tokens
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """
    Estimativa rápida de tokens sem tokenizador externo.

    Regra empírica: ~4 caracteres por token em inglês, ~3.5 em português/código.
    Para código, a média é ~3 chars/token (keywords, operadores, indentação).
    """
    # Conta palavras, operadores e pontuação de forma simples
    n_chars = len(text)
    # Código tem mais tokens por caractere que texto natural
    if any(kw in text for kw in ("def ", "function ", "class ", "const ", "import ")):
        return max(1, int(n_chars / 3.2))
    return max(1, int(n_chars / 3.8))


def messages_token_count(messages: list[dict]) -> int:
    """Estima total de tokens de uma lista de mensagens."""
    total = 0
    for msg in messages:
        # ~4 tokens de overhead por mensagem (role, formatting)
        total += 4 + estimate_tokens(msg.get("content", ""))
    return total


def get_context_limit(model: str) -> int:
    """Retorna o limite de tokens para um modelo (com fallback)."""
    # Verifica prefixo para modelos com tags diferentes
    for key, limit in MODEL_CONTEXT_LIMITS.items():
        if key != "_default" and model.startswith(key.split(":")[0]):
            return limit
    return MODEL_CONTEXT_LIMITS.get(model, MODEL_CONTEXT_LIMITS["_default"])


# ---------------------------------------------------------------------------
# Sliding Window (sem LLM)
# ---------------------------------------------------------------------------

def apply_sliding_window(
    messages: list[dict],
    model: str,
    system_prompt: str = "",
) -> tuple[list[dict], bool]:
    """
    Aplica sliding window: remove mensagens mais antigas quando o contexto está cheio.

    Returns:
        (mensagens_filtradas, foi_truncado)
    """
    limit = get_context_limit(model)
    safe_limit = int(limit * SAFE_CONTEXT_RATIO)
    system_tokens = estimate_tokens(system_prompt) if system_prompt else 0
    available = safe_limit - system_tokens

    current_tokens = messages_token_count(messages)
    if current_tokens <= available:
        return messages, False

    # Remove mensagens do início (mais antigas), mantém sempre o par mais recente
    trimmed = list(messages)
    while len(trimmed) > 2 and messages_token_count(trimmed) > available:
        trimmed.pop(0)

    return trimmed, True


# ---------------------------------------------------------------------------
# Compressão por sumarização (usa modelo rápido)
# ---------------------------------------------------------------------------

def summarize_messages(
    messages: list[dict],
    model: str | None = None,
) -> str:
    """
    Resume mensagens antigas de uma conversa usando o modelo rápido.
    Retorna string de resumo para injetar como contexto.
    """
    if not messages:
        return ""

    # Importa aqui para evitar circular import
    import ia.core.ollama_client as oc

    fast_model = model or config.model_fast
    if not oc.is_model_local(fast_model):
        # Se o modelo rápido não estiver disponível, usa resumo simples
        return _simple_summary(messages)

    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content'][:300]}"
        for m in messages
    )
    prompt = (
        f"Resuma em poucas frases os pontos principais desta conversa "
        f"para manter contexto:\n\n{history_text}"
    )

    try:
        summary = oc.chat_once(
            model=fast_model,
            messages=[{"role": "user", "content": prompt}],
            system="Você é um assistente que cria resumos concisos de conversas técnicas.",
        )
        return summary.strip()
    except Exception:
        return _simple_summary(messages)


def _simple_summary(messages: list[dict]) -> str:
    """Resumo simples sem LLM — extrai primeiros 100 chars de cada mensagem."""
    parts = []
    for m in messages[:6]:  # últimas 6 mensagens como contexto
        role = "Usuário" if m["role"] == "user" else "IA"
        parts.append(f"{role}: {m['content'][:100]}...")
    return "Contexto anterior: " + " | ".join(parts)


# ---------------------------------------------------------------------------
# ContextManager — orquestra tudo
# ---------------------------------------------------------------------------

class ContextManager:
    """
    Gerencia a janela de contexto de uma conversa.

    Estratégia automática:
      - Quando < 60% do limite: passa todas as mensagens
      - Quando 60-85% do limite: aplica sliding window
      - Quando > 85% do limite: sumariza mensagens antigas + sliding window
    """

    def __init__(self, model: str, system_prompt: str = ""):
        self.model = model
        self.system_prompt = system_prompt
        self._limit = get_context_limit(model)
        self._safe = int(self._limit * SAFE_CONTEXT_RATIO)
        self._summary: str = ""

    def prepare(self, messages: list[dict]) -> list[dict]:
        """
        Prepara mensagens para envio, aplicando compressão se necessário.
        Retorna lista pronta para o Ollama.
        """
        system_tokens = estimate_tokens(self.system_prompt)
        available = self._safe - system_tokens
        current = messages_token_count(messages)

        ratio = current / available if available > 0 else 1.0

        if ratio <= 0.60:
            # Contexto OK — envia tudo
            return messages

        if ratio <= 0.85:
            # Sliding window silencioso
            trimmed, truncated = apply_sliding_window(
                messages, self.model, self.system_prompt
            )
            if truncated:
                console.print(
                    "[dim]  [ctx] janela deslizante aplicada — mensagens antigas removidas[/dim]"
                )
            return trimmed

        # Contexto muito longo: sumariza o início e mantém o fim
        split = max(0, len(messages) - 6)  # resume tudo exceto últimas 6 mensagens
        old_messages = messages[:split]
        recent_messages = messages[split:]

        if old_messages and not self._summary:
            console.print("[dim]  [ctx] sumarizando contexto antigo...[/dim]")
            self._summary = summarize_messages(old_messages)

        if self._summary:
            # Injeta resumo como primeira mensagem do sistema (via user/assistant pair)
            summary_msg = {
                "role": "user",
                "content": f"[Contexto anterior resumido]: {self._summary}",
            }
            ack_msg = {"role": "assistant", "content": "Entendido, continuarei com esse contexto."}
            return [summary_msg, ack_msg] + recent_messages

        return recent_messages

    def stats(self, messages: list[dict]) -> dict:
        """Retorna estatísticas de uso do contexto."""
        tokens = messages_token_count(messages)
        return {
            "tokens_usados": tokens,
            "limite_total": self._limit,
            "limite_seguro": self._safe,
            "uso_pct": round(tokens / self._safe * 100, 1) if self._safe > 0 else 0,
            "modelo": self.model,
        }
