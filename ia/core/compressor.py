"""
Compressor de tokens — reduz o tamanho de código e prompts antes de enviar ao LLM.

Por que isso importa?
  - Cada token a mais = mais VRAM usada e resposta mais lenta
  - RTX 4070 Laptop: ~1500-2500 tokens/s (menor ctx = maior velocidade)
  - Arquivos grandes (>2000 tokens) travam o pipeline se enviados inteiros

Ferramentas:
  1. compress_code()     — remove redundâncias de código (espaços, comentários opcionais)
  2. extract_relevant()  — extrai só a função/classe relevante de um arquivo
  3. smart_truncate()    — trunca inteligentemente preservando início e fim
  4. compress_prompt()   — reduz prompts longos mantendo instrução principal
  5. QueryCache          — cache em disco para respostas de queries idênticas
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from ia.config import config


# ---------------------------------------------------------------------------
# Compressão de código
# ---------------------------------------------------------------------------

def compress_code(
    code: str,
    lang: str = "text",
    strip_comments: bool = False,
    strip_blank_lines: bool = True,
    normalize_indentation: bool = False,
) -> tuple[str, dict]:
    """
    Comprime código removendo redundâncias desnecessárias.

    Args:
        code: código fonte original
        lang: linguagem (python, typescript, javascript, etc.)
        strip_comments: remove comentários de linha (False por padrão — comentários importam para revisão)
        strip_blank_lines: remove linhas completamente em branco consecutivas
        normalize_indentation: converte tabs em 2 espaços

    Returns:
        (código_comprimido, stats) onde stats = {original_chars, compressed_chars, reduction_pct}
    """
    original_len = len(code)
    result = code

    if strip_blank_lines:
        # Reduz múltiplas linhas em branco para no máximo 1
        result = re.sub(r"\n{3,}", "\n\n", result)
        # Remove linhas só com espaços
        result = re.sub(r"^\s+$", "", result, flags=re.MULTILINE)

    if normalize_indentation:
        result = result.replace("\t", "  ")

    if strip_comments:
        result = _strip_comments(result, lang)

    # Remove espaços duplos no final de linha
    result = re.sub(r"[ \t]+$", "", result, flags=re.MULTILINE)

    compressed_len = len(result)
    reduction = (1 - compressed_len / original_len) * 100 if original_len > 0 else 0

    return result.strip(), {
        "original_chars": original_len,
        "compressed_chars": compressed_len,
        "reduction_pct": round(reduction, 1),
    }


def _strip_comments(code: str, lang: str) -> str:
    """Remove comentários de linha (não blocos) para linguagens suportadas."""
    if lang in ("python",):
        # Remove linhas que são só comentário Python
        code = re.sub(r"^\s*#.*$", "", code, flags=re.MULTILINE)
    elif lang in ("typescript", "javascript", "ts", "js", "java", "go", "rust", "cpp", "c"):
        # Remove comentários de linha //
        code = re.sub(r"^\s*//.*$", "", code, flags=re.MULTILINE)
        # Remove comentários inline (conservador — não remove /* */ de tipo)
        code = re.sub(r"\s*//[^'\"\n]*$", "", code, flags=re.MULTILINE)
    return code


# ---------------------------------------------------------------------------
# Extração de contexto relevante
# ---------------------------------------------------------------------------

def extract_relevant(
    code: str,
    focus: str,
    lang: str = "text",
    context_lines: int = 10,
) -> str:
    """
    Extrai a função, classe ou bloco mais relevante para o `focus`.

    Útil quando o arquivo é grande mas a pergunta é sobre uma função específica.
    Reduz drasticamente o número de tokens enviados.

    Args:
        code: código fonte completo
        focus: nome da função/classe/seção de interesse
        lang: linguagem para melhor parsing
        context_lines: linhas de contexto em torno do match

    Returns:
        Trecho relevante ou código original se não encontrado
    """
    if not focus:
        return code

    lines = code.splitlines()
    total = len(lines)

    # Procura pela definição da função/classe
    patterns = [
        rf"(def|class|function|const|let|var|async function|export function|export class)\s+{re.escape(focus)}",
        rf"{re.escape(focus)}\s*[:(=]",  # método, propriedade ou arrow function
        rf"^\s*{re.escape(focus)}",      # qualquer linha que comece com o nome
    ]

    match_line = None
    for i, line in enumerate(lines):
        for pat in patterns:
            if re.search(pat, line, re.IGNORECASE):
                match_line = i
                break
        if match_line is not None:
            break

    if match_line is None:
        return code  # não encontrou — retorna tudo

    # Expande para pegar o bloco completo
    start = max(0, match_line - 2)

    # Tenta detectar o fim do bloco por indentação ou chave
    end = match_line + context_lines
    if lang in ("python",):
        base_indent = len(lines[match_line]) - len(lines[match_line].lstrip())
        for j in range(match_line + 1, min(total, match_line + 200)):
            stripped = lines[j].strip()
            if not stripped:
                continue
            curr_indent = len(lines[j]) - len(lines[j].lstrip())
            if curr_indent <= base_indent and stripped and not stripped.startswith("#"):
                end = j
                break
            end = j
    else:
        # Para JS/TS: procura pela chave de fechamento balanceada
        brace_count = 0
        for j in range(match_line, min(total, match_line + 300)):
            brace_count += lines[j].count("{") - lines[j].count("}")
            if j > match_line and brace_count <= 0:
                end = j + 1
                break

    excerpt = lines[start:end + 1]
    return "\n".join(excerpt)


# ---------------------------------------------------------------------------
# Truncamento inteligente
# ---------------------------------------------------------------------------

def smart_truncate(text: str, max_chars: int = 12_000, keep_start: float = 0.6) -> str:
    """
    Trunca texto longo preservando o início (mais importante) e o final.

    Estratégia: mantém `keep_start` do início e o resto do final.
    Insere marcador no meio para indicar truncamento.

    Exemplo com max_chars=1000, keep_start=0.6:
      → primeiros 600 chars + "[... N chars omitidos ...]" + últimos 400 chars
    """
    if len(text) <= max_chars:
        return text

    start_chars = int(max_chars * keep_start)
    end_chars = max_chars - start_chars
    omitted = len(text) - start_chars - end_chars

    start = text[:start_chars]
    end = text[-end_chars:] if end_chars > 0 else ""
    marker = f"\n\n[... {omitted:,} chars omitidos ...]\n\n"

    return start + marker + end


# ---------------------------------------------------------------------------
# Compressão de prompt
# ---------------------------------------------------------------------------

def compress_prompt(
    prompt: str,
    max_chars: int = 20_000,
    code_max_chars: int = 12_000,
) -> str:
    """
    Comprime um prompt longo para caber no limite de tokens.

    Detecta blocos de código no prompt e aplica smart_truncate neles.
    O texto instrucional (fora dos blocos) é preservado.
    """
    if len(prompt) <= max_chars:
        return prompt

    # Separa blocos de código e texto instrucional
    def replace_code_block(match: re.Match) -> str:
        lang = match.group(1) or "text"
        code = match.group(2)
        compressed, stats = compress_code(code, lang, strip_blank_lines=True)
        truncated = smart_truncate(compressed, code_max_chars)
        reduction = stats["reduction_pct"]
        note = f" [{reduction:.0f}% comprimido]" if reduction > 5 else ""
        return f"```{lang}{note}\n{truncated}\n```"

    compressed = re.sub(
        r"```(\w*)\n(.*?)```",
        replace_code_block,
        prompt,
        flags=re.DOTALL,
    )

    # Se ainda muito longo, trunca o prompt inteiro
    if len(compressed) > max_chars:
        compressed = smart_truncate(compressed, max_chars)

    return compressed


# ---------------------------------------------------------------------------
# Cache de queries
# ---------------------------------------------------------------------------

class QueryCache:
    """
    Cache em disco para respostas de queries idênticas.

    Evita re-processar a mesma pergunta sobre o mesmo código.
    TTL padrão: 24 horas.
    """

    def __init__(self, ttl_seconds: int = 86_400):
        self._cache_dir = config.base_dir / "data" / "query_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl = ttl_seconds

    def _key(self, model: str, prompt: str, system: str) -> str:
        """Gera chave de cache como hash SHA-256."""
        raw = f"{model}||{system}||{prompt}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def get(self, model: str, prompt: str, system: str = "") -> str | None:
        """Retorna resposta cacheada ou None se expirada/inexistente."""
        key = self._key(model, prompt, system)
        cache_file = self._cache_dir / f"{key}.json"
        if not cache_file.exists():
            return None
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if time.time() - data["timestamp"] > self._ttl:
                cache_file.unlink(missing_ok=True)
                return None
            return data["response"]
        except Exception:
            return None

    def set(self, model: str, prompt: str, system: str, response: str) -> None:
        """Armazena resposta no cache."""
        key = self._key(model, prompt, system)
        cache_file = self._cache_dir / f"{key}.json"
        try:
            cache_file.write_text(
                json.dumps({
                    "timestamp": time.time(),
                    "model": model,
                    "response": response,
                }, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def clear(self) -> int:
        """Remove todos os arquivos de cache. Retorna quantidade removida."""
        count = 0
        for f in self._cache_dir.glob("*.json"):
            f.unlink(missing_ok=True)
            count += 1
        return count

    def stats(self) -> dict:
        """Estatísticas do cache."""
        files = list(self._cache_dir.glob("*.json"))
        total_size = sum(f.stat().st_size for f in files)
        return {
            "entradas": len(files),
            "tamanho_kb": round(total_size / 1024, 1),
        }


# Instância global (singleton)
query_cache = QueryCache()
