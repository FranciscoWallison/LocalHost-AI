"""
TurboQuant — Otimização de parâmetros de quantização para Ollama + CUDA.

Cada modelo GGUF quantizado tem parâmetros ótimos diferentes.
Este módulo define perfis de inferência que maximizam:
  - VELOCIDADE: tokens/segundo na RTX 4070 Laptop (8GB VRAM)
  - QUALIDADE: melhor raciocínio/coerência possível
  - EQUILÍBRIO: compromisso ideal para uso diário

Parâmetros Ollama relevantes para performance:
  num_ctx      — janela de contexto (tokens). Maior = mais VRAM, mais lento.
  num_gpu      — camadas offloadadas para GPU. -1 = máximo possível.
  num_thread   — threads CPU para camadas não-GPU (hybrid).
  num_batch    — lote de tokens no prompt processing (maior = mais rápido, +VRAM).
  temperature  — 0.0 = determinístico, 1.0 = criativo. Código: 0.1, chat: 0.7.
  repeat_penalty — penalidade de repetição (1.1 = leve, 1.3 = forte).
  top_k, top_p — sampling para reduzir tokens sem sentido.
  rope_frequency_scale — para extender contexto além do treinamento.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TurboProfile(str, Enum):
    TURBO    = "turbo"     # Máxima velocidade, menor qualidade
    BALANCED = "balanced"  # Default — melhor custo-benefício
    QUALITY  = "quality"   # Máxima qualidade, mais lento


@dataclass
class OllamaOptions:
    """
    Parâmetros passados ao Ollama via options={...} no chat.
    Todos os campos são opcionais (None = Ollama usa seu default).
    """
    num_ctx: int | None = None
    num_gpu: int | None = None
    num_thread: int | None = None
    num_batch: int | None = None
    temperature: float | None = None
    repeat_penalty: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    rope_frequency_scale: float | None = None
    rope_frequency_base: int | None = None

    def to_dict(self) -> dict:
        """Converte para dict removendo None (Ollama ignora campos ausentes)."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


# ---------------------------------------------------------------------------
# Perfis por modelo
# ---------------------------------------------------------------------------
# RTX 4070 Laptop: 8188 MiB VRAM, CUDA 12.0, Compute 8.9
# Regra VRAM para 7B Q5_K_M: ~5.4GB modelo + ~0.5GB por 4096 tokens de ctx
#
# num_ctx recomendado:
#   TURBO   → 4096  tokens (~5.9GB VRAM total)
#   BALANCED→ 8192  tokens (~6.4GB VRAM total)
#   QUALITY → 16384 tokens (~7.4GB VRAM total) ← limite seguro para 8GB

_PROFILES: dict[str, dict[TurboProfile, OllamaOptions]] = {

    # ── qwen2.5-coder:7b ─────────────────────────────────────────────────
    "qwen2.5-coder": {
        TurboProfile.TURBO: OllamaOptions(
            num_ctx=4096, num_gpu=-1, num_batch=512,
            temperature=0.05, repeat_penalty=1.05, top_k=20, top_p=0.85,
        ),
        TurboProfile.BALANCED: OllamaOptions(
            num_ctx=8192, num_gpu=-1, num_batch=512,
            temperature=0.1, repeat_penalty=1.1, top_k=40, top_p=0.90,
        ),
        TurboProfile.QUALITY: OllamaOptions(
            num_ctx=16384, num_gpu=-1, num_batch=256,
            temperature=0.15, repeat_penalty=1.1, top_k=50, top_p=0.92,
        ),
    },

    # ── llama3.1:8b ──────────────────────────────────────────────────────
    # llama3.1 suporta até 128k tokens de ctx, mas VRAM limita a ~16k seguro
    "llama3.1": {
        TurboProfile.TURBO: OllamaOptions(
            num_ctx=4096, num_gpu=-1, num_batch=512,
            temperature=0.4, repeat_penalty=1.1, top_k=30, top_p=0.88,
        ),
        TurboProfile.BALANCED: OllamaOptions(
            num_ctx=8192, num_gpu=-1, num_batch=512,
            temperature=0.7, repeat_penalty=1.1, top_k=40, top_p=0.90,
        ),
        TurboProfile.QUALITY: OllamaOptions(
            num_ctx=16384, num_gpu=-1, num_batch=256,
            temperature=0.7, repeat_penalty=1.1, top_k=50, top_p=0.92,
            rope_frequency_scale=0.5,  # RoPE scaling para ctx > treinamento
        ),
    },

    # ── deepseek-r1:7b ───────────────────────────────────────────────────
    # Modelo de raciocínio: temperatura baixa melhora CoT
    "deepseek-r1": {
        TurboProfile.TURBO: OllamaOptions(
            num_ctx=4096, num_gpu=-1, num_batch=512,
            temperature=0.0, repeat_penalty=1.05, top_k=10, top_p=0.80,
        ),
        TurboProfile.BALANCED: OllamaOptions(
            num_ctx=8192, num_gpu=-1, num_batch=512,
            temperature=0.1, repeat_penalty=1.05, top_k=20, top_p=0.85,
        ),
        TurboProfile.QUALITY: OllamaOptions(
            num_ctx=16384, num_gpu=-1, num_batch=256,
            temperature=0.1, repeat_penalty=1.05, top_k=30, top_p=0.88,
        ),
    },

    # ── phi4-mini:3.8b ───────────────────────────────────────────────────
    # Modelo pequeno: cabe todo na VRAM com ctx maior
    "phi4-mini": {
        TurboProfile.TURBO: OllamaOptions(
            num_ctx=8192, num_gpu=-1, num_batch=1024,
            temperature=0.3, repeat_penalty=1.05, top_k=30, top_p=0.88,
        ),
        TurboProfile.BALANCED: OllamaOptions(
            num_ctx=16384, num_gpu=-1, num_batch=1024,
            temperature=0.5, repeat_penalty=1.05, top_k=40, top_p=0.90,
        ),
        TurboProfile.QUALITY: OllamaOptions(
            num_ctx=32768, num_gpu=-1, num_batch=512,
            temperature=0.6, repeat_penalty=1.1, top_k=50, top_p=0.92,
        ),
    },

    # ── nomic-embed-text ─────────────────────────────────────────────────
    # Modelo de embeddings: sem geração, apenas temperatura e ctx importam
    "nomic-embed-text": {
        TurboProfile.TURBO:    OllamaOptions(num_ctx=2048, num_gpu=-1),
        TurboProfile.BALANCED: OllamaOptions(num_ctx=4096, num_gpu=-1),
        TurboProfile.QUALITY:  OllamaOptions(num_ctx=8192, num_gpu=-1),
    },

    # ── devstral-2 (24B) ─────────────────────────────────────────────────
    # Devstral-Small-2 (Mistral x All Hands AI) — melhor modelo open-source
    # para tarefas de engenharia de software (SWE-bench #1 open-source).
    #
    # ⚠️  MODO HÍBRIDO GPU+CPU para RTX 4070 Laptop (8GB VRAM):
    #     Q4_K_M (~14GB total) não cabe inteiro na GPU.
    #     Estratégia: offload de 14-20 camadas para GPU (~6-8GB VRAM),
    #                 camadas restantes processadas pela CPU + RAM.
    #
    # Cálculo de camadas (24B Mistral-Small-3.1 base):
    #   32 camadas transformer + embeddings
    #   Q4_K_M: cada camada ~380-420 MB
    #   8GB VRAM seguro: ~14-16 camadas (~5.8-6.7 GB)
    #   Deixa margem para KV-cache (~1-2 GB)
    #
    # Performance esperada:
    #   TURBO   → ~8-12  tokens/s  (14 layers GPU)
    #   BALANCED→ ~6-9   tokens/s  (17 layers GPU)
    #   QUALITY → ~4-7   tokens/s  (20 layers GPU, mais ctx = mais KV-cache)
    #   (vs qwen2.5-coder:7b TURBO ~60-80 tokens/s totalmente na GPU)
    #
    # Quando usar Devstral-2 vs qwen2.5-coder:7b:
    #   Devstral-2 → tarefas complexas de agente, multi-arquivo, refatoração grande
    #   qwen2.5-coder → chat diário, revisões rápidas, geração de snippets
    "devstral-2": {
        TurboProfile.TURBO: OllamaOptions(
            num_ctx=4096,
            num_gpu=14,          # ~5.8GB VRAM — conservador, máxima velocidade
            num_batch=128,       # batch menor para economizar VRAM no prefill
            num_thread=8,        # threads CPU para camadas não-GPU
            temperature=0.05,
            repeat_penalty=1.05,
            top_k=20,
            top_p=0.85,
        ),
        TurboProfile.BALANCED: OllamaOptions(
            num_ctx=8192,
            num_gpu=17,          # ~7.0GB VRAM — equilíbrio velocidade/qualidade
            num_batch=128,
            num_thread=8,
            temperature=0.1,
            repeat_penalty=1.05,
            top_k=40,
            top_p=0.90,
        ),
        TurboProfile.QUALITY: OllamaOptions(
            num_ctx=16384,       # 128k ctx disponível, mas VRAM limita KV-cache
            num_gpu=20,          # ~8.0GB VRAM — máximo seguro para 8GB
            num_batch=64,        # batch menor para caber o KV-cache maior
            num_thread=8,
            temperature=0.1,
            repeat_penalty=1.05,
            top_k=50,
            top_p=0.92,
        ),
    },

    # ── devstral (v1, alias) ──────────────────────────────────────────────
    # Devstral v1 (2505) — mesmo perfil híbrido do devstral-2
    "devstral": {
        TurboProfile.TURBO: OllamaOptions(
            num_ctx=4096, num_gpu=14, num_batch=128, num_thread=8,
            temperature=0.05, repeat_penalty=1.05, top_k=20, top_p=0.85,
        ),
        TurboProfile.BALANCED: OllamaOptions(
            num_ctx=8192, num_gpu=17, num_batch=128, num_thread=8,
            temperature=0.1, repeat_penalty=1.05, top_k=40, top_p=0.90,
        ),
        TurboProfile.QUALITY: OllamaOptions(
            num_ctx=16384, num_gpu=20, num_batch=64, num_thread=8,
            temperature=0.1, repeat_penalty=1.05, top_k=50, top_p=0.92,
        ),
    },
}

# Perfil default para modelos não listados
_DEFAULT_PROFILE: dict[TurboProfile, OllamaOptions] = {
    TurboProfile.TURBO:    OllamaOptions(num_ctx=4096,  num_gpu=-1, num_batch=512, temperature=0.5),
    TurboProfile.BALANCED: OllamaOptions(num_ctx=8192,  num_gpu=-1, num_batch=512, temperature=0.7),
    TurboProfile.QUALITY:  OllamaOptions(num_ctx=16384, num_gpu=-1, num_batch=256, temperature=0.7),
}


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def get_options(model: str, profile: TurboProfile = TurboProfile.BALANCED) -> OllamaOptions:
    """
    Retorna as OllamaOptions otimizadas para o modelo e perfil especificados.

    Exemplo:
        opts = get_options("qwen2.5-coder:7b-instruct-q5_K_M", TurboProfile.TURBO)
        ollama.chat(model=model, messages=msgs, options=opts.to_dict())
    """
    # Encontra o perfil pelo prefixo do nome do modelo
    for prefix, profiles in _PROFILES.items():
        if model.startswith(prefix):
            return profiles.get(profile, profiles[TurboProfile.BALANCED])
    return _DEFAULT_PROFILE.get(profile, _DEFAULT_PROFILE[TurboProfile.BALANCED])


def get_num_ctx(model: str, profile: TurboProfile = TurboProfile.BALANCED) -> int:
    """Retorna o num_ctx configurado para o modelo/perfil."""
    return get_options(model, profile).num_ctx or 8192


def profile_for_task(task: str) -> TurboProfile:
    """
    Sugere o perfil ideal baseado no tipo de tarefa.

    Tarefas que precisam de velocidade: chat rápido, autocompletar
    Tarefas que precisam de qualidade: segurança, arquitetura, refatoração complexa
    """
    task_lower = task.lower()
    speed_tasks = {"chat", "explain", "quick", "fast", "rápido"}
    quality_tasks = {"security", "segurança", "arch", "arquitetura", "refactor", "audit"}

    if any(t in task_lower for t in speed_tasks):
        return TurboProfile.TURBO
    if any(t in task_lower for t in quality_tasks):
        return TurboProfile.QUALITY
    return TurboProfile.BALANCED


def describe_profile(model: str, profile: TurboProfile) -> str:
    """Descrição legível das opções ativas para um modelo/perfil."""
    opts = get_options(model, profile)
    d = opts.to_dict()
    parts = []
    if "num_ctx" in d:
        parts.append(f"ctx={d['num_ctx']:,} tokens")
    if "num_gpu" in d:
        parts.append(f"gpu={'max' if d['num_gpu'] == -1 else d['num_gpu']} layers")
    if "temperature" in d:
        parts.append(f"temp={d['temperature']}")
    if "num_batch" in d:
        parts.append(f"batch={d['num_batch']}")
    return f"[{profile.value}] " + " | ".join(parts)
