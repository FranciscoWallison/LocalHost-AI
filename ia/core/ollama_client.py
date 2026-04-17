"""Cliente Ollama com streaming, TurboQuant, compressão de contexto e retry."""

from __future__ import annotations

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import ollama as _ollama
from ia.config import config
from ia.core.output import console, print_error, print_warning
from ia.core.turboq import TurboProfile, get_options, describe_profile


def _get_client() -> _ollama.Client:
    return _ollama.Client(host=config.ollama_host)


def is_available() -> bool:
    """Verifica se o servidor Ollama está rodando."""
    try:
        client = _get_client()
        client.list()
        return True
    except Exception:
        return False


def list_local_models() -> list[dict]:
    """Lista modelos disponíveis localmente com metadados."""
    client = _get_client()
    try:
        result = client.list()
        models = []
        for m in result.get("models", []):
            size_bytes = m.get("size", 0)
            size_gb = f"{size_bytes / 1e9:.1f} GB" if size_bytes else "?"
            modified = str(m.get("modified_at", ""))[:10]
            models.append({"name": m.get("model", ""), "size": size_gb, "modified": modified})
        return models
    except Exception as e:
        print_error(f"Falha ao listar modelos: {e}")
        return []


def is_model_local(model: str) -> bool:
    """Retorna True se o modelo já está baixado."""
    models = list_local_models()
    return any(m["name"] == model or m["name"].startswith(model) for m in models)


def ensure_model(model: str) -> bool:
    """Verifica se o modelo existe localmente; pergunta ao usuário se deve baixar."""
    if is_model_local(model):
        return True
    print_warning(f"Modelo '{model}' não encontrado localmente.")
    import typer
    pull = typer.confirm(f"Baixar '{model}' agora?", default=True)
    if pull:
        pull_model(model)
        return True
    return False


def pull_model(model: str) -> None:
    """Faz pull do modelo com barra de progresso Rich."""
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, DownloadColumn

    client = _get_client()
    console.print(f"[cyan]→[/cyan] Baixando [model]{model}[/model]...")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(model, total=None)
        try:
            for chunk in client.pull(model, stream=True):
                status = chunk.get("status", "")
                total = chunk.get("total")
                completed = chunk.get("completed", 0)
                if total:
                    progress.update(task, total=total, completed=completed, description=status[:40])
                else:
                    progress.update(task, description=status[:60])
        except Exception as e:
            print_error(f"Falha ao baixar '{model}': {e}")
            return
    console.print(f"[success]✓[/success] Modelo [model]{model}[/model] baixado.")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.ConnectError, httpx.TimeoutException, ConnectionError)),
    reraise=True,
)
def chat_stream(
    model: str,
    messages: list[dict],
    system: str = "",
    profile: TurboProfile = TurboProfile.BALANCED,
    use_context_manager: bool = True,
    use_cache: bool = False,
) -> str:
    """
    Envia mensagens e transmite resposta em streaming.

    Integra automaticamente:
      - TurboQuant: parâmetros de quantização otimizados para RTX 4070
      - ContextManager: compressão de janela de contexto quando necessário
      - QueryCache: opcional, para queries repetidas
    """
    client = _get_client()

    # TurboQuant: obtém opções de performance para este modelo/perfil
    turbo_opts = get_options(model, profile)

    # ContextManager: prepara mensagens dentro da janela de contexto
    if use_context_manager:
        from ia.core.context import ContextManager
        ctx = ContextManager(model=model, system_prompt=system)
        prepared_messages = ctx.prepare(messages)
    else:
        prepared_messages = messages

    # Cache (opcional, útil para comandos de análise não-interativos)
    if use_cache:
        from ia.core.compressor import query_cache
        prompt_key = str(prepared_messages)
        cached = query_cache.get(model, prompt_key, system)
        if cached:
            console.print(cached, markup=False, highlight=False)
            console.print("[dim]  [cache hit][/dim]")
            return cached

    all_messages: list[dict] = []
    if system:
        all_messages.append({"role": "system", "content": system})
    all_messages.extend(prepared_messages)

    full_response = ""
    try:
        for chunk in client.chat(
            model=model,
            messages=all_messages,
            stream=True,
            options=turbo_opts.to_dict(),
        ):
            delta = chunk["message"]["content"]
            full_response += delta
            console.print(delta, end="", markup=False, highlight=False)
    except Exception as e:
        print_error(f"Erro durante stream: {e}")
        raise

    console.print()

    if use_cache and full_response:
        from ia.core.compressor import query_cache
        query_cache.set(model, str(prepared_messages), system, full_response)

    return full_response


def chat_once(
    model: str,
    messages: list[dict],
    system: str = "",
    profile: TurboProfile = TurboProfile.BALANCED,
    use_context_manager: bool = False,
    use_cache: bool = False,
) -> str:
    """Envia mensagens e retorna a resposta completa (sem streaming)."""
    client = _get_client()
    turbo_opts = get_options(model, profile)

    if use_context_manager:
        from ia.core.context import ContextManager
        ctx = ContextManager(model=model, system_prompt=system)
        messages = ctx.prepare(messages)

    if use_cache:
        from ia.core.compressor import query_cache
        prompt_key = str(messages)
        cached = query_cache.get(model, prompt_key, system)
        if cached:
            return cached

    all_messages: list[dict] = []
    if system:
        all_messages.append({"role": "system", "content": system})
    all_messages.extend(messages)

    resp = client.chat(
        model=model,
        messages=all_messages,
        stream=False,
        options=turbo_opts.to_dict(),
    )
    result = resp["message"]["content"]

    if use_cache and result:
        from ia.core.compressor import query_cache
        query_cache.set(model, str(messages), system, result)

    return result


def gpu_info() -> dict:
    """Obtém info de GPU via nvidia-smi."""
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            parts = [p.strip() for p in result.stdout.strip().split(",")]
            if len(parts) >= 3:
                total_mb = int(parts[1])
                free_mb = int(parts[2])
                return {
                    "name": parts[0],
                    "total_gb": round(total_mb / 1024, 1),
                    "free_gb": round(free_mb / 1024, 1),
                    "used_gb": round((total_mb - free_mb) / 1024, 1),
                }
    except Exception:
        pass
    return {}
