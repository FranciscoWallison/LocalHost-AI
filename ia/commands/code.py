"""Comando: ia code — revisão, explicação, refatoração e geração de testes."""

from __future__ import annotations

from pathlib import Path

import typer

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.compressor import compress_code, compress_prompt, smart_truncate
from ia.core.context import estimate_tokens
from ia.core.output import console, print_error, print_info, print_code, print_markdown, print_warning
from ia.core.turboq import TurboProfile
from ia.prompts.coding import CODE_REVIEW, CODE_EXPLAIN, CODE_REFACTOR, CODE_TEST

app = typer.Typer(help="Análise e geração de código")

# Mapa extensão → nome de linguagem para Rich Syntax
LANG_MAP = {
    ".py": "python", ".ts": "typescript", ".tsx": "tsx", ".js": "javascript",
    ".jsx": "jsx", ".java": "java", ".go": "go", ".rs": "rust",
    ".cs": "csharp", ".cpp": "cpp", ".c": "c", ".sh": "bash",
    ".yaml": "yaml", ".yml": "yaml", ".json": "json", ".toml": "toml",
    ".md": "markdown", ".html": "html", ".css": "css", ".sql": "sql",
    ".dockerfile": "dockerfile",
}


def _read_file(path: Path) -> tuple[str, str]:
    """Lê arquivo e detecta linguagem pela extensão. Retorna (conteúdo, linguagem)."""
    if not path.exists():
        print_error(f"Arquivo não encontrado: {path}")
        raise typer.Exit(1)
    if path.stat().st_size > 200_000:
        print_warning("Arquivo muito grande (>200KB). Usando primeiros 200KB.")
    content = path.read_text(encoding="utf-8", errors="replace")[:200_000]
    lang = LANG_MAP.get(path.suffix.lower(), "text")
    return content, lang


def _run_analysis(model: str, prompt: str, system: str, title: str) -> None:
    """Executa análise com streaming e exibe resultado formatado."""
    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)
    if not oc.ensure_model(model):
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]{title}[/bold cyan]\n")
    oc.chat_stream(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        system=system,
    )


@app.command("review")
def code_review(
    file: Path = typer.Argument(..., help="Arquivo ou diretório para revisar"),
    focus: str = typer.Option("all", "--focus", "-f",
                               help="Foco da revisão: security|perf|style|all"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    agent: bool = typer.Option(False, "--agent", "-a",
                                help=f"Usa Devstral-2 (modo agente, mais lento mas mais poderoso)"),
) -> None:
    """Revisa código apontando bugs, problemas de segurança e performance."""
    active_model = model or (config.model_code_agent if agent else config.model_code)
    if agent:
        from ia.core.output import print_warning
        print_warning(
            f"Modo agente: usando [model]{active_model}[/model] (híbrido GPU+CPU, ~6-9 tok/s). "
            "Para tarefas simples use sem --agent."
        )

    # Coleta arquivos
    if file.is_dir():
        files = [
            f for f in file.rglob("*")
            if f.is_file() and f.suffix.lower() in LANG_MAP
        ][:10]  # limita a 10 arquivos por vez
        if not files:
            print_warning("Nenhum arquivo de código encontrado no diretório.")
            raise typer.Exit(0)
        print_info(f"Revisando {len(files)} arquivo(s)...")
    else:
        files = [file]

    for f in files:
        content, lang = _read_file(f)
        print_code(content[:3000], lang, title=str(f))  # preview limitado no terminal

        # Compressão automática para caber no contexto
        compressed, stats = compress_code(content, lang, strip_blank_lines=True)
        if stats["reduction_pct"] > 5:
            console.print(
                f"[dim]  [compressor] {stats['reduction_pct']}% reduzido "
                f"({stats['original_chars']:,} → {stats['compressed_chars']:,} chars, "
                f"~{estimate_tokens(compressed):,} tokens)[/dim]"
            )
        # Trunca se ainda muito grande
        compressed = smart_truncate(compressed, max_chars=15_000)

        focus_instruction = ""
        if focus != "all":
            focus_map = {
                "security": "Foque especialmente em vulnerabilidades de segurança.",
                "perf": "Foque especialmente em problemas de performance.",
                "style": "Foque especialmente em estilo, clareza e boas práticas.",
            }
            focus_instruction = focus_map.get(focus, "")

        prompt = (
            f"Revise o seguinte código ({lang}):\n\n```{lang}\n{compressed}\n```\n\n"
            f"{focus_instruction}"
        )
        _run_analysis(active_model, prompt, CODE_REVIEW, f"Revisão: {f.name}")
        console.print()


@app.command("explain")
def code_explain(
    file: Path = typer.Argument(..., help="Arquivo para explicar"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
) -> None:
    """Explica o que o código faz e por quê."""
    active_model = model or config.model_code
    content, lang = _read_file(file)
    print_code(content, lang, title=str(file))
    prompt = f"Explique detalhadamente este código ({lang}):\n\n```{lang}\n{content}\n```"
    _run_analysis(active_model, prompt, CODE_EXPLAIN, f"Explicação: {file.name}")


@app.command("refactor")
def code_refactor(
    file: Path = typer.Argument(..., help="Arquivo para refatorar"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar resultado em arquivo"),
    agent: bool = typer.Option(False, "--agent", "-a", help="Usa Devstral-2 para refatoração complexa"),
) -> None:
    """Sugere refatoração do código com melhorias de legibilidade e qualidade."""
    active_model = model or (config.model_code_agent if agent else config.model_code)
    content, lang = _read_file(file)
    print_code(content, lang, title=str(file))
    prompt = f"Refatore este código ({lang}):\n\n```{lang}\n{content}\n```"

    console.print(f"\n[bold cyan]Refatoração: {file.name}[/bold cyan]\n")
    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=CODE_REFACTOR,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Resultado salvo em: {output}")


@app.command("test")
def code_test(
    file: Path = typer.Argument(..., help="Arquivo para gerar testes"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar testes em arquivo"),
) -> None:
    """Gera testes unitários para o código fornecido."""
    active_model = model or config.model_code
    content, lang = _read_file(file)
    print_code(content, lang, title=str(file))
    prompt = f"Gere testes unitários completos para este código ({lang}):\n\n```{lang}\n{content}\n```"

    console.print(f"\n[bold cyan]Testes: {file.name}[/bold cyan]\n")
    if not oc.is_available():
        print_error("Ollama não está rodando.")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=CODE_TEST,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Testes salvos em: {output}")
