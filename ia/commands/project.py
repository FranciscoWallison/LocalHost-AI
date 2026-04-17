"""
Comando: ia project — carrega um projeto para suporte contextualizado.

Fluxo completo:
  ia project load <dir>          → analisa, indexa e salva o perfil
  ia chat --project <nome>       → chat com contexto total + RAG automático
  ia project show <nome>         → exibe o perfil salvo
  ia project list                → lista projetos carregados
  ia project drop <nome>         → remove o perfil (mantém RAG se quiser)
  ia project refresh <nome>      → re-analisa e re-indexa
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich import box

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.output import console, print_error, print_info, print_success, print_warning
from ia.core.project_context import (
    ProjectProfile,
    collect_project_data,
    build_system_prompt,
)

app = typer.Typer(help="Carregar projeto para suporte contextualizado completo")

_SUMMARY_SYSTEM = """\
Você é um arquiteto de software que cria resumos técnicos concisos de projetos.
Analise as informações fornecidas e gere um resumo em português com no máximo 8 frases cobrindo:
1. Propósito e domínio do sistema
2. Stack principal e linguagem
3. Padrões arquiteturais identificados
4. Pontos de atenção (dívida técnica, riscos)
5. Tamanho/escala do projeto (nr de módulos/serviços)
Seja direto. Sem títulos ou bullets — parágrafo único.
"""


@app.command("load")
def project_load(
    directory: Path = typer.Argument(..., help="Diretório raiz do projeto"),
    name: str = typer.Option(None, "--name", "-n",
                              help="Nome do projeto (padrão: nome da pasta)"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo para gerar o resumo"),
    no_index: bool = typer.Option(False, "--no-index",
                                   help="Pula a indexação RAG (usa só análise LLM)"),
    profile_name: str = typer.Option("balanced", "--profile", "-p",
                                      help="Perfil TurboQuant: turbo|balanced|quality"),
) -> None:
    """
    Analisa um projeto e prepara contexto completo para suporte com IA.

    Após carregar, use: ia chat --project <nome>
    """
    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)

    directory = directory.resolve()
    if not directory.is_dir():
        print_error(f"'{directory}' não é um diretório válido.")
        raise typer.Exit(1)

    project_name = name or directory.name
    active_model = model or config.model_arch  # deepseek-r1 para análise

    if not oc.ensure_model(active_model):
        raise typer.Exit(1)

    from ia.core.turboq import TurboProfile
    try:
        turbo = TurboProfile(profile_name)
    except ValueError:
        turbo = TurboProfile.BALANCED

    console.print(
        Panel(
            f"[bold cyan]ia project load[/bold cyan]\n"
            f"[dim]diretório: {directory}\n"
            f"nome: {project_name}\n"
            f"modelo: {active_model}[/dim]",
            border_style="cyan",
            expand=False,
        )
    )

    # ── Passo 1: Coleta de dados ──────────────────────────────────────────
    print_info("Coletando informações do projeto...")
    data = collect_project_data(directory)

    stack = data["tech_stack"]
    console.print(f"[dim]  Stack detectada: {' · '.join(stack)}[/dim]")
    console.print(f"[dim]  Entry points: {len(data['entry_points'])} | "
                  f"Arquivos-chave: {len(data['key_files'])}[/dim]")

    # ── Passo 2: Geração de resumo com LLM ───────────────────────────────
    print_info("Gerando resumo do projeto com IA...")

    manifest_section = "\n\n".join(
        f"### {k}\n```\n{v[:2_000]}\n```"
        for k, v in list(data["manifests"].items())[:8]
    )
    prompt = (
        f"## Estrutura\n```\n{data['structure'][:3_000]}\n```\n\n"
        f"## Manifests\n{manifest_section}\n\n"
        f"## Entry points\n{chr(10).join(data['entry_points'])}\n\n"
        f"## Arquivos-chave\n{chr(10).join(data['key_files'][:15])}"
    )

    console.print()
    summary = oc.chat_once(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=_SUMMARY_SYSTEM,
        profile=turbo,
    )
    console.print(Panel(summary, title="[dim]Resumo gerado[/dim]", border_style="dim", expand=False))

    # ── Passo 3: Indexação RAG ────────────────────────────────────────────
    rag_collection = project_name
    if not no_index:
        if not oc.ensure_model(config.model_embed):
            print_warning("Modelo de embeddings não disponível — pulando indexação RAG.")
        else:
            print_info("Indexando arquivos no banco vetorial (RAG)...")
            from ia.rag.indexer import index_directory
            n_chunks = index_directory(directory, rag_collection, reset=False)
            console.print(f"[dim]  {n_chunks} chunks indexados na coleção '{rag_collection}'[/dim]")
    else:
        print_info("Indexação RAG pulada (--no-index).")
        rag_collection = ""

    # ── Passo 4: Salvar perfil ────────────────────────────────────────────
    profile = ProjectProfile(
        name=project_name,
        directory=str(directory),
        tech_stack=stack,
        summary=summary.strip(),
        key_files=data["key_files"],
        entry_points=data["entry_points"],
        rag_collection=rag_collection,
        system_prompt=build_system_prompt(
            ProjectProfile(
                name=project_name,
                directory=str(directory),
                tech_stack=stack,
                summary=summary.strip(),
                key_files=data["key_files"],
                entry_points=data["entry_points"],
                rag_collection=rag_collection,
                system_prompt="",
            )
        ),
    )
    saved_path = profile.save()

    # ── Resultado ─────────────────────────────────────────────────────────
    console.print()
    print_success(f"Projeto '{project_name}' carregado e pronto!")
    console.print(
        f"\n[dim]Perfil salvo em: {saved_path}[/dim]\n\n"
        f"Para iniciar o suporte:\n"
        f"  [bold cyan]ia chat --project {project_name}[/bold cyan]\n\n"
        f"Outros comandos:\n"
        f"  ia project show {project_name}      # Ver resumo\n"
        f"  ia project refresh {project_name}   # Re-analisar\n"
        f"  ia rag query \"sua dúvida\" --collection {project_name}"
    )


@app.command("show")
def project_show(
    name: str = typer.Argument(..., help="Nome do projeto"),
) -> None:
    """Exibe o perfil e resumo de um projeto carregado."""
    try:
        p = ProjectProfile.load(name)
    except FileNotFoundError as e:
        print_error(str(e))
        raise typer.Exit(1)

    console.print(
        Panel(
            f"[bold cyan]{p.name}[/bold cyan]  [dim]{p.directory}[/dim]\n"
            f"[dim]Carregado em: {p.created_at[:10]}[/dim]",
            border_style="cyan",
            expand=False,
        )
    )
    console.print(f"\n[header]Stack[/header]  {' · '.join(p.tech_stack)}\n")

    if p.entry_points:
        console.print("[header]Entry points[/header]")
        for f in p.entry_points:
            console.print(f"  [dim]·[/dim] {f}")

    if p.key_files:
        console.print("\n[header]Arquivos-chave[/header]")
        for f in p.key_files[:10]:
            console.print(f"  [dim]·[/dim] {f}")

    console.print(Rule("[dim]Resumo[/dim]"))
    console.print(p.summary)
    console.print(Rule())
    console.print(
        f"\n[dim]RAG: coleção '{p.rag_collection}' | "
        f"Iniciar: ia chat --project {p.name}[/dim]"
    )


@app.command("list")
def project_list() -> None:
    """Lista todos os projetos carregados."""
    projects = ProjectProfile.list_all()
    if not projects:
        print_warning("Nenhum projeto carregado. Use: ia project load <diretório>")
        return

    table = Table(box=box.ROUNDED, show_header=True, header_style="header")
    table.add_column("Nome", style="model")
    table.add_column("Stack")
    table.add_column("RAG", justify="center")
    table.add_column("Carregado em")
    table.add_column("Diretório", style="dim")

    for name in projects:
        try:
            p = ProjectProfile.load(name)
            rag = "[success]✓[/success]" if p.rag_collection else "[dim]—[/dim]"
            table.add_row(
                p.name,
                " · ".join(p.tech_stack[:3]),
                rag,
                p.created_at[:10],
                p.directory,
            )
        except Exception:
            table.add_row(name, "?", "?", "?", "?")

    console.print(table)
    console.print(f"\n[dim]{len(projects)} projeto(s) | ia chat --project <nome>[/dim]")


@app.command("drop")
def project_drop(
    name: str = typer.Argument(..., help="Nome do projeto a remover"),
    keep_rag: bool = typer.Option(True, "--keep-rag/--drop-rag",
                                   help="Manter ou remover a coleção RAG"),
) -> None:
    """Remove o perfil de um projeto carregado."""
    if not ProjectProfile.delete(name):
        print_error(f"Projeto '{name}' não encontrado.")
        raise typer.Exit(1)

    print_success(f"Perfil '{name}' removido.")

    if not keep_rag:
        from ia.rag.indexer import drop_collection
        if drop_collection(name):
            print_success(f"Coleção RAG '{name}' removida.")
        else:
            print_info(f"Coleção RAG '{name}' não encontrada.")
    else:
        print_info(f"Coleção RAG '{name}' mantida. Use --drop-rag para remover também.")


@app.command("refresh")
def project_refresh(
    name: str = typer.Argument(..., help="Nome do projeto para re-analisar"),
    model: str = typer.Option(None, "--model", "-m"),
) -> None:
    """Re-analisa e re-indexa um projeto carregado."""
    try:
        p = ProjectProfile.load(name)
    except FileNotFoundError as e:
        print_error(str(e))
        raise typer.Exit(1)

    print_info(f"Re-analisando '{name}' em {p.directory}...")
    # Delega para project_load com o mesmo nome e diretório
    ctx = typer.Context(project_load)
    project_load.callback(  # type: ignore[attr-defined]
        directory=Path(p.directory),
        name=name,
        model=model,
        no_index=False,
        profile_name="balanced",
    )
