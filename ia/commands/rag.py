"""Comando: ia rag — indexar e consultar projetos locais."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.table import Table
from rich import box

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.output import console, print_error, print_info, print_success, print_warning

app = typer.Typer(help="RAG: indexar e consultar projetos locais com IA")


@app.command("index")
def rag_index(
    directory: Path = typer.Argument(..., help="Diretório do projeto para indexar"),
    name: str = typer.Option(None, "--name", "-n", help="Nome da coleção (padrão: nome do dir)"),
    reset: bool = typer.Option(False, "--reset", "-r", help="Reindexar do zero"),
) -> None:
    """Indexa um diretório de projeto no banco vetorial para consultas RAG."""
    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)
    if not oc.ensure_model(config.model_embed):
        raise typer.Exit(1)
    if not directory.is_dir():
        print_error(f"'{directory}' não é um diretório válido.")
        raise typer.Exit(1)

    collection = name or directory.resolve().name
    console.print(f"\n[bold cyan]RAG Index[/bold cyan] — coleção: [model]{collection}[/model]\n")

    from ia.rag.indexer import index_directory
    count = index_directory(directory.resolve(), collection, reset=reset)

    if count > 0:
        print_success(f"Pronto! Use: ia rag query \"sua pergunta\" --collection {collection}")


@app.command("query")
def rag_query(
    question: str = typer.Argument(..., help="Pergunta sobre o projeto"),
    collection: str = typer.Option(None, "--collection", "-c", help="Nome da coleção"),
    top_k: int = typer.Option(None, "--top-k", "-k", help="Número de chunks a recuperar"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo para geração de resposta"),
) -> None:
    """Faz uma pergunta sobre um projeto indexado."""
    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)

    # Determina coleção
    if not collection:
        from ia.rag.indexer import list_collections
        collections = list_collections()
        if not collections:
            print_error("Nenhuma coleção indexada. Use: ia rag index <diretório>")
            raise typer.Exit(1)
        if len(collections) == 1:
            collection = collections[0]
            print_info(f"Usando coleção: {collection}")
        else:
            console.print("[dim]Coleções disponíveis:[/dim]")
            for i, c in enumerate(collections, 1):
                console.print(f"  [bold]{i}.[/bold] {c}")
            choice = typer.prompt("Escolha o número da coleção")
            try:
                collection = collections[int(choice) - 1]
            except (ValueError, IndexError):
                print_error("Escolha inválida.")
                raise typer.Exit(1)

    active_model = model or config.model_general
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)
    if not oc.ensure_model(config.model_embed):
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]RAG Query[/bold cyan] — [model]{collection}[/model]\n")
    print_info(f"Pergunta: {question}\n")

    from ia.rag import retriever
    try:
        result = retriever.query(
            question=question,
            collection_name=collection,
            model=active_model,
            top_k=top_k,
        )
    except Exception as e:
        print_error(f"Erro na consulta: {e}")
        raise typer.Exit(1)

    console.print("[bold magenta]Resposta:[/bold magenta]\n")
    console.print(result["answer"])

    if result["sources"]:
        console.print("\n[dim]Fontes:[/dim]")
        for src in result["sources"]:
            console.print(f"  [dim]·[/dim] {src}")


@app.command("list")
def rag_list() -> None:
    """Lista todas as coleções indexadas."""
    from ia.rag.indexer import list_collections

    collections = list_collections()
    if not collections:
        print_warning("Nenhuma coleção indexada. Use: ia rag index <diretório>")
        return

    table = Table(box=box.ROUNDED, show_header=True, header_style="header")
    table.add_column("Coleção", style="model")
    for c in collections:
        table.add_row(c)

    console.print(table)
    console.print(f"\n[dim]{len(collections)} coleção(ões)[/dim]")


@app.command("drop")
def rag_drop(
    collection: str = typer.Argument(..., help="Nome da coleção a remover"),
) -> None:
    """Remove uma coleção indexada do banco vetorial."""
    confirmed = typer.confirm(f"Remover coleção '{collection}'?", default=False)
    if not confirmed:
        print_info("Cancelado.")
        return

    from ia.rag.indexer import drop_collection
    if drop_collection(collection):
        print_success(f"Coleção '{collection}' removida.")
    else:
        print_error(f"Coleção '{collection}' não encontrada.")
