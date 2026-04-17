"""Ponto de entrada principal do CLI `ia`."""

import typer
from ia.commands import chat, code, sec, arch, devops, rag, models, project

app = typer.Typer(
    name="ia",
    help=(
        "[bold cyan]ia[/bold cyan] — IA local para desenvolvimento\n\n"
        "Ollama + CUDA · RTX 4070 Laptop · RAG para seus projetos\n\n"
        "[dim]Domínios: código · segurança · arquitetura · DevOps[/dim]"
    ),
    rich_markup_mode="rich",
    no_args_is_help=True,
    add_completion=True,
)

app.add_typer(chat.app, name="chat", help="Chat interativo com IA local")
app.add_typer(code.app, name="code", help="Revisão, explicação e refatoração de código")
app.add_typer(sec.app, name="sec", help="Análise de segurança (OWASP Top 10)")
app.add_typer(arch.app, name="arch", help="Análise de arquitetura de software")
app.add_typer(devops.app, name="devops", help="Dockerfile, CI/CD, Docker Compose")
app.add_typer(rag.app, name="rag", help="Indexar e consultar projetos locais (RAG)")
app.add_typer(models.app, name="models", help="Gerenciar modelos Ollama")
app.add_typer(project.app, name="project", help="Carregar projeto para suporte contextualizado")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", "-v", help="Mostra a versão"),
) -> None:
    if version:
        from ia import __version__
        typer.echo(f"ia v{__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


if __name__ == "__main__":
    app()
