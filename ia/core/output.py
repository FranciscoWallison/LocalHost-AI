"""Helpers Rich para output formatado no terminal."""

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.theme import Theme
from rich.markdown import Markdown
from rich import box

# Tema personalizado
_theme = Theme(
    {
        "info": "cyan",
        "success": "bold green",
        "warning": "bold yellow",
        "error": "bold red",
        "model": "bold magenta",
        "dim": "dim white",
        "header": "bold cyan",
        "critical": "bold red on dark_red",
        "high": "bold red",
        "medium": "bold yellow",
        "low": "yellow",
    }
)

console = Console(theme=_theme)


def print_banner() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]ia[/bold cyan] — IA local para desenvolvimento\n"
            "[dim]Ollama + CUDA + RAG | RTX 4070 Laptop[/dim]",
            border_style="cyan",
        )
    )


def print_model_header(model: str, domain: str = "") -> None:
    label = f"[dim]{domain} · [/dim]" if domain else ""
    console.print(f"\n{label}[model]modelo: {model}[/model]\n")


def print_success(msg: str) -> None:
    console.print(f"[success]✓[/success] {msg}")


def print_error(msg: str) -> None:
    console.print(f"[error]✗[/error] {msg}")


def print_warning(msg: str) -> None:
    console.print(f"[warning]![/warning] {msg}")


def print_info(msg: str) -> None:
    console.print(f"[info]→[/info] {msg}")


def print_code(code: str, language: str = "python", title: str = "") -> None:
    syntax = Syntax(code, language, theme="monokai", line_numbers=True, word_wrap=True)
    console.print(Panel(syntax, title=title or f"[dim]{language}[/dim]", border_style="dim"))


def print_markdown(text: str) -> None:
    console.print(Markdown(text))


def print_panel(content: str, title: str = "", border_style: str = "cyan") -> None:
    console.print(Panel(content, title=title, border_style=border_style, expand=False))


def severity_style(severity: str) -> str:
    mapping = {
        "CRITICAL": "critical",
        "HIGH": "high",
        "MEDIUM": "medium",
        "LOW": "low",
        "INFO": "dim",
    }
    return mapping.get(severity.upper(), "white")


def make_findings_table(findings: list[dict]) -> Table:
    """Cria tabela Rich para resultados de scan de segurança."""
    table = Table(box=box.ROUNDED, show_header=True, header_style="header")
    table.add_column("Severidade", style="bold", width=10)
    table.add_column("OWASP", width=6)
    table.add_column("Arquivo", width=30)
    table.add_column("Descrição")
    for f in findings:
        sev = f.get("severity", "INFO")
        style = severity_style(sev)
        table.add_row(
            f"[{style}]{sev}[/{style}]",
            f.get("owasp", "—"),
            f.get("file", "—"),
            f.get("description", ""),
        )
    return table


def make_models_table(models: list[dict]) -> Table:
    """Cria tabela Rich para listagem de modelos Ollama."""
    table = Table(box=box.ROUNDED, show_header=True, header_style="header")
    table.add_column("Modelo", style="model")
    table.add_column("Tamanho", justify="right")
    table.add_column("Modificado")
    for m in models:
        table.add_row(
            m.get("name", ""),
            m.get("size", ""),
            m.get("modified", ""),
        )
    return table
