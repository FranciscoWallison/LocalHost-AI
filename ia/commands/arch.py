"""Comando: ia arch — análise de arquitetura de software."""

from __future__ import annotations

from pathlib import Path

import typer

import ia.core.ollama_client as oc
from ia.config import config
from ia.core.output import console, print_error, print_info, print_warning
from ia.prompts.architecture import ARCH_ANALYZE

app = typer.Typer(help="Análise de arquitetura de software")

# Arquivos de manifesto que revelam a arquitetura do projeto
_MANIFEST_FILES = [
    "package.json", "package-lock.json", "pyproject.toml", "requirements.txt",
    "Cargo.toml", "go.mod", "pom.xml", "build.gradle",
    "docker-compose.yml", "docker-compose.yaml",
    "Dockerfile", ".github/workflows",
    "tsconfig.json", "angular.json", "vite.config.ts", "next.config.js",
    "capacitor.config.ts", "ionic.config.json",
    "README.md",
]


def _collect_manifests(directory: Path) -> dict[str, str]:
    """Coleta conteúdo dos arquivos de manifesto do projeto."""
    contents: dict[str, str] = {}
    for name in _MANIFEST_FILES:
        path = directory / name
        if path.is_file():
            try:
                contents[name] = path.read_text(encoding="utf-8", errors="replace")[:8_000]
            except Exception:
                pass
        elif path.is_dir():
            # Para diretórios como .github/workflows, lista os arquivos YAML
            try:
                for f in path.glob("*.yml"):
                    contents[f"  {f.relative_to(directory)}"] = f.read_text(
                        encoding="utf-8", errors="replace"
                    )[:4_000]
            except Exception:
                pass
    return contents


def _collect_structure(directory: Path, max_depth: int = 3) -> str:
    """Gera árvore de diretórios até max_depth."""
    lines = [str(directory.name) + "/"]
    _IGNORE = {
        "node_modules", ".venv", "venv", "__pycache__", ".git",
        "dist", "build", ".next", "coverage", "data",
    }

    def _walk(path: Path, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(path.iterdir(), key=lambda e: (e.is_file(), e.name))
        except PermissionError:
            return
        for i, entry in enumerate(entries):
            if entry.name in _IGNORE or entry.name.startswith("."):
                continue
            connector = "└── " if i == len(entries) - 1 else "├── "
            lines.append(f"{prefix}{connector}{entry.name}{'/' if entry.is_dir() else ''}")
            if entry.is_dir():
                extension = "    " if i == len(entries) - 1 else "│   "
                _walk(entry, prefix + extension, depth + 1)

    _walk(directory, "", 1)
    return "\n".join(lines)


@app.callback(invoke_without_command=True)
def arch_analyze(
    ctx: typer.Context,
    directory: Path = typer.Option(Path("."), "--dir", "-d", help="Diretório do projeto"),
    model: str = typer.Option(None, "--model", "-m", help="Modelo Ollama"),
    output: Path = typer.Option(None, "--output", "-o", help="Salvar análise em Markdown"),
) -> None:
    """Analisa a arquitetura de um projeto de software."""
    if ctx.invoked_subcommand is not None:
        return

    active_model = model or config.model_arch

    if not oc.is_available():
        print_error("Ollama não está rodando. Execute: ollama serve")
        raise typer.Exit(1)
    if not oc.ensure_model(active_model):
        raise typer.Exit(1)
    if not directory.is_dir():
        print_error(f"'{directory}' não é um diretório válido.")
        raise typer.Exit(1)

    console.print(f"\n[bold cyan]Análise de Arquitetura[/bold cyan] — {directory.resolve()}\n")

    # Coleta dados
    structure = _collect_structure(directory)
    manifests = _collect_manifests(directory)

    if not manifests:
        print_warning("Nenhum arquivo de manifesto encontrado. A análise pode ser superficial.")

    # Monta o prompt com os dados coletados
    manifest_section = "\n\n".join(
        f"### {name}\n```\n{content}\n```" for name, content in manifests.items()
    )

    prompt = (
        f"## Estrutura do Projeto\n```\n{structure}\n```\n\n"
        f"## Arquivos de Manifesto\n{manifest_section}"
    )

    print_info(f"Analisando com {active_model}...")
    console.print()

    result = oc.chat_stream(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        system=ARCH_ANALYZE,
    )

    if output:
        output.write_text(result, encoding="utf-8")
        print_info(f"Análise salva em: {output}")
